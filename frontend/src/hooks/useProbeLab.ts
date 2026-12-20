/**
 * State and actions of the Probe Lab page.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { apiClient } from '../api/client'
import { useAuthStore } from '../stores/authStore'
import type {
  ParsedProbeDataset,
  Pooling,
  ProbeDatasetDetail,
  ProbeDatasetSpec,
  ProbeDatasetSummary,
  ProbeEstimate,
  ProbeMethod,
  ProbeModelInfo,
  ProbeRunResult,
  ReadSpan,
  SavedProbe,
} from '../types/probes'
import { bestPosition, type EvalSet, type SweepMetric } from '../components/probes/probeUtils'
import type { HeatmapSource } from '../components/probes/TokenHeatmap'
import type { ProbeViewId } from '../components/probes/ProbeViews'
import { probeBridge } from '../components/assistant/pages/probes'
import { refKey } from '../components/lab/saeLinks'
import { METHOD_SHORT, POOLING_LABELS } from '../components/probes/probeUtils'
import { followUpResult, requestOf, shownRun, storedId } from '../lib/runs'
import type { ReadRun } from '../api/client'
import { deliverRun } from '../stores/assistantStore'
import type { InlineProbe, SaeRef } from '../types/probes'
import { datasetLabels } from '../lib/inputs'
import type { SavedInput } from '../types/inputs'
import { useAssistantPage } from './useAssistantPage'
import { useRunParam } from './useRunParam'
import { useSavedInputs } from './useSavedInputs'

// The view each kind of follow-up belongs to, and the tool whose result its view opens
const FOLLOW_UPS: Record<string, { view: ProbeViewId; tool: string }> = {
  probe_score: { view: 'score', tool: 'score_probe' },
  probe_steer: { view: 'steer', tool: 'steer_probe' },
  probe_ablate: { view: 'ablate', tool: 'ablate_probe' },
  probe_sae: { view: 'sae', tool: 'compare_probe_sae' },
  probe_generalize: { view: 'generalize', tool: 'generalize_probes' },
}

/** A built-in dataset, one the user saved from a run ("Yours"), or an uploaded file */
export type DatasetSource = 'builtin' | 'saved' | 'upload'

export interface DatasetStats {
  name: string
  numRows: number
  numPositive: number
  chars: number
  labelNames: [string, string]
  ood: { rows: number; chars: number; description: string } | null
}

function swapLabels(parsed: ParsedProbeDataset): ParsedProbeDataset {
  return {
    ...parsed,
    rows: parsed.rows.map((row) => ({ ...row, label: row.label === 1 ? 0 : 1 })),
    label_names: [parsed.label_names[1], parsed.label_names[0]],
  }
}

function charCount(rows: { text: string }[]): number {
  return rows.reduce((sum, row) => sum + row.text.length, 0)
}

export function useProbeLab(onShowPurchaseCredits?: () => void) {
  const { isAuthenticated } = useAuthStore()
  const navigate = useNavigate()

  // Models
  const [models, setModels] = useState<ProbeModelInfo[]>([])
  const [modelId, setModelIdState] = useState('')
  const [loadingModels, setLoadingModels] = useState(true)

  // Datasets
  const [datasets, setDatasets] = useState<ProbeDatasetSummary[]>([])
  const [datasetDetails, setDatasetDetails] = useState<Record<string, ProbeDatasetDetail>>({})
  const [source, setSource] = useState<DatasetSource>('builtin')
  const [builtinId, setBuiltinId] = useState('truth')
  const [useBuiltinOod, setUseBuiltinOod] = useState(true)
  const [upload, setUpload] = useState<ParsedProbeDataset | null>(null)
  const [oodUpload, setOodUpload] = useState<ParsedProbeDataset | null>(null)
  // The user's saved datasets, and the one chosen: a run names it, and sends no rows
  const saved = useSavedInputs('dataset')
  const [savedId, setSavedId] = useState<number | null>(null)
  const savedDataset = saved.inputs.find((input) => input.id === savedId) ?? null
  const [parsing, setParsing] = useState<'train' | 'ood' | null>(null)

  // Run settings
  const [chatTemplate, setChatTemplate] = useState(false)
  const [readSpan, setReadSpan] = useState<ReadSpan>('text')
  const [testFraction, setTestFraction] = useState(0.2)
  const [seed, setSeed] = useState(0)

  // Run
  const [estimate, setEstimate] = useState<ProbeEstimate | null>(null)
  const [training, setTraining] = useState(false)
  const [run, setRun] = useState<ProbeRunResult | null>(null)
  const [runTestFraction, setRunTestFraction] = useState(0.2)
  const [error, setError] = useState<string | null>(null)

  // Which tool is on screen, and what the sweep views show
  const [view, setView] = useState<ProbeViewId>('sweep')
  const [pooling, setPooling] = useState<Pooling>('mean')
  const [method, setMethod] = useState<ProbeMethod>('logreg')
  const [metric, setMetric] = useState<SweepMetric>('auroc')
  const [evalSet, setEvalSet] = useState<EvalSet>('test')
  const [position, setPosition] = useState(1)

  // Saved probes and the token heatmap's probe
  const [savedProbes, setSavedProbes] = useState<SavedProbe[]>([])
  const [loadingSaved, setLoadingSaved] = useState(false)
  const [heatmapSource, setHeatmapSource] = useState<HeatmapSource>('sweep')

  // The probe steering and ablation test ("sweep" or "saved:<id>"), and for a sweep probe,
  // which method's direction (difference in means by default: it's the more causal direction
  // in most reports, e.g. Marks & Tegmark's mass-mean probes)
  const [causalSource, setCausalSource] = useState<HeatmapSource>('sweep')
  const [causalMethod, setCausalMethod] = useState<ProbeMethod>('diff_means')

  const model = models.find((m) => m.model_id === modelId) ?? null

  const setModelId = useCallback(
    (id: string) => {
      setModelIdState(id)
      // Instruct models see user input inside their chat template, so read texts that way by default
      setChatTemplate(models.find((m) => m.model_id === id)?.is_instruct ?? false)
    },
    [models],
  )

  useEffect(() => {
    let cancelled = false
    setLoadingModels(true)
    Promise.all([apiClient.getProbeModels(), apiClient.listProbeDatasets()])
      .then(([modelList, datasetList]) => {
        if (cancelled) return
        setModels(modelList)
        setDatasets(datasetList)
        if (modelList.length > 0) setModelIdState((current) => current || modelList[0].model_id)
      })
      .catch((err) => !cancelled && setError(err instanceof Error ? err.message : 'Failed to load the Probe Lab'))
      .finally(() => !cancelled && setLoadingModels(false))
    return () => {
      cancelled = true
    }
  }, [isAuthenticated])

  const refreshSaved = useCallback(async () => {
    if (!isAuthenticated) {
      setSavedProbes([])
      return
    }
    setLoadingSaved(true)
    try {
      setSavedProbes(await apiClient.listProbes())
    } catch (err) {
      console.error('Failed to load saved probes:', err)
    } finally {
      setLoadingSaved(false)
    }
  }, [isAuthenticated])

  useEffect(() => {
    refreshSaved()
  }, [refreshSaved])

  const loadDatasetDetail = useCallback(
    async (id: string) => {
      if (datasetDetails[id]) return datasetDetails[id]
      const detail = await apiClient.getProbeDataset(id)
      setDatasetDetails((current) => ({ ...current, [id]: detail }))
      return detail
    },
    [datasetDetails],
  )

  const parseFile = useCallback(
    async (file: File, kind: 'train' | 'ood') => {
      if (!isAuthenticated) {
        navigate('/auth')
        return
      }
      setParsing(kind)
      setError(null)
      try {
        const parsed = await apiClient.parseProbeDataset(file)
        if (kind === 'train') {
          setUpload(parsed)
          setSource('upload')
        } else {
          setOodUpload(parsed)
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to read the file')
      } finally {
        setParsing(null)
      }
    },
    [isAuthenticated, navigate],
  )

  const builtin = datasets.find((d) => d.id === builtinId) ?? null

  const stats: DatasetStats | null = useMemo(() => {
    const ood = (description: string | undefined, rows: number, chars: number) =>
      rows > 0 ? { rows, chars, description: description ?? '' } : null
    const uploadedOod = oodUpload ? ood(oodUpload.filename, oodUpload.rows.length, charCount(oodUpload.rows)) : null
    if (source === 'builtin') {
      if (!builtin) return null
      return {
        name: builtin.name,
        numRows: builtin.num_rows,
        numPositive: builtin.num_positive,
        chars: builtin.total_chars,
        labelNames: builtin.label_names,
        ood:
          uploadedOod ??
          (useBuiltinOod && builtin.ood ? ood(builtin.ood.description, builtin.ood.num_rows, builtin.ood.total_chars) : null),
      }
    }
    if (source === 'saved') {
      if (!savedDataset) return null
      const count = (value: unknown) => (typeof value === 'number' ? value : 0)
      return {
        name: savedDataset.name,
        numRows: count(savedDataset.meta.rows),
        numPositive: count(savedDataset.meta.positive),
        chars: count(savedDataset.meta.chars),
        labelNames: datasetLabels(savedDataset),
        ood: uploadedOod,
      }
    }
    if (!upload) return null
    return {
      name: upload.filename,
      numRows: upload.rows.length,
      numPositive: upload.rows.filter((r) => r.label === 1).length,
      chars: charCount(upload.rows),
      labelNames: upload.label_names,
      ood: uploadedOod,
    }
  }, [source, builtin, upload, oodUpload, useBuiltinOod, savedDataset])

  // Cost estimate, refreshed shortly after the settings settle
  useEffect(() => {
    if (!isAuthenticated || !modelId || !stats) {
      setEstimate(null)
      return
    }
    const timer = setTimeout(() => {
      apiClient
        .estimateProbeRun({
          model: modelId,
          num_examples: stats.numRows + (stats.ood?.rows ?? 0),
          total_chars: stats.chars + (stats.ood?.chars ?? 0),
          chat_template: chatTemplate,
        })
        .then(setEstimate)
        .catch(() => setEstimate(null))
    }, 350)
    return () => clearTimeout(timer)
  }, [isAuthenticated, modelId, stats, chatTemplate])

  const datasetSpec = (): ProbeDatasetSpec | null => {
    const ood = oodUpload ? { ood_rows: oodUpload.rows, ood_name: oodUpload.filename } : {}
    if (source === 'builtin') {
      return builtin ? { builtin_id: builtin.id, use_builtin_ood: useBuiltinOod, ...ood } : null
    }
    if (source === 'saved') return savedDataset ? { saved: savedDataset.id, ...ood } : null
    return upload ? { rows: upload.rows, name: upload.filename, label_names: upload.label_names, ...ood } : null
  }

  // A sweep on screen: the Train button's, or an assistant run's
  const showRun = (result: ProbeRunResult, fraction: number) => {
    setRun(result)
    setRunTestFraction(fraction)
    setPosition(bestPosition(result, pooling, method))
    setEvalSet('test')
    setHeatmapSource('sweep')
    setCausalSource('sweep')
  }

  // An assistant run, or a stored one: its settings and result, as if the Train button had run it
  // (its rows as the upload). A stored run also gives the rest of its request (`request`).
  const loadRun = (
    result: ProbeRunResult,
    fraction: number,
    rows?: ParsedProbeDataset | null,
    request?: { ood: ParsedProbeDataset | null; readSpan: ReadSpan | null; useBuiltinOod: boolean | null },
  ) => {
    setModelIdState(result.model)
    setChatTemplate(result.chat_template)
    if (result.dataset.builtin_id) {
      setSource('builtin')
      setBuiltinId(result.dataset.builtin_id)
    } else if (rows) {
      setUpload(rows)
      setSource('upload')
    }
    if (request) {
      setOodUpload(request.ood)
      if (request.readSpan) setReadSpan(request.readSpan)
      if (request.useBuiltinOod != null) setUseBuiltinOod(request.useBuiltinOod)
    }
    setTestFraction(fraction)
    setSeed(result.seed)
    setError(null)
    setView('sweep')
    showRun(result, fraction)
  }

  const train = async () => {
    if (!isAuthenticated) {
      navigate('/auth')
      return
    }
    const dataset = datasetSpec()
    if (!modelId || !dataset) {
      setError('Choose a model and a dataset first')
      return
    }
    setTraining(true)
    setError(null)
    setView('sweep')
    try {
      const result = await apiClient.trainProbes({
        model: modelId,
        dataset,
        chat_template: chatTemplate,
        read_span: chatTemplate ? readSpan : 'text',
        test_fraction: testFraction,
        seed,
      })
      showRun(result, testFraction)
    } catch (err) {
      if (err instanceof Error && err.message === 'INSUFFICIENT_CREDITS') onShowPurchaseCredits?.()
      else setError(err instanceof Error ? err.message : 'Probe training failed')
    } finally {
      setTraining(false)
    }
  }

  // A stored run of one of the other views, back in its view with its settings. One made from a
  // sweep's probe selects that probe again (so its result reads as this probe's); `root` is the
  // sweep it follows, when it opens with it.
  const followUp = (read: ReadRun, focus: boolean, root: ReadRun | null) => {
    const kind = FOLLOW_UPS[read.run.kind]
    if (!kind) return
    const request = requestOf(read)
    const probe = (request.probe ?? null) as InlineProbe | null
    const probeId = typeof request.probe_id === 'number' ? request.probe_id : null
    const sweep = root?.run.kind === 'sweep' ? (root.result as ProbeRunResult) : null
    const position = probe ? probe.layer + 1 : null
    let key = probeId != null ? `saved:${probeId}` : `run:${read.run.id}`
    if (probe && sweep && position != null) {
      key = `sweep:${sweep.model}:${sweep.seed}:${sweep.total_tokens}:${probe.pooling}:${probe.method ?? 'logreg'}:${position}`
      setPooling(probe.pooling)
      setPosition(position)
      if (read.run.kind === 'probe_score') {
        setMethod(probe.method ?? 'logreg')
        setHeatmapSource('sweep')
      } else {
        setCausalMethod(probe.method ?? 'logreg')
        setCausalSource('sweep')
      }
    } else if (probeId != null) {
      if (read.run.kind === 'probe_score') setHeatmapSource(`saved:${probeId}`)
      else setCausalSource(`saved:${probeId}`)
      if (!savedProbes.some((p) => p.id === probeId)) refreshSaved()
    }
    if (focus) setView(kind.view)
    const saved = savedProbes.find((p) => p.id === probeId) ?? null
    const std = probe && sweep && position != null ? sweep.poolings[probe.pooling]?.methods[probe.method ?? 'logreg']?.metrics.score_std?.[position] : saved?.normalization.score_std
    const names = sweep?.dataset.label_names ?? (saved?.dataset.label_names as [string, string] | undefined)
    deliverRun('probes', kind.tool, read.run.id, {
      stored: true,
      key,
      probe_id: probeId,
      request,
      response: followUpResult(read),
      // The score view's own
      texts: request.texts ?? [],
      labels: Array.isArray(names) && names.length === 2 ? names : ['Negative', 'Positive'],
      scale: std != null ? 2 * std : null,
      description: probe
        ? `${read.run.model ?? ''}, layer ${probe.layer}, ${POOLING_LABELS[probe.pooling].toLowerCase()} pooling, ${METHOD_SHORT[probe.method ?? 'logreg']}`
        : saved
          ? `${saved.name} (${saved.model_id}, layer ${saved.layer})`
          : read.run.title,
      // The SAE view's own
      sae: request.sae ? refKey(request.sae as SaeRef) : null,
    })
  }

  // The sweep on screen and the address (?run=) follow each other; a stored sweep opens through loadRun
  const stored = useRunParam('probes', shownRun(run), {
    sweep: (result, request) => loadRun(result, request.testFraction, request.upload, request),
    followUp,
  })

  const lab = {
    isAuthenticated,
    // models
    models,
    model,
    modelId,
    setModelId,
    loadingModels,
    // datasets
    datasets,
    builtin,
    datasetDetails,
    loadDatasetDetail,
    source,
    setSource,
    builtinId,
    setBuiltinId,
    useBuiltinOod,
    setUseBuiltinOod,
    upload,
    oodUpload,
    parsing,
    parseFile,
    clearUpload: () => setUpload(null),
    // saved datasets ("Yours")
    saved,
    savedId,
    savedDataset,
    pickSaved: (input: SavedInput) => {
      setSavedId(input.id)
      setSource('saved')
    },
    /** A saved dataset by its ID (the assistant's fill): chosen at once, the list read again if it isn't in it yet */
    pickSavedId: (id: number) => {
      setSavedId(id)
      setSource('saved')
      if (!saved.inputs.some((input) => input.id === id)) saved.reload()
    },
    /** Rows the assistant gave, as an upload */
    setUploadRows: (rows: ParsedProbeDataset) => {
      setUpload(rows)
      setSource('upload')
    },
    clearOodUpload: () => setOodUpload(null),
    swapUploadLabels: () => setUpload((current) => (current ? swapLabels(current) : current)),
    swapOodLabels: () => setOodUpload((current) => (current ? swapLabels(current) : current)),
    stats,
    // settings
    chatTemplate,
    setChatTemplate,
    readSpan,
    setReadSpan,
    testFraction,
    setTestFraction,
    seed,
    setSeed,
    // run
    estimate,
    training,
    train,
    run,
    loadRun,
    stored,
    /** The stored sweep on screen, which the other views' runs are kept with (null when it wasn't kept) */
    parentRunId: storedId(run),
    runTestFraction,
    error,
    setError,
    // views
    view,
    setView,
    pooling,
    setPooling,
    method,
    setMethod,
    metric,
    setMetric,
    evalSet,
    setEvalSet,
    position,
    setPosition,
    // saved probes
    savedProbes,
    loadingSaved,
    addSaved: (probe: SavedProbe) => setSavedProbes((current) => [probe, ...current.filter((p) => p.id !== probe.id)]),
    refreshSaved,
    removeSaved: (id: number) => {
      setSavedProbes((current) => current.filter((p) => p.id !== id))
      setHeatmapSource((current) => (current === `saved:${id}` ? 'sweep' : current))
      setCausalSource((current) => (current === `saved:${id}` ? 'sweep' : current))
    },
    heatmapSource,
    setHeatmapSource,
    // causal validation
    causalSource,
    setCausalSource,
    causalMethod,
    setCausalMethod,
    datasetSpec,
  }
  // The assistant reads the lab and fills its settings (both layouts use this hook)
  useAssistantPage('probes', probeBridge(lab))
  return lab
}

export type ProbeLab = ReturnType<typeof useProbeLab>
