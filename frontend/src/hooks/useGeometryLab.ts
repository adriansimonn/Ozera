/**
 * State and actions of the Geometry Lab page.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { apiClient, inputsClient } from '../api/client'
import { useAuthStore } from '../stores/authStore'
import type { ProbeModelInfo } from '../types/probes'
import type {
  ConceptDetail,
  ConceptSpec,
  ConceptStructure,
  ConceptSummary,
  CustomConcept,
  GeometryEstimate,
  GeometryRead,
  GeometryRun,
  RunConcept,
} from '../types/geometry'
import { READ_LABELS, bestPosition, defaultDims } from '../components/geometry/geometryUtils'
import type { GeometryViewId } from '../components/geometry/GeometryViews'
import { geometryBridge } from '../components/assistant/pages/geometry'
import { decodeTensorData, type ReadRun } from '../api/client'
import { refKey } from '../components/lab/saeLinks'
import { followUpResult, requestOf, shownRun } from '../lib/runs'
import { deliverRun } from '../stores/assistantStore'
import type { SaeRef } from '../types/probes'
import type { SavedInput } from '../types/inputs'
import { useAssistantPage } from './useAssistantPage'
import { useRunParam } from './useRunParam'
import { useSavedInputs } from './useSavedInputs'

// The view each kind of follow-up belongs to, and the tool whose result its view opens
const FOLLOW_UPS: Record<string, { view: GeometryViewId; tool: string }> = {
  geometry_steer: { view: 'steer', tool: 'steer_geometry' },
  geometry_sae: { view: 'sae', tool: 'geometry_sae' },
}

/** A built-in concept, one the user saved from a run ("Yours"), or one written in the form */
export type ConceptSource = 'builtin' | 'saved' | 'custom'

// Runs held in the page for comparing (each holds every layer's coordinates)
const MAX_RUNS = 6

export interface StoredRun {
  id: number
  run: GeometryRun
  label: string
}

export interface CustomDraft {
  name: string
  structure: ConceptStructure
  /** One value per line, optionally "value | group" */
  values: string
  /** One template per line, each with {x} */
  templates: string
  /** One per line, each ending where the model would say a value (for steering) */
  evalTemplates: string
}

const EMPTY_DRAFT: CustomDraft = { name: '', structure: 'cyclic', values: '', templates: '', evalTemplates: '' }

function lines(text: string): string[] {
  return text
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
}

/** A draft as the API's custom concept (groups only when every value has one). */
export function parseDraft(draft: CustomDraft): CustomConcept {
  const parts = lines(draft.values).map((line) => line.split('|').map((part) => part.trim()))
  const grouped = parts.some((p) => p.length > 1 && p[1])
  return {
    name: draft.name.trim() || 'Custom concept',
    structure: draft.structure,
    values: parts.map((p) => p[0]),
    templates: lines(draft.templates),
    eval_templates: lines(draft.evalTemplates),
    groups: grouped ? parts.map((p) => p[1] ?? '') : null,
  }
}

/** The concept a run read, as a request's concept (its built-in ID, or the whole custom concept). */
export function runConceptSpec(c: RunConcept): ConceptSpec {
  if (c.builtin_id) return { builtin_id: c.builtin_id }
  return {
    custom: {
      name: c.name,
      structure: c.structure,
      values: c.values,
      templates: c.templates,
      eval_templates: c.eval_templates,
      groups: c.groups,
      positions: c.positions,
      helix_periods: c.helix_periods,
    },
  }
}

function draftFrom(concept: ConceptDetail): CustomDraft {
  return {
    name: `${concept.name} (edited)`,
    structure: concept.structure,
    values: concept.values.map((v, i) => (concept.groups ? `${v} | ${concept.groups[i]}` : v)).join('\n'),
    templates: concept.templates.join('\n'),
    evalTemplates: concept.eval_templates.join('\n'),
  }
}

export function useGeometryLab(onShowPurchaseCredits?: () => void) {
  const { isAuthenticated } = useAuthStore()
  const navigate = useNavigate()

  // Models (the Probe Lab's list: the same models can be read)
  const [models, setModels] = useState<ProbeModelInfo[]>([])
  const [modelId, setModelIdState] = useState('')
  const [loadingModels, setLoadingModels] = useState(true)

  // Concepts
  const [concepts, setConcepts] = useState<ConceptSummary[]>([])
  const [source, setSource] = useState<ConceptSource>('builtin')
  const [builtinId, setBuiltinId] = useState('months')
  const [draft, setDraft] = useState<CustomDraft>(EMPTY_DRAFT)
  const [copiedFrom, setCopiedFrom] = useState<ConceptDetail | null>(null)
  // The user's saved concepts, and the one chosen: a run names it, and sends no concept
  const saved = useSavedInputs('concept')
  const [savedId, setSavedId] = useState<number | null>(null)
  const savedConcept = saved.inputs.find((input) => input.id === savedId) ?? null

  // Run settings
  const [read, setRead] = useState<GeometryRead>('value_last')
  const [chatTemplate, setChatTemplate] = useState(false)
  const [seed, setSeed] = useState(0)

  // Runs
  const [estimate, setEstimate] = useState<GeometryEstimate | null>(null)
  const [running, setRunning] = useState(false)
  const [runs, setRuns] = useState<StoredRun[]>([])
  const [runId, setRunId] = useState<number | null>(null)
  const [nextId, setNextId] = useState(1)
  const [error, setError] = useState<string | null>(null)

  // What the views show
  const [view, setView] = useState<GeometryViewId>('shape')
  const [position, setPosition] = useState(1)
  const [dims, setDims] = useState(3)
  const [pcPair, setPcPair] = useState<[number, number]>([0, 1])

  const model = models.find((m) => m.model_id === modelId) ?? null
  const current = runs.find((r) => r.id === runId) ?? null
  const run = current?.run ?? null

  const modelName = useCallback((id: string) => models.find((m) => m.model_id === id)?.display_name ?? id, [models])

  const setModelId = useCallback((id: string) => {
    setModelIdState(id)
    setChatTemplate(false)
  }, [])

  useEffect(() => {
    let cancelled = false
    setLoadingModels(true)
    Promise.all([apiClient.getProbeModels(), apiClient.listGeometryConcepts()])
      .then(([modelList, conceptList]) => {
        if (cancelled) return
        setModels(modelList)
        setConcepts(conceptList)
        if (modelList.length > 0) setModelIdState((current) => current || modelList[0].model_id)
      })
      .catch((err) => !cancelled && setError(err instanceof Error ? err.message : 'Failed to load the Geometry Lab'))
      .finally(() => !cancelled && setLoadingModels(false))
    return () => {
      cancelled = true
    }
  }, [isAuthenticated])

  const builtin = concepts.find((c) => c.id === builtinId) ?? null
  const custom = useMemo(() => parseDraft(draft), [draft])

  const conceptSpec = useMemo((): ConceptSpec | null => {
    if (source === 'builtin') return builtin ? { builtin_id: builtin.id } : null
    if (source === 'saved') return savedConcept ? { saved: savedConcept.id } : null
    if (custom.values.length === 0 || custom.templates.length === 0) return null
    // A copied built-in keeps its positions while its values are unchanged
    const keep =
      copiedFrom && copiedFrom.positions && copiedFrom.values.join('\n') === custom.values.join('\n') && copiedFrom.structure === custom.structure
    return {
      custom: keep
        ? { ...custom, positions: copiedFrom.positions, helix_periods: copiedFrom.helix_periods }
        : custom,
    }
  }, [source, builtin, custom, copiedFrom, savedConcept])

  // Cost estimate, refreshed shortly after the settings settle
  const specKey = JSON.stringify(conceptSpec)
  useEffect(() => {
    if (!isAuthenticated || !modelId || !conceptSpec) {
      setEstimate(null)
      return
    }
    const timer = setTimeout(() => {
      apiClient
        .estimateGeometryRun({ model: modelId, concept: conceptSpec, chat_template: chatTemplate })
        .then(setEstimate)
        .catch(() => setEstimate(null))
    }, 350)
    return () => clearTimeout(timer)
    // specKey stands for conceptSpec
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isAuthenticated, modelId, specKey, chatTemplate])

  const copyToCustom = async (id: string) => {
    try {
      const detail = await apiClient.getGeometryConcept(id)
      setDraft(draftFrom(detail))
      setCopiedFrom(detail)
      setSource('custom')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load the concept')
    }
  }

  /** A saved concept in the form, to change and run as a new one (its positions kept while its values are) */
  const editSaved = async (input: SavedInput) => {
    try {
      const c = (await inputsClient.get<CustomConcept>(input.id)).content
      const detail = {
        ...c,
        id: '',
        description: '',
        groups: c.groups ?? null,
        positions: c.positions ?? null,
        eval_templates: c.eval_templates ?? [],
        helix_periods: c.helix_periods ?? [],
        num_templates: c.templates.length,
        total_chars: 0,
        hypotheses: [],
        source: 'saved',
      } satisfies ConceptDetail
      setDraft({ ...draftFrom(detail), name: c.name })
      setCopiedFrom(detail)
      setSource('custom')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to read the concept')
    }
  }

  const selectRun = useCallback((id: number) => {
    setRunId(id)
  }, [])

  // A finished run on screen: the Run button's, an assistant run's, or a stored one opened again
  const addRun = (result: GeometryRun) => {
    // A stored run the page already holds is shown, not held twice
    const held = result.run_id ? runs.find((r) => r.run.run_id === result.run_id) : undefined
    const id = held?.id ?? nextId
    if (!held) {
      setNextId(id + 1)
      const label = `${result.concept.name} · ${modelName(result.model)} · ${READ_LABELS[result.read].toLowerCase()}`
      setRuns((current) => [{ id, run: result, label }, ...current].slice(0, MAX_RUNS))
    }
    setRunId(id)
    const tested = result.shapes?.dims ?? []
    const m = tested.includes(dims) ? dims : defaultDims(tested)
    setDims(m)
    setPosition(bestPosition(result, Math.max(tested.indexOf(m), 0)))
    setPcPair([0, 1])
    return id
  }

  /** A stored run held for the Compare view without being shown; returns its ID among the page's runs. */
  const holdRun = (result: GeometryRun): number => {
    const held = result.run_id ? runs.find((r) => r.run.run_id === result.run_id) : undefined
    if (held) return held.id
    const id = nextId
    setNextId(id + 1)
    const label = `${result.concept.name} · ${modelName(result.model)} · ${READ_LABELS[result.read].toLowerCase()}`
    // After the run on screen, which stays the newest
    setRuns((current) => [...current.slice(0, MAX_RUNS - 1), { id, run: result, label }])
    return id
  }

  // A stored steering or SAE run, back in its view under the run it follows (its view is per run)
  const followUp = (read: ReadRun, focus: boolean, root: ReadRun | null) => {
    const kind = FOLLOW_UPS[read.run.kind]
    if (!kind || !root) return false
    const request = requestOf(read)
    const response = decodeTensorData(followUpResult(read)) as { position?: number }
    if (focus) {
      setView(kind.view)
      if (typeof response.position === 'number') setPosition(response.position)
    }
    deliverRun('geometry', kind.tool, read.run.id, {
      stored: true, run_id: root.run.id, sae: request.sae ? refKey(request.sae as SaeRef) : null, response,
    })
  }

  // An assistant run: its settings and result, as if the Run button had run it
  const loadRun = (result: GeometryRun) => {
    setModelIdState(result.model)
    if (result.concept.builtin_id) {
      setSource('builtin')
      setBuiltinId(result.concept.builtin_id)
    } else {
      // The user's own concept, in the concept panel's fields
      const c = result.concept
      setDraft({
        name: c.name,
        structure: c.structure,
        values: c.values.map((v, i) => (c.groups ? `${v} | ${c.groups[i]}` : v)).join('\n'),
        templates: c.templates.join('\n'),
        evalTemplates: c.eval_templates.join('\n'),
      })
      setCopiedFrom(null)
      setSource('custom')
    }
    setRead(result.read)
    setChatTemplate(result.chat_template)
    setSeed(result.seed)
    setError(null)
    if (view === 'compare' || view === 'atlas') setView('shape')
    addRun(result)
  }

  const execute = async (model: string, concept: ConceptSpec, runRead: GeometryRead, runChatTemplate: boolean, runSeed: number) => {
    if (!isAuthenticated) {
      navigate('/auth')
      return
    }
    setRunning(true)
    setError(null)
    try {
      const result = await apiClient.runGeometry({ model, concept, read: runRead, chat_template: runChatTemplate, seed: runSeed })
      return addRun(result)
    } catch (err) {
      if (err instanceof Error && err.message === 'INSUFFICIENT_CREDITS') onShowPurchaseCredits?.()
      else setError(err instanceof Error ? err.message : 'Geometry run failed')
    } finally {
      setRunning(false)
    }
  }

  const start = async () => {
    if (!modelId || !conceptSpec) {
      setError('Choose a model and a concept first')
      return
    }
    await execute(modelId, conceptSpec, read, chatTemplate, seed)
    if (view === 'compare') setView('shape')
  }

  /**
   * A concept made elsewhere (an atlas community) as the custom concept, run on a model and
   * shown in the Shape view at a residual stream position (the atlas's). Its positions stay
   * while its values and structure are unedited.
   */
  const openConcept = async (concept: CustomConcept, model: string, at?: number) => {
    const detail: ConceptDetail = {
      id: 'atlas',
      name: concept.name,
      description: '',
      structure: concept.structure,
      values: concept.values,
      groups: concept.groups ?? null,
      positions: concept.positions ?? null,
      num_templates: concept.templates.length,
      total_chars: 0,
      hypotheses: [],
      source: 'Atlas',
      templates: concept.templates,
      eval_templates: concept.eval_templates ?? [],
      helix_periods: concept.helix_periods ?? [],
    }
    setDraft({ ...draftFrom(detail), name: concept.name })
    setCopiedFrom(detail)
    setSource('custom')
    setModelIdState(model)
    setChatTemplate(false)
    const spec: ConceptSpec = {
      custom: {
        name: concept.name,
        structure: concept.structure,
        values: concept.values,
        templates: concept.templates,
        eval_templates: concept.eval_templates ?? [],
        groups: concept.groups ?? null,
        positions: concept.positions ?? null,
        helix_periods: concept.helix_periods ?? [],
      },
    }
    const id = await execute(model, spec, read, false, seed)
    if (id == null) return
    if (at != null) setPosition(at)
    setView('shape')
  }

  /** The current run again on another model (e.g. its base/instruct sibling), to compare them. */
  const rerunOn = async (model: string) => {
    if (!run) return
    const concept = runConceptSpec(run.concept)
    const instruct = models.find((m) => m.model_id === model)?.is_instruct ?? false
    setModelIdState(model)
    return execute(model, concept, run.read, run.chat_template && instruct, run.seed)
  }

  // Keep the selected position inside the current run
  useEffect(() => {
    if (run && position > run.num_layers) setPosition(run.num_layers)
  }, [run, position])

  // The run on screen and the address (?run=) follow each other; a stored run opens through loadRun
  const stored = useRunParam('geometry', shownRun(run), { geometry: loadRun, followUp })

  const lab = {
    isAuthenticated,
    showPurchaseCredits: onShowPurchaseCredits,
    // models
    models,
    model,
    modelId,
    setModelId,
    modelName,
    loadingModels,
    // concepts
    concepts,
    builtin,
    source,
    setSource,
    builtinId,
    setBuiltinId,
    draft,
    setDraft,
    custom,
    copyToCustom,
    conceptSpec,
    // saved concepts ("Yours")
    saved,
    savedId,
    savedConcept,
    pickSaved: (input: SavedInput) => {
      setSavedId(input.id)
      setSource('saved')
    },
    /** A saved concept by its ID (the assistant's fill): chosen at once, the list read again if it isn't in it yet */
    pickSavedId: (id: number) => {
      setSavedId(id)
      setSource('saved')
      if (!saved.inputs.some((input) => input.id === id)) saved.reload()
    },
    editSaved,
    // settings
    read,
    setRead,
    chatTemplate,
    setChatTemplate,
    seed,
    setSeed,
    // runs
    estimate,
    running,
    start,
    rerunOn,
    openConcept,
    runs,
    run,
    runId,
    selectRun,
    loadRun,
    holdRun,
    stored,
    error,
    setError,
    // views
    view,
    setView,
    position,
    setPosition,
    dims,
    setDims,
    pcPair,
    setPcPair,
  }
  // The assistant reads the lab and fills its settings (both layouts use this hook)
  useAssistantPage('geometry', geometryBridge(lab))
  return lab
}

export type GeometryLab = ReturnType<typeof useGeometryLab>
