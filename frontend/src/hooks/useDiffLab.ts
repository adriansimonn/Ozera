/**
 * State and actions of the Model Diff page: the pair and the texts both models read, the
 * layers run, and what the directions and patch views run.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { apiClient, inputsClient } from '../api/client'
import { useAuthStore } from '../stores/authStore'
import type {
  DiffEstimate,
  DiffPair,
  DiffSample,
  DirectionsRun,
  Donor,
  LayerMeasure,
  LayersRun,
  PatchKind,
  PatchRun,
  TextSpec,
} from '../types/diff'
import { diffBridge } from '../components/assistant/pages/diff'
import { shownRun } from '../lib/runs'
import type { SavedInput } from '../types/inputs'
import { useAssistantPage } from './useAssistantPage'
import { useRunParam } from './useRunParam'
import { useSavedInputs } from './useSavedInputs'

export type DiffViewId = 'layers' | 'directions' | 'patch'
/** A built-in sample, a text set the user saved from a run ("Yours"), or texts typed in */
export type TextSource = 'builtin' | 'saved' | 'own'
/** What the layers view's tokens are colored by */
export type TokenColor = 'kl' | 'distance'

export const MIN_TEXTS = 4
export const MAX_TEXTS = 200

const pairKey = (pair: Pick<DiffPair, 'base' | 'other'>) => `${pair.base}:${pair.other}`

/** The texts a textarea holds, one per line. */
export function ownTexts(text: string): string[] {
  return [...new Set(text.split('\n').map((line) => line.trim()).filter(Boolean))]
}

export function useDiffLab(onShowPurchaseCredits?: () => void) {
  const { isAuthenticated } = useAuthStore()
  const navigate = useNavigate()
  const location = useLocation()
  // A model named in the address (?model=), as the Custom Models page links here
  const wanted = useRef(new URLSearchParams(location.search).get('model'))
  // Whether the layer shown has been set (by the first pair, or by a layer asked for before it loaded)
  const positioned = useRef(false)

  // The pair
  const [pairs, setPairs] = useState<DiffPair[]>([])
  const [pairId, setPairId] = useState('')
  const [loadingPairs, setLoadingPairs] = useState(true)

  // The texts
  const [samples, setSamples] = useState<DiffSample[]>([])
  const [source, setSource] = useState<TextSource>('builtin')
  const [sampleId, setSampleId] = useState('prose')
  const [count, setCount] = useState(48)
  const [seed, setSeed] = useState(0)
  const [own, setOwn] = useState('')
  // The user's saved text sets, and the one chosen: a run names it, and sends no texts
  const saved = useSavedInputs('texts')
  const [savedId, setSavedId] = useState<number | null>(null)
  const savedTexts = saved.inputs.find((input) => input.id === savedId) ?? null
  const [chatTemplate, setChatTemplate] = useState(false)

  // The layers run
  const [estimate, setEstimate] = useState<DiffEstimate | null>(null)
  const [running, setRunning] = useState(false)
  const [run, setRun] = useState<LayersRun | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Views
  const [view, setView] = useState<DiffViewId>('layers')
  const [measure, setMeasure] = useState<LayerMeasure>('distance')
  const [position, setPosition] = useState(1)
  const [tokenColor, setTokenColor] = useState<TokenColor>('kl')

  // Directions
  const [directionsEstimate, setDirectionsEstimate] = useState<DiffEstimate | null>(null)
  const [finding, setFinding] = useState(false)
  const [directions, setDirections] = useState<DirectionsRun | null>(null)
  const [component, setComponent] = useState(1)

  // Patch
  const [prompt, setPrompt] = useState('')
  const [donor, setDonor] = useState<Donor>('other')
  const [kind, setKind] = useState<PatchKind>('resid')
  const [patchEstimate, setPatchEstimate] = useState<DiffEstimate | null>(null)
  const [patching, setPatching] = useState(false)
  const [patched, setPatched] = useState<PatchRun | null>(null)

  // The result shown last (a layers, directions or patch run): the one the address names
  const [shown, setShown] = useState<LayersRun | DirectionsRun | PatchRun | null>(null)

  const pair = pairs.find((p) => pairKey(p) === pairId) ?? null
  const shownPair = useRef(pairId)
  shownPair.current = pairId
  const sample = samples.find((s) => s.id === sampleId) ?? null
  // Only a pair with an instruct model has a chat template
  const usedTemplate = chatTemplate && !!pair?.chat_template

  useEffect(() => {
    let cancelled = false
    setLoadingPairs(true)
    Promise.all([apiClient.getDiffPairs(), apiClient.listDiffSamples()])
      .then(([pairList, sampleList]) => {
        if (cancelled) return
        setPairs(pairList)
        setSamples(sampleList)
        const named = wanted.current ? pairList.find((p) => p.other === wanted.current || p.base === wanted.current) : undefined
        if (named) wanted.current = null
        const chosen = named ?? pairList.find((p) => pairKey(p) === shownPair.current) ?? pairList[0]
        setPairId(chosen ? pairKey(chosen) : '')
        // The first pair shown opens at its middle layer, unless a layer was already asked for
        if (chosen && !positioned.current) {
          positioned.current = true
          setPosition(Math.round(chosen.num_layers / 2))
        }
      })
      .catch((err) => !cancelled && setError(err instanceof Error ? err.message : 'Failed to load Model Diff'))
      .finally(() => !cancelled && setLoadingPairs(false))
    return () => {
      cancelled = true
    }
  }, [isAuthenticated])

  // Choosing a pair opens it at its middle layer
  const choosePair = useCallback(
    (id: string) => {
      setPairId(id)
      const chosen = pairs.find((p) => pairKey(p) === id)
      if (chosen) setPosition(Math.round(chosen.num_layers / 2))
    },
    [pairs],
  )

  // A model's ID picks the pair it's in (the assistant names pairs this way)
  const setModel = useCallback(
    (model: string) => {
      const named = pairs.find((p) => p.other === model || p.base === model)
      if (named) choosePair(pairKey(named))
      else wanted.current = model
    },
    [pairs, choosePair],
  )

  // The layer shown stays inside the pair's model
  const layers = pair?.num_layers ?? run?.num_layers ?? 0
  useEffect(() => {
    if (layers > 0) setPosition((current) => (current > layers ? Math.round(layers / 2) : current))
  }, [layers])

  const chooseLayer = useCallback((next: number) => {
    positioned.current = true
    setPosition(Math.max(0, Math.round(next)))
  }, [])

  const ownList = useMemo(() => ownTexts(own), [own])
  const textSpec = useCallback((): TextSpec | null => {
    if (source === 'builtin') return sample ? { sample: sample.id, n: Math.min(count, sample.num_texts), seed } : null
    if (source === 'saved') return savedTexts ? { saved: savedTexts.id } : null
    return ownList.length >= MIN_TEXTS && ownList.length <= MAX_TEXTS ? { texts: ownList, name: 'Your texts' } : null
  }, [source, sample, count, seed, ownList, savedTexts])

  const pairOf = () => (pair ? { base: pair.base, other: pair.other, chat_template: usedTemplate } : null)

  // The layers run's estimate, refreshed shortly after the settings settle
  useEffect(() => {
    const texts = textSpec()
    if (!isAuthenticated || !pair || !texts) {
      setEstimate(null)
      return
    }
    const timer = setTimeout(() => {
      apiClient
        .estimateDiff({ kind: 'layers', base: pair.base, other: pair.other, chat_template: usedTemplate, texts })
        .then(setEstimate)
        .catch(() => setEstimate(null))
    }, 350)
    return () => clearTimeout(timer)
  }, [isAuthenticated, pair, usedTemplate, textSpec])

  useEffect(() => {
    const texts = textSpec()
    if (!isAuthenticated || !pair || !texts || view !== 'directions') {
      setDirectionsEstimate(null)
      return
    }
    const timer = setTimeout(() => {
      apiClient
        .estimateDiff({ kind: 'directions', base: pair.base, other: pair.other, chat_template: usedTemplate, texts })
        .then(setDirectionsEstimate)
        .catch(() => setDirectionsEstimate(null))
    }, 350)
    return () => clearTimeout(timer)
  }, [isAuthenticated, pair, usedTemplate, textSpec, view])

  useEffect(() => {
    if (!isAuthenticated || !pair || !prompt.trim() || view !== 'patch') {
      setPatchEstimate(null)
      return
    }
    const timer = setTimeout(() => {
      apiClient
        .estimateDiff({ kind: 'patch', base: pair.base, other: pair.other, chat_template: usedTemplate, prompt })
        .then(setPatchEstimate)
        .catch(() => setPatchEstimate(null))
    }, 350)
    return () => clearTimeout(timer)
  }, [isAuthenticated, pair, usedTemplate, prompt, view])

  const failed = (err: unknown, fallback: string) => {
    if (err instanceof Error && err.message === 'INSUFFICIENT_CREDITS') onShowPurchaseCredits?.()
    else setError(err instanceof Error ? err.message : fallback)
  }

  const runLayers = async () => {
    if (!isAuthenticated) {
      navigate('/auth')
      return
    }
    const texts = textSpec()
    const models = pairOf()
    if (!models || !texts) {
      setError('Choose a pair and texts first')
      return
    }
    setRunning(true)
    setError(null)
    setView('layers')
    try {
      const result = await apiClient.runDiffLayers({ ...models, texts })
      setRun(result)
      setShown(result)
    } catch (err) {
      failed(err, 'The comparison failed')
    } finally {
      setRunning(false)
    }
  }

  const findDirections = async () => {
    if (!isAuthenticated) {
      navigate('/auth')
      return
    }
    const texts = textSpec()
    const models = pairOf()
    if (!models || !texts) {
      setError('Choose a pair and texts first')
      return
    }
    setFinding(true)
    setError(null)
    try {
      const result = await apiClient.runDiffDirections({ ...models, texts, layer: position, seed })
      setDirections(result)
      setShown(result)
      setComponent(1)
    } catch (err) {
      failed(err, 'Finding directions failed')
    } finally {
      setFinding(false)
    }
  }

  const runPatch = async () => {
    if (!isAuthenticated) {
      navigate('/auth')
      return
    }
    const models = pairOf()
    if (!models || !prompt.trim()) return
    setPatching(true)
    setError(null)
    try {
      const result = await apiClient.runDiffPatch({ ...models, prompt, donor, kind })
      setPatched(result)
      setShown(result)
    } catch (err) {
      failed(err, 'Patching failed')
    } finally {
      setPatching(false)
    }
  }

  // An assistant run's settings, as if the page's own controls had made them
  const adopt = (result: { base: string; other: string; chat_template: boolean }, texts?: TextSpec) => {
    const named = pairs.find((p) => p.base === result.base && p.other === result.other)
    if (named) setPairId(pairKey(named))
    else wanted.current = result.other
    setChatTemplate(result.chat_template)
    if (texts?.sample) {
      setSource('builtin')
      setSampleId(texts.sample)
      if (texts.n) setCount(texts.n)
      setSeed(texts.seed ?? 0)
    } else if (texts?.texts) {
      setSource('own')
      setOwn(texts.texts.join('\n'))
    }
    setError(null)
  }

  // An assistant run, or a stored one: its settings and result, as if the page's button had run it
  const loadRun = (result: LayersRun, texts?: TextSpec) => {
    adopt(result, texts)
    setRun(result)
    setShown(result)
    setView('layers')
  }
  const showDirections = (result: DirectionsRun, texts?: TextSpec) => {
    adopt(result, texts)
    setDirections(result)
    setShown(result)
    chooseLayer(result.layer)
    setComponent(1)
    setView('directions')
  }
  const showPatched = (result: PatchRun) => {
    adopt(result)
    setPatched(result)
    setShown(result)
    setPrompt(result.prompt)
    setDonor(result.donor)
    setKind(result.kind)
    setView('patch')
  }

  // The result shown last and the address (?run=) follow each other; a stored run opens in its view
  const stored = useRunParam('diff', shownRun(shown), {
    diffLayers: loadRun,
    diffDirections: showDirections,
    diffPatch: showPatched,
  })

  const lab = {
    isAuthenticated,
    // the pair
    pairs,
    pair,
    pairId,
    setPairId: choosePair,
    setModel,
    loadingPairs,
    // the texts
    samples,
    sample,
    source,
    setSource,
    sampleId,
    setSampleId,
    count,
    setCount,
    seed,
    setSeed,
    own,
    setOwn,
    ownCount: ownList.length,
    // saved text sets ("Yours")
    saved,
    savedId,
    savedTexts,
    pickSaved: (input: SavedInput) => {
      setSavedId(input.id)
      setSource('saved')
    },
    /** A saved text set by its ID (the assistant's fill): chosen at once, the list read again if it isn't in it yet */
    pickSavedId: (id: number) => {
      setSavedId(id)
      setSource('saved')
      if (!saved.inputs.some((input) => input.id === id)) saved.reload()
    },
    /** A saved text set's texts in the box, to change and run as new ones */
    editSaved: async (input: SavedInput) => {
      try {
        const read = await inputsClient.get<string[]>(input.id)
        setOwn(read.content.join('\n'))
        setSource('own')
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to read the texts')
      }
    },
    chatTemplate: usedTemplate,
    setChatTemplate,
    textSpec,
    // the layers run
    estimate,
    running,
    runLayers,
    run,
    loadRun,
    stored,
    error,
    setError,
    // views
    view,
    setView,
    measure,
    setMeasure,
    position,
    setPosition: chooseLayer,
    layers,
    tokenColor,
    setTokenColor,
    // directions
    directionsEstimate,
    finding,
    findDirections,
    directions,
    showDirections,
    component,
    setComponent,
    // patch
    prompt,
    setPrompt,
    donor,
    setDonor,
    kind,
    setKind,
    patchEstimate,
    patching,
    runPatch,
    patched,
    showPatched,
  }
  // The assistant reads the lab and fills its settings
  useAssistantPage('diff', diffBridge(lab))
  return lab
}

export type DiffLab = ReturnType<typeof useDiffLab>
