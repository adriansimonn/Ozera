/**
 * Lazy loading of a stored generation for the visualization panel: a lightweight summary first,
 * then only what the selected visualization needs. A generation is a run in the user's account
 * (kept 30 days unless saved), read by its ID with no GPU and no charge.
 *
 * What can go wrong is reported, not swallowed: an ID that is missing or expired is `gone`
 * (the page shows RunGone), a read that fails is `error`, and a capture whose attention is no
 * longer kept says so in `attention`.
 */

import { useState, useEffect, useCallback, useRef } from 'react'
import { apiClient, type ApiError } from '../api/client'
import { FLOW_NODES_PER_LAYER } from '../components/visualization/GenerationFlow'
import { decodeAttention } from '../lib/attention'
import type {
  ActivationData,
  ActivationSummaryWithInfo,
  FlowActivations,
  LayerActivations,
  LogitAttribution,
  LogitLens,
  TensorData,
  TopKLogits,
} from '../types/model'
import type { RunGoneInfo, StoredRun } from '../types/runs'

export type VisualizationType = 'network' | 'attention' | 'lens' | 'attribution'

type CachedTensor = TensorData | TopKLogits | LogitLens | LogitAttribution

const message = (err: unknown, fallback: string) => (err instanceof Error && err.message ? err.message : fallback)

export function useActivationData(selectedVisualization: VisualizationType, selectedLayer: number) {
  const [activationData, setActivationData] = useState<ActivationData | null>(null)
  const [loading, setLoading] = useState(false)
  const [layerLoading, setLayerLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // An ID that can't be opened: expired (its record is left), or not the user's
  const [gone, setGone] = useState<RunGoneInfo | null>(null)
  const [textOnly, setTextOnly] = useState<string | null>(null)
  // The run the generation is kept as
  const [run, setRun] = useState<StoredRun | null>(null)

  // Cache for lazily loaded layers and tensors
  const layerCacheRef = useRef<Map<number, LayerActivations>>(new Map())
  const tensorCacheRef = useRef<Map<string, CachedTensor>>(new Map())
  // Leading dimensions of every layer for the network view (kept apart from the full layers)
  const flowRef = useRef<FlowActivations | null>(null)
  const currentActivationIdRef = useRef<string | null>(null)
  const summaryRef = useRef<ActivationSummaryWithInfo | null>(null)
  // Track which visualization's data has been loaded to avoid redundant fetches
  const loadedVizRef = useRef<Set<string>>(new Set())
  // Current selection, read by loads that finish after it changes
  const selectedVisualizationRef = useRef(selectedVisualization)
  const selectedLayerRef = useRef(selectedLayer)
  // Requests in flight, so overlapping loads of the same data share one fetch
  const inflightRef = useRef<Map<string, Promise<void>>>(new Map())

  useEffect(() => {
    selectedVisualizationRef.current = selectedVisualization
    selectedLayerRef.current = selectedLayer
  }, [selectedVisualization, selectedLayer])

  const dedupe = useCallback((key: string, load: () => Promise<void>): Promise<void> => {
    const pending = inflightRef.current.get(key)
    if (pending) return pending
    const promise = load().finally(() => inflightRef.current.delete(key))
    inflightRef.current.set(key, promise)
    return promise
  }, [])

  // Build ActivationData from summary + cached layers/tensors
  const buildActivationData = useCallback((summary: ActivationSummaryWithInfo, vizType: VisualizationType): ActivationData => {
    const flow = vizType === 'network' ? flowRef.current : null
    const layers: LayerActivations[] = []
    for (let i = 0; i < summary.num_layers; i++) {
      layers.push((flow ? flow.layers[i] : layerCacheRef.current.get(i)) || {})
    }

    return {
      id: summary.id,
      prompt: summary.prompt,
      model: summary.model,
      timestamp: summary.timestamp,
      tokens: summary.tokens,
      metadata: summary.metadata,
      activations: {
        token_embeddings: flow?.token_embeddings,
        combined_embeddings: flow?.combined_embeddings,
        top_k_logits: tensorCacheRef.current.get('top_k_logits') as TopKLogits | undefined,
        logit_lens: tensorCacheRef.current.get('logit_lens') as LogitLens | undefined,
        logit_attribution: tensorCacheRef.current.get('logit_attribution') as LogitAttribution | undefined,
        layers,
      },
    }
  }, [])

  // Load a specific tensor by name and merge into activation data
  const loadTensor = useCallback(async (tensorName: string): Promise<void> => {
    const id = currentActivationIdRef.current
    if (!id || tensorCacheRef.current.has(tensorName)) return

    return dedupe(`${id}:tensor:${tensorName}`, async () => {
      const result = await apiClient.getTensorActivation(id, tensorName)
      if (currentActivationIdRef.current !== id) return // stale
      tensorCacheRef.current.set(tensorName, result.data)
    })
  }, [dedupe])

  // A layer's attention: from its part's signed URL when the summary gives one (straight from
  // the store, and from the browser's cache the next time), else through the backend
  const loadLayer = useCallback(async (layerIdx: number): Promise<void> => {
    const id = currentActivationIdRef.current
    const summary = summaryRef.current
    if (!id || !summary || layerCacheRef.current.has(layerIdx) || summary.attention?.state === 'dropped') return

    return dedupe(`${id}:layer:${layerIdx}`, async () => {
      const stats = summary.layer_info?.[layerIdx]?.attn_weights
      const signed = (from: ActivationSummaryWithInfo) => from.attention?.parts.find((part) => part.layer === layerIdx)?.url
      let weights: TensorData | undefined
      let url = signed(summary)
      if (url) {
        try {
          weights = decodeAttention(await apiClient.getAttentionPart(url), stats)
        } catch {
          // A signed URL lasts minutes: read the summary again for a fresh one, once
          const fresh = await apiClient.getActivationSummary(id)
          if (currentActivationIdRef.current !== id) return
          summaryRef.current = fresh
          setRun(fresh.run ?? null)
          url = signed(fresh)
          if (url) weights = decodeAttention(await apiClient.getAttentionPart(url), stats)
        }
      }
      if (!weights) weights = (await apiClient.getLayerActivations(id, layerIdx)).activations.attn_weights
      if (currentActivationIdRef.current !== id) return // stale
      layerCacheRef.current.set(layerIdx, weights ? { attn_weights: weights } : {})
    })
  }, [dedupe])

  // Load the leading dimensions of every layer and the embeddings for the network view
  const loadFlow = useCallback(async (): Promise<void> => {
    const id = currentActivationIdRef.current
    if (!id || flowRef.current) return

    return dedupe(`${id}:flow`, async () => {
      const result = await apiClient.getFlowActivations(id, FLOW_NODES_PER_LAYER)
      if (currentActivationIdRef.current !== id) return // stale
      flowRef.current = result
    })
  }, [dedupe])

  // Load data needed for a specific visualization type
  const loadDataForVisualization = useCallback(async (vizType: VisualizationType, layer?: number) => {
    const summary = summaryRef.current
    if (!summary) return

    const id = currentActivationIdRef.current

    try {
      setLayerLoading(true)
      setError(null)

      if (vizType === 'network') {
        if (!loadedVizRef.current.has('network')) {
          // GenerationFlow needs: top_k_logits, plus a few dimensions of the embeddings and every layer
          const promises: Promise<void>[] = [loadFlow()]
          if (summary.tensor_info.top_k_logits) promises.push(loadTensor('top_k_logits'))
          await Promise.all(promises)
          if (currentActivationIdRef.current === id) loadedVizRef.current.add('network')
        }
      } else if (vizType === 'attention') {
        // Only need the selected layer
        const targetLayer = layer ?? 0
        await loadLayer(targetLayer)
      } else if (vizType === 'lens') {
        // Computed with the capture; a generation stored before it was has none
        if (summary.tensor_info.logit_lens) await loadTensor('logit_lens')
      } else if (vizType === 'attribution') {
        if (summary.tensor_info.logit_attribution) await loadTensor('logit_attribution')
      }

      // Rebuild activation data from caches
      if (currentActivationIdRef.current === id && summaryRef.current) {
        setActivationData(buildActivationData(summaryRef.current, selectedVisualizationRef.current))
      }
    } catch (err) {
      if (currentActivationIdRef.current === id) setError(message(err, 'Failed to load the view'))
    } finally {
      setLayerLoading(false)
    }
  }, [buildActivationData, loadTensor, loadLayer, loadFlow])

  // Load summary first, then load data for current visualization
  const loadActivation = useCallback(async (id: string) => {
    try {
      setLoading(true)
      setError(null)
      setGone(null)
      setTextOnly(null)

      // Clear caches if loading a new activation
      if (currentActivationIdRef.current !== id) {
        layerCacheRef.current.clear()
        tensorCacheRef.current.clear()
        flowRef.current = null
        loadedVizRef.current.clear()
        summaryRef.current = null
        currentActivationIdRef.current = id
        setActivationData(null)
        setRun(null)
      }

      // Get lightweight summary first (metadata + shapes, no tensor values)
      const summary = await apiClient.getActivationSummary(id)
      if (currentActivationIdRef.current !== id) return // stale
      summaryRef.current = summary
      setRun(summary.run ?? null)

      // Build skeleton ActivationData immediately so UI can render
      setActivationData(buildActivationData(summary, selectedVisualizationRef.current))
      setLoading(false)

      // Then load data needed for the current visualization
      await loadDataForVisualization(selectedVisualizationRef.current, selectedLayerRef.current)
    } catch (err) {
      if (currentActivationIdRef.current !== id) return
      const failure = err as ApiError
      if (failure.status === 404 && failure.code === 'text') {
        // A text-only generation: nothing to visualize; the page shows its text
        setTextOnly(id)
      } else if (failure.status === 404 || failure.status === 410) {
        const code = failure.code === 'expired' || failure.code === 'lost' ? failure.code : 'missing'
        setGone({
          id,
          code,
          message: code === 'missing' ? 'Generation not found' : message(err, 'Couldn’t open the generation'),
          run: (failure.run as StoredRun | undefined) ?? null,
        })
      } else {
        setError(message(err, 'Failed to load the generation'))
      }
      setLoading(false)
    }
  }, [buildActivationData, loadDataForVisualization])

  /** Show nothing: the page left a generation (one that couldn't be opened, or was deleted) */
  const clear = useCallback(() => {
    currentActivationIdRef.current = null
    summaryRef.current = null
    layerCacheRef.current.clear()
    tensorCacheRef.current.clear()
    flowRef.current = null
    loadedVizRef.current.clear()
    setActivationData(null)
    setRun(null)
    setGone(null)
    setTextOnly(null)
    setError(null)
    setLoading(false)
  }, [])

  // Load data when the visualization type changes, or the layer changes
  // (layer controls only exist in the per-layer views)
  useEffect(() => {
    if (summaryRef.current && currentActivationIdRef.current) {
      loadDataForVisualization(selectedVisualization, selectedLayer)
    }
  }, [selectedVisualization, selectedLayer, loadDataForVisualization])

  return {
    activationData,
    loading,
    layerLoading,
    error,
    gone,
    /** The ID that was asked for is a text-only generation's: it has no views here */
    textOnly,
    /** The stored run (saved or not, when it expires), and how the page updates it after a save */
    run,
    setRun,
    /** "dropped": the capture's attention is no longer kept */
    attention: summaryRef.current?.attention?.state ?? null,
    summary: summaryRef.current,
    loadActivation,
    clear,
  }
}
