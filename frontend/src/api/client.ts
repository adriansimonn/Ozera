/**
 * API client for Ozera inference server.
 */

import { getSupabaseToken } from '../lib/supabase'
import { useAuthStore } from '../stores/authStore'

import type {
  ActivationData,
  ActivationSummary,
  ActivationSummaryWithInfo,
  FlowActivations,
  GenerateWithActivationsResponse,
  LogitAttribution,
  LogitLens,
  OpenSourceModelInfo,
  ModelCacheStatus,
  ModelDownloadResponse,
  ModelFamilyInfo,
  TensorData,
  TopKLogits,
} from '../types/model'
import type {
  CaptureActivationsRequest,
  CaptureActivationsResponse,
  CapturedActivationSummary,
  CapturedActivationDetail,
  RunPatchingRequest,
  RunPatchingWithCapturedRequest,
  PatchingResult,
  PatchingModelInfo,
  ModelLayerInfo,
} from '../types/patching'
import type {
  AblateResponse,
  AttributionEstimate,
  AttributionModelInfo,
  AttributionRun,
  AttributionTask,
  AblationMethod,
  Cell,
  Component,
  DataFigureRequest,
  MetricName,
  PairSpec,
  ParsedPairs,
  VerifyResponse,
} from '../types/attribution'
import type {
  DiffEstimate,
  DiffPair,
  DiffSample,
  DirectionsRun,
  Donor,
  LayersRun,
  PatchKind,
  PatchRun,
  TextSpec,
} from '../types/diff'
import type {
  CircuitGraph,
  CircuitJob,
  CircuitModelInfo,
  InterveneEstimate,
  InterveneRequest,
  InterveneResponse,
  TraceEstimate,
  TraceRequest,
} from '../types/circuits'
import type {
  AblateProbeRequest,
  AblateProbeResponse,
  GeneralizeRequest,
  GeneralizeResponse,
  ParsedProbeDataset,
  ProbeDatasetDetail,
  ProbeDatasetSummary,
  ProbeEstimate,
  ProbeMethod,
  ProbeModelInfo,
  ProbeRunResult,
  ProbeSaeInfo,
  SaeProbeRequest,
  SaeProbeResponse,
  SaeRef,
  SaveProbeRequest,
  SavedProbe,
  ScoreProbeRequest,
  ScoreProbeResponse,
  SteeringEstimate,
  SteerProbeRequest,
  SteerProbeResponse,
  TrainProbesRequest,
} from '../types/probes'
import type {
  CompareRequest,
  CompareResult,
  ConceptDetail,
  ConceptSpec,
  ConceptSummary,
  GeometryEstimate,
  GeometryRun,
  GeometryRunRequest,
  GeometrySaeEstimate,
  GeometrySaeRequest,
  GeometrySaeResult,
  AtlasCommunity,
  AtlasCorpus,
  AtlasEstimate,
  AtlasFeature,
  AtlasFeaturesRequest,
  AtlasFeaturesResponse,
  AtlasJob,
  AtlasJobRequest,
  AtlasMeta,
  AtlasRef,
  AtlasStatus,
  AtlasSummary,
  SteerEstimate,
  SteerRequest,
  SteerResult,
} from '../types/geometry'
import type {
  AutointerpFeatureRef,
  AutointerpJob,
  AutointerpStatus,
  CommunityName,
  ExamplesResponse,
  ExplainResponse,
  ExplanationSource,
  FeatureAutointerp,
  FeaturesRequest,
  FeaturesResponse,
  GenerationTestResponse,
  HypothesisResponse,
  JobEstimate,
  JobRequest,
  LabelsResponse,
  SummaryResponse,
} from '../types/autointerp'
import type {
  AssistantMode,
  AssistantModelId,
  AssistantModels,
  AssistantStreamHandlers,
  ChatDetail,
  ChatInfo,
} from '../types/assistant'
import type {
  ExportPreset,
  AttentionHeatmapExportRequest,
  MultiHeadHeatmapExportRequest,
  LogitAttributionExportRequest,
  LogitLensExportRequest,
  BatchExportRequest,
} from '../types/export'

import type { RunDetail, RunListResponse, RunPart, RunSort, RunUsage, StoredRun } from '../types/runs'

const API_BASE_URL = import.meta.env.VITE_API_URL || (import.meta.env.VITE_APP_ENV === 'production' ? 'https://api.ozera.app' : 'http://localhost:8000')

/**
 * Get auth headers if token is available.
 */
function getAuthHeaders(): Record<string, string> {
  const token = getSupabaseToken()
  if (token) {
    return { Authorization: `Bearer ${token}` }
  }
  return {}
}

/**
 * Refresh the user's credit balance in the auth store (fire-and-forget).
 * Called after credit-consuming API operations so the navbar updates immediately.
 */
function notifyCreditsChanged() {
  useAuthStore.getState().refreshUser().catch(() => {})
}

/**
 * Decode a base64-encoded float32 buffer into a nested JS array matching the given shape.
 */
function decodeBase64Float32(b64: string, shape: number[]): any {
  const binary = atob(b64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i)
  }
  const floats = new Float32Array(bytes.buffer)
  return reshapeFlat(floats, shape)
}

function reshapeFlat(flat: Float32Array, shape: number[]): any {
  if (shape.length === 0) return flat[0]
  if (shape.length === 1) return Array.from(flat)
  const outerSize = shape[0]
  const innerSize = flat.length / outerSize
  const innerShape = shape.slice(1)
  const result: any[] = []
  for (let i = 0; i < outerSize; i++) {
    result.push(reshapeFlat(flat.subarray(i * innerSize, (i + 1) * innerSize), innerShape))
  }
  return result
}

/**
 * An attribution sweep as the page keeps it: its tensors as plain nested arrays. Also used for
 * a sweep an assistant run sends.
 */
export function decodeAttributionRun(raw: unknown): AttributionRun {
  const decoded = decodeTensorData(raw) as Record<string, unknown>
  const values = (tensor: unknown) =>
    tensor && typeof tensor === 'object' && 'values' in tensor ? (tensor as { values: unknown }).values : tensor
  const out: Record<string, unknown> = { ...decoded }
  for (const key of ['heads', 'heads_se', 'heads_pairs', 'layers', 'layers_se', 'dla']) out[key] = values(decoded[key]) ?? null
  for (const key of ['position_pairs', 'position_classes']) out[key] = ((decoded[key] as unknown[] | undefined) ?? []).map(values)
  return out as unknown as AttributionRun
}

/**
 * A Model Diff layers run as the page keeps it: its token distances as nested arrays. Also used
 * for a run an assistant run sends.
 */
export function decodeLayersRun(raw: unknown): LayersRun {
  const decoded = decodeTensorData(raw) as Record<string, unknown>
  const tensor = decoded.token_distance
  const values = tensor && typeof tensor === 'object' && 'values' in tensor ? (tensor as { values: unknown }).values : tensor
  return { ...decoded, token_distance: values ?? [] } as unknown as LayersRun
}

/**
 * Recursively decode any base64-encoded TensorData objects in an activation response.
 * Converts `{ values: "<base64>", encoding: "base64_float32", shape: [...] }` to nested arrays.
 */
export function decodeTensorData(obj: any): any {
  if (obj == null || typeof obj !== 'object') return obj

  // Check if this is a base64-encoded TensorData
  if (obj.encoding === 'base64_float32' && typeof obj.values === 'string' && Array.isArray(obj.shape)) {
    return {
      ...obj,
      values: decodeBase64Float32(obj.values, obj.shape),
      encoding: undefined,
    }
  }

  // Recurse into arrays
  if (Array.isArray(obj)) {
    return obj.map(decodeTensorData)
  }

  // Recurse into objects
  const decoded: any = {}
  for (const key of Object.keys(obj)) {
    decoded[key] = decodeTensorData(obj[key])
  }
  return decoded
}

// Dataset types
export interface DatasetMetadata {
  dataset_id: string
  name: string
  size_bytes: number
  num_tokens: number
  created_at: string
}

export interface DatasetDetail extends DatasetMetadata {
  preview: string
}

export interface GenericDatasetInfo {
  id: string  // e.g., "generic:tinystories"
  name: string  // e.g., "Tinystories"
  description?: string
}

// Training types
export type JobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'

export type GpuType = 't4' | 'a10g' | 'a100'

export interface GpuPricingInfo {
  gpu_type: GpuType
  display_name: string
  rate_per_hour: number
  description: string
  nano_tokens_per_sec: number
  mini_tokens_per_sec: number
}

export interface TrainingJobRequest {
  dataset_id: string
  base_model: 'nano' | 'mini'
  model_name: string
  epochs?: number
  batch_size?: number
  learning_rate?: number
  seq_len?: number
  gpu_type?: GpuType
  overwrite_existing?: boolean
}

export interface CustomModelCount {
  trained_count: number
  uploaded_count: number
  total_count: number
  max_allowed: number
}

export interface UploadedModelInfo {
  model_id: string
  name: string
  file_size_bytes: number
  num_parameters: number | null
  num_layers: number | null
  num_heads: number | null
  hidden_dim: number | null
  vocab_size: number | null
  max_seq_len: number | null
  uploaded_at: string
  model_type: 'uploaded'
}

export interface ModelUploadResponse {
  model_id: string
  name: string
  file_size_bytes: number
  num_parameters: number | null
  num_layers: number | null
  status: string
}

export interface TrainingJobResponse {
  job_id: string
  status: JobStatus
  model_name: string
  dataset_id: string
  config: {
    epochs: number
    batch_size: number
    learning_rate: number
    seq_len: number
    model_config: string
  }
  created_at: string
  estimated_minutes: number
  estimated_cost_usd: number
}

export interface TrainingProgress {
  job_id: string
  status: JobStatus
  current_epoch: number
  total_epochs: number
  current_step: number
  total_steps: number
  train_loss: number | null
  val_loss: number | null
  train_ppl: number | null
  val_ppl: number | null
  elapsed_seconds: number
  estimated_remaining_seconds: number
  last_update: string | null
  error_message: string | null
}

export interface TrainingEstimate {
  estimated_minutes: number
  estimated_cost_usd: number
  total_tokens: number
  tokens_per_epoch: number
  warning: string | null
}

export interface TrainingJobListItem {
  job_id: string
  status: JobStatus
  model_name: string
  dataset_name: string
  created_at: string
  current_epoch: number
  total_epochs: number
}

export interface CustomModelInfo {
  model_id: string
  name: string
  base_config: string
  dataset_id: string
  dataset_name: string
  trained_at: string
  val_loss: number
  parameters: number
}

export interface TrainingStreamEvent {
  type: 'progress' | 'completed' | 'error' | 'cancelled'
  job_id?: string
  status?: JobStatus
  current_epoch?: number
  total_epochs?: number
  train_loss?: number | null
  val_loss?: number | null
  train_ppl?: number | null
  val_ppl?: number | null
  elapsed_seconds?: number
  estimated_remaining_seconds?: number
  model_name?: string
  message?: string
}

export interface GenerateRequest {
  prompt: string
  model: string
  max_tokens?: number
  temperature?: number
  top_k?: number
  top_p?: number
  // End at the model's end-of-sequence token, with max_tokens as a cap (otherwise exactly max_tokens)
  stop_at_eos?: boolean
  // Streaming only: ID to stop the generation by (see stopGeneration)
  generation_id?: string
  // Streaming only: a saved probe (for this model) that scores every token as it's generated
  probe_id?: number
}

export interface GenerateResponse {
  text: string
  prompt: string
  model: string
  prompt_tokens: number
  generated_tokens: number
  total_tokens: number
  temperature: number
  top_k: number | null
  top_p: number | null
}

export interface ModelInfo {
  name: string
  // null only for an uploaded model whose file the backend couldn't read yet
  parameters: number | null
  layers: number | null
  heads: number | null
  hidden_dim: number | null
  vocab_size: number | null
}

export interface HealthResponse {
  status: string
  available_models: string[]
}

// Why a generation ended: its end-of-sequence token, max_tokens, or a stop request
export type FinishReason = 'eos' | 'length' | 'stop'

export interface GenerationDone {
  prompt_tokens?: number
  generated_tokens?: number
  finish_reason?: FinishReason | null
  charged_usd?: number
  // Streams with activations: none if stopped before any tokens were generated
  activation_id?: string | null
}

interface StreamEvent extends GenerationDone {
  type: 'start' | 'token' | 'status' | 'probe' | 'done' | 'error'
  text?: string
  prompt?: string
  generation_id?: string
  status?: 'capturing'
  message?: string
  // Probe events
  start?: number
  tokens?: string[]
  scores?: (number | null)[]
}

// A monitoring probe's scores of positions start.. (each position once, in order)
export interface ProbeScoreChunk {
  start: number
  tokens: string[]
  scores: (number | null)[]
  prompt_tokens: number
}

export interface GenerationStreamHandlers {
  onToken: (text: string) => void
  onStart?: (generationId: string) => void
  // Generation is done and activations are being captured (streams with activations)
  onCapturing?: () => void
  // A monitoring probe scored more tokens (requests with a probe_id)
  onProbe?: (chunk: ProbeScoreChunk) => void
  onDone?: (done: GenerationDone) => void
  onError?: (message: string) => void
}

const DEFAULT_TIMEOUT_MS = 30_000
// Slow calls wait at least as long as the backend can take to complete them (plus margin), so
// the browser doesn't give up on a request that still completes and is charged.
// GPU calls run on Modal inference workers, which may take up to 600s to start and 600s to
// run (A10G); the backend waits for them without a limit of its own.
const GPU_TIMEOUT_MS = 1_215_000
// The backend waits up to 30s, 60s or 600s for the SAE service, depending on the call
const SAE_QUICK_TIMEOUT_MS = 45_000
const SAE_LIST_SOURCES_TIMEOUT_MS = 75_000
const SAE_TIMEOUT_MS = 615_000
// Uploads include sending the file (up to 500MB for models, ~670MB of base64 for SAEs)
const UPLOAD_TIMEOUT_MS = 900_000
// Starting training reads the dataset's metadata from storage and spawns the job on Modal
const TRAINING_START_TIMEOUT_MS = 120_000
// Geometry comparisons run on the backend's CPU (a few hundred small SVDs at most)
const GEOMETRY_COMPARE_TIMEOUT_MS = 60_000
// Atlases are read from the SAE volume through Modal's API (summaries run to a few MB)
const ATLAS_READ_TIMEOUT_MS = 60_000
// Stored runs are read from the blob store, some through the backend (a few MB at most)
const RUN_READ_TIMEOUT_MS = 60_000
// An intervention runs on the circuits worker, which may take up to 600s to start and 600s to
// run (CIRCUIT_TIMEOUT_SECONDS in backend/services/modal_circuits.py); the backend waits for it
// without a limit of its own
const CIRCUIT_TIMEOUT_MS = 1_215_000
// Explaining a feature runs Claude on the backend for at most EXPLAIN_DEADLINE_SECONDS (240s);
// a request waiting on another request's run of the same feature waits that plus
// CLAIM_GRACE_SECONDS (30s), both in backend/core/autointerp/budget.py
const AUTOINTERP_EXPLAIN_TIMEOUT_MS = 285_000
// A generation test has Claude write its texts on the backend for at most
// GENERATION_DEADLINE_SECONDS (120s, in backend/core/autointerp/budget.py), then reads them in
// one call to an inference worker (a GPU call, see GPU_TIMEOUT_MS)
const AUTOINTERP_GENERATION_TIMEOUT_MS = GPU_TIMEOUT_MS + 125_000

async function fetchWithTimeout(
  input: string,
  init?: RequestInit,
  timeoutMs: number = DEFAULT_TIMEOUT_MS,
): Promise<Response> {
  const controller = new AbortController()
  const id = setTimeout(() => controller.abort(), timeoutMs)
  try {
    return await fetch(input, { ...init, signal: controller.signal })
  } catch (err: any) {
    if (err.name === 'AbortError') {
      throw new Error(`Request timed out after ${timeoutMs}ms`)
    }
    throw err
  } finally {
    clearTimeout(id)
  }
}

/**
 * A failed response as an Error. Its message is FastAPI's detail (a string, or a list of
 * validation errors); `code` is the response's own, when it has one beside its detail
 * (STORAGE_FULL, expired, lost, read_limit), `status` the HTTP status, and `run` an expired
 * run's record.
 */
export type ApiError = Error & { code?: string; status?: number; run?: unknown }

/** The code a failed request answered with (STORAGE_FULL when a save doesn't fit the storage limit). */
export function errorCode(err: unknown): string | undefined {
  return err instanceof Error ? (err as ApiError).code : undefined
}

async function responseError(response: Response, fallback: string): Promise<ApiError> {
  const body = await response.json().catch(() => ({}))
  const detail = body?.detail
  const withCode = (message: string): ApiError => {
    const error: ApiError = new Error(message)
    error.status = response.status
    if (typeof body?.code === 'string') error.code = body.code
    if (body?.run && typeof body.run === 'object') error.run = body.run
    return error
  }
  // A 402 is a short balance, except an assistant chat's budget (BUDGET_REACHED, OVER_BUDGET)
  if (response.status === 402) return withCode(detail === 'BUDGET_REACHED' || detail === 'OVER_BUDGET' ? detail : 'INSUFFICIENT_CREDITS')
  if (typeof detail === 'string') return withCode(detail)
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0]
    const field = Array.isArray(first?.loc) ? first.loc.filter((part: unknown) => part !== 'body').join('.') : ''
    return withCode(field ? `${field}: ${first?.msg ?? fallback}` : first?.msg ?? fallback)
  }
  return withCode(`${fallback}: ${response.statusText}`)
}

class OzeraAPIClient {
  private baseUrl: string

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl
  }

  /**
   * Check API health and get available models.
   */
  async health(): Promise<HealthResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/health`)

    if (!response.ok) {
      throw new Error(`Health check failed: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * List available models.
   */
  async listModels(): Promise<string[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/models`)

    if (!response.ok) {
      throw new Error(`Failed to list models: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get information about a specific model (free: answered without a GPU).
   */
  async getModelInfo(modelName: string): Promise<ModelInfo> {
    const response = await fetchWithTimeout(`${this.baseUrl}/models/${modelName}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get model info: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Prepare a model for inference (pre-loads and caches it).
   * For custom models, this triggers download from Modal volume if needed.
   */
  async prepareModel(modelName: string): Promise<{ status: string; model: string; parameters: number | null; layers: number | null }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/models/${modelName}/prepare`, {
      method: 'POST',
      headers: getAuthHeaders(),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to prepare model: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Generate text from a prompt.
   */
  async generate(request: GenerateRequest): Promise<GenerateResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/generate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Generation failed: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Generate text with streaming (Server-Sent Events).
   * Charged for max_tokens up front and settled to the tokens used when the stream ends.
   */
  generateStream(request: GenerateRequest, handlers: GenerationStreamHandlers, signal?: AbortSignal): Promise<void> {
    return this.streamGeneration('/generate/stream', request, handlers, signal)
  }

  /**
   * Generate text with activation capture, streaming the text as it's generated.
   * The done event carries the activation ID.
   */
  generateWithActivationsStream(request: GenerateRequest, handlers: GenerationStreamHandlers, signal?: AbortSignal): Promise<void> {
    return this.streamGeneration('/generate/with-activations/stream', request, handlers, signal)
  }

  /**
   * Stop a streaming generation. Its stream then ends with a done event (finish_reason
   * 'stop'), charged for the tokens generated so far.
   */
  async stopGeneration(generationId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/generate/${encodeURIComponent(generationId)}/stop`, {
      method: 'POST',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to stop generation: ${response.statusText}`)
    }
  }

  /**
   * POST a generation request and dispatch its Server-Sent Events to the handlers.
   * Resolves when the stream ends; aborting the signal closes it (the backend then stops
   * the generation), rejecting with an AbortError.
   */
  private async streamGeneration(
    path: string,
    request: GenerateRequest,
    handlers: GenerationStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
      signal,
    })

    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      // Check for insufficient credits (402 Payment Required)
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Streaming failed: ${response.statusText}`)
    }

    const reader = response.body?.getReader()
    if (!reader) {
      throw new Error('Failed to get response reader')
    }

    const decoder = new TextDecoder('utf-8')
    let buffer = ''
    let ended = false

    try {
      while (true) {
        const { done, value } = await reader.read()

        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')

        // Keep the last incomplete line in buffer
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue

          let event: StreamEvent
          try {
            event = JSON.parse(line.slice(6))
          } catch (e) {
            console.error('Failed to parse SSE data:', e)
            continue
          }

          switch (event.type) {
            case 'start':
              if (event.generation_id) handlers.onStart?.(event.generation_id)
              break
            case 'token':
              if (event.text) handlers.onToken(event.text)
              break
            case 'status':
              if (event.status === 'capturing') handlers.onCapturing?.()
              break
            case 'probe':
              handlers.onProbe?.({
                start: event.start ?? 0,
                tokens: event.tokens ?? [],
                scores: event.scores ?? [],
                prompt_tokens: event.prompt_tokens ?? 0,
              })
              break
            case 'done':
              ended = true
              handlers.onDone?.(event)
              break
            case 'error':
              ended = true
              handlers.onError?.(event.message || 'Generation failed')
              break
          }
        }
      }
    } finally {
      reader.releaseLock()
      notifyCreditsChanged()
    }

    if (!ended) {
      handlers.onError?.('The connection was lost before generation finished.')
    }
  }

  /**
   * Get activation data by ID.
   */
  async getActivations(activationId: string): Promise<ActivationData> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get activations: ${response.statusText}`)
    }

    const data = await response.json()
    return decodeTensorData(data)
  }

  /**
   * Get activation summary (metadata only, no tensors).
   * Enhanced with layer info and tensor info for lazy loading.
   */
  async getActivationSummary(activationId: string): Promise<ActivationSummaryWithInfo> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}/summary`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get activation summary: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get activations for a specific layer (lazy loading).
   * Use this to load individual layers on-demand instead of loading all at once.
   */
  async getLayerActivations(activationId: string, layerIdx: number): Promise<{ layer_idx: number; activations: Record<string, any> }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}/layer/${layerIdx}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get layer activations: ${response.statusText}`)
    }

    const data = await response.json()
    return decodeTensorData(data)
  }

  /**
   * Get the first `dims` hidden dimensions of every layer's residual stream and of the
   * input embeddings: all the generation flow visualization reads, instead of every layer in full.
   */
  async getFlowActivations(activationId: string, dims: number): Promise<FlowActivations> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}/flow?dims=${dims}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get flow activations: ${response.statusText}`)
    }

    const data = await response.json()
    return decodeTensorData(data)
  }

  /**
   * Get a specific top-level tensor (lazy loading).
   * Valid tensor names: token_embeddings, positional_embeddings, combined_embeddings, final_layer_norm, logits,
   * top_k_logits, logit_lens, logit_attribution
   */
  async getTensorActivation(
    activationId: string,
    tensorName: string,
  ): Promise<{ tensor_name: string; data: TensorData | TopKLogits | LogitLens | LogitAttribution }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}/tensor/${tensorName}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get tensor activation: ${response.statusText}`)
    }

    const data = await response.json()
    return decodeTensorData(data)
  }

  /**
   * List all stored activations.
   */
  async listActivations(): Promise<ActivationSummary[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to list activations: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Delete activation data.
   */
  async deleteActivations(activationId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/activations/${activationId}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to delete activations: ${response.statusText}`)
    }
  }

  // ============= Dataset Management =============

  /**
   * Upload a dataset file.
   */
  async uploadDataset(file: File): Promise<DatasetMetadata> {
    const formData = new FormData()
    formData.append('file', file)

    const response = await fetchWithTimeout(`${this.baseUrl}/datasets/upload`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    }, UPLOAD_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Upload failed: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get the user's currently uploaded dataset, if any.
   */
  async getCurrentDataset(): Promise<DatasetMetadata | null> {
    const response = await fetchWithTimeout(`${this.baseUrl}/datasets/current`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      return null
    }

    const data = await response.json()
    return data?.dataset || null
  }

  /**
   * List generic datasets available for training.
   */
  async listGenericDatasets(): Promise<GenericDatasetInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/datasets/generic/list`)

    if (!response.ok) {
      throw new Error(`Failed to list generic datasets: ${response.statusText}`)
    }

    const data = await response.json()
    return data.datasets
  }

  // ============= Training Jobs =============

  /**
   * Get GPU pricing information.
   */
  async getGpuPricing(): Promise<{ pricing: GpuPricingInfo[]; default_gpu: GpuType }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/gpu-pricing`)

    if (!response.ok) {
      throw new Error(`Failed to get GPU pricing: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get training cost estimate.
   */
  async getTrainingEstimate(
    datasetId: string,
    baseModel: 'nano' | 'mini',
    epochs: number,
    batchSize: number,
    seqLen: number,
    gpuType: GpuType = 'a10g'
  ): Promise<TrainingEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset_id: datasetId,
        base_model: baseModel,
        epochs,
        batch_size: batchSize,
        seq_len: seqLen,
        gpu_type: gpuType,
      }),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to get estimate: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Start a training job.
   */
  async startTrainingJob(request: TrainingJobRequest): Promise<TrainingJobResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/jobs`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, TRAINING_START_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to start training: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * List training jobs for the current user.
   */
  async listTrainingJobs(): Promise<TrainingJobListItem[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/jobs`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to list jobs: ${response.statusText}`)
    }

    const data = await response.json()
    return data.jobs
  }

  /**
   * Get training job status.
   */
  async getTrainingJobStatus(jobId: string): Promise<TrainingProgress> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/jobs/${jobId}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get job status: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Stream training job progress via SSE.
   */
  async streamTrainingProgress(
    jobId: string,
    onProgress: (event: TrainingStreamEvent) => void,
    onComplete?: (modelName: string) => void,
    onError?: (message: string) => void
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/training/jobs/${jobId}/stream`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to stream progress: ${response.statusText}`)
    }

    const reader = response.body?.getReader()
    if (!reader) {
      throw new Error('Failed to get response reader')
    }

    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.slice(6)
            try {
              const event: TrainingStreamEvent = JSON.parse(data)

              if (event.type === 'progress') {
                onProgress(event)
              } else if (event.type === 'completed') {
                if (onComplete && event.model_name) {
                  onComplete(event.model_name)
                }
                return
              } else if (event.type === 'error') {
                if (onError && event.message) {
                  onError(event.message)
                }
                return
              } else if (event.type === 'cancelled') {
                if (onError) {
                  onError('Training was cancelled')
                }
                return
              }
            } catch (e) {
              console.error('Failed to parse SSE data:', e)
            }
          }
        }
      }
    } finally {
      reader.releaseLock()
    }
  }

  /**
   * Cancel a training job.
   */
  async cancelTrainingJob(jobId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/jobs/${jobId}/cancel`, {
      method: 'POST',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to cancel job: ${response.statusText}`)
    }
  }

  // ============= Custom Models =============

  /**
   * Get count of custom models for current user.
   */
  async getCustomModelCount(): Promise<CustomModelCount> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/count`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to get model count: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * List custom trained models.
   */
  async listCustomModels(): Promise<CustomModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to list custom models: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Delete a custom model.
   */
  async deleteCustomModel(modelId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/${modelId}`, {
      method: 'DELETE',
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to delete model: ${response.statusText}`)
    }
  }

  /**
   * Download a custom model as a zip file.
   */
  async downloadCustomModel(modelId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/${modelId}/download`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to download model: ${response.statusText}`)
    }

    // Get the blob and trigger download
    const blob = await response.blob()
    const url = window.URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${modelId}.zip`
    document.body.appendChild(a)
    a.click()
    window.URL.revokeObjectURL(url)
    document.body.removeChild(a)
  }

  // ============= Model Upload =============

  /**
   * Upload a .safetensors model file.
   */
  async uploadModel(
    file: File,
    modelName: string,
    overwriteExisting: boolean = false
  ): Promise<ModelUploadResponse> {
    const formData = new FormData()
    formData.append('file', file)
    formData.append('model_name', modelName)
    formData.append('overwrite_existing', String(overwriteExisting))

    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/upload`, {
      method: 'POST',
      headers: {
        ...getAuthHeaders(),
      },
      body: formData,
    }, UPLOAD_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to upload model: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * List uploaded models for the current user.
   */
  async listUploadedModels(): Promise<UploadedModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/uploaded`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to list uploaded models: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Delete an uploaded model.
   */
  async deleteUploadedModel(modelId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/training/models/uploaded/${modelId}`, {
      method: 'DELETE',
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to delete uploaded model: ${response.statusText}`)
    }
  }

  // ============= Open-Source Models =============

  /**
   * List all available open-source models.
   */
  async listOpenSourceModels(): Promise<OpenSourceModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/models`)

    if (!response.ok) {
      throw new Error(`Failed to list open-source models: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get info for a specific open-source model.
   */
  async getOpenSourceModelInfo(modelId: string): Promise<OpenSourceModelInfo> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/models/${modelId}`)

    if (!response.ok) {
      throw new Error(`Failed to get open-source model info: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * List open-source models grouped by family.
   */
  async listOpenSourceFamilies(): Promise<ModelFamilyInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/families`)

    if (!response.ok) {
      throw new Error(`Failed to list model families: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Check cache status for an open-source model.
   */
  async getOpenSourceCacheStatus(modelId: string): Promise<ModelCacheStatus> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/cache/${modelId}/status`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get cache status: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Trigger download of an open-source model to Modal cache.
   */
  async downloadOpenSourceModel(modelId: string, force: boolean = false): Promise<ModelDownloadResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/cache/${modelId}/download?force=${force}`, {
      method: 'POST',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to download model: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Delete cached open-source model.
   */
  async deleteOpenSourceCache(modelId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/cache/${modelId}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to delete cached model: ${response.statusText}`)
    }
  }

  /**
   * Warmup an open-source model (pre-load into GPU memory).
   */
  async warmupOpenSourceModel(modelId: string): Promise<{ status: string; model: string; display_name: string; parameters: number; gpu_tier: string }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/models/${modelId}/warmup`, {
      method: 'POST',
      headers: getAuthHeaders(),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to warmup model: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Generate text using an open-source model.
   */
  async generateOpenSource(request: GenerateRequest): Promise<GenerateResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/generate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Generation failed: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Stream text generation using an open-source model.
   */
  async generateOpenSourceStream(
    request: GenerateRequest,
    onToken: (token: string) => void,
    onStart?: (prompt: string) => void,
    onDone?: () => void,
    onError?: (error: string) => void
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/open-source/generate/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Streaming failed: ${response.statusText}`)
    }

    const reader = response.body?.getReader()
    if (!reader) {
      throw new Error('Failed to get response reader')
    }

    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()

        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.slice(6)

            try {
              const event: StreamEvent = JSON.parse(data)

              switch (event.type) {
                case 'start':
                  if (onStart && event.prompt) {
                    onStart(event.prompt)
                  }
                  break

                case 'token':
                  if (event.text) {
                    onToken(event.text)
                  }
                  break

                case 'done':
                  if (onDone) {
                    onDone()
                  }
                  break

                case 'error':
                  if (onError && event.message) {
                    onError(event.message)
                  }
                  break
              }
            } catch (e) {
              console.error('Failed to parse SSE data:', e)
            }
          }
        }
      }
    } finally {
      reader.releaseLock()
      notifyCreditsChanged()
    }
  }

  /**
   * Generate text with activations using an open-source model.
   */
  async generateOpenSourceWithActivations(request: GenerateRequest): Promise<GenerateWithActivationsResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/open-source/generate/with-activations`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Generation with activations failed: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  // ============= Activation Patching =============

  /**
   * Capture source activations for patching.
   */
  async captureActivations(request: CaptureActivationsRequest): Promise<CaptureActivationsResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/capture`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Failed to capture activations: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * List all captured activations.
   */
  async listCapturedActivations(): Promise<CapturedActivationSummary[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/activations`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to list captured activations: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get detailed info for a captured activation.
   */
  async getCapturedActivation(activationId: string): Promise<CapturedActivationDetail> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/activations/${activationId}`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get captured activation: ${response.statusText}`)
    }

    const data = await response.json()
    return decodeTensorData(data)
  }

  /**
   * Delete a specific captured activation.
   */
  async deleteCapturedActivation(activationId: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/activations/${activationId}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to delete captured activation: ${response.statusText}`)
    }
  }

  /**
   * Clear all captured activations.
   */
  async clearCapturedActivations(): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/activations`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to clear captured activations: ${response.statusText}`)
    }
  }

  /**
   * Run a full patching experiment (captures source, then runs patching).
   */
  async runPatchingExperiment(request: RunPatchingRequest): Promise<PatchingResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/run`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Failed to run patching experiment: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Run patching with pre-captured activations.
   */
  async runPatchingWithCaptured(request: RunPatchingWithCapturedRequest): Promise<PatchingResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/run-with-captured`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json()
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      throw new Error(error.detail || `Failed to run patching with captured: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Get list of available models for patching.
   */
  async getPatchingModels(): Promise<PatchingModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/models`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to get patching models: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get layer info for a specific model (for patch configuration).
   */
  async getModelLayerInfo(modelId: string): Promise<ModelLayerInfo> {
    const response = await fetchWithTimeout(`${this.baseUrl}/patching/models/${modelId}/layers`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Failed to get model layer info: ${response.statusText}`)
    }

    return response.json()
  }

  // ============= Attribution =============

  /**
   * The built-in attribution tasks, each with a few example pairs.
   */
  async listAttributionTasks(): Promise<AttributionTask[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/tasks`)
    if (!response.ok) throw await responseError(response, 'Failed to load tasks')
    return response.json()
  }

  /**
   * Models attribution runs on, with their layers and heads.
   */
  async getAttributionModels(): Promise<AttributionModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/models`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to load models')
    return response.json()
  }

  /**
   * Read an uploaded CSV/TSV/JSONL file into prompt pairs (nothing is stored).
   */
  async parseAttributionPairs(file: File): Promise<ParsedPairs> {
    const formData = new FormData()
    formData.append('file', file)
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/tasks/parse`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: formData,
    })
    if (!response.ok) throw await responseError(response, 'Failed to read the file')
    return response.json()
  }

  /**
   * Estimate an attribution run's cost: a sweep, exact patching of cells, or an ablation.
   */
  async estimateAttribution(request: {
    kind: 'sweep' | 'verify' | 'ablate'
    model: string
    pairs: PairSpec
    cells?: Cell[]
    methods?: AblationMethod[]
  }): Promise<AttributionEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the run')
    return response.json()
  }

  /**
   * Attribution patching over a pair set (one GPU call; charged).
   */
  async runAttribution(request: { model: string; pairs: PairSpec; metric?: MetricName | null }): Promise<AttributionRun> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'The sweep failed')
    notifyCreditsChanged()
    return decodeAttributionRun(await response.json())
  }

  /**
   * Exact activation patching of cells (one GPU call; charged).
   */
  async verifyAttribution(request: {
    model: string
    pairs: PairSpec
    metric?: MetricName | null
    cells: Cell[]
    pairs_key?: string
  }): Promise<VerifyResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/verify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Patching failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Ablate components against random sets of as many (one GPU call; charged).
   */
  async ablateComponents(request: {
    model: string
    pairs: PairSpec
    metric?: MetricName | null
    components: Component[]
    methods: AblationMethod[]
    seed?: number
    pairs_key?: string
  }): Promise<AblateResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/attribution/ablate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'The ablation failed')
    notifyCreditsChanged()
    return response.json()
  }

  // ============= Model Diff =============

  /**
   * The pairs of models that can be compared (the user's custom models first).
   */
  async getDiffPairs(): Promise<DiffPair[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/pairs`, { headers: getAuthHeaders() })
    if (!response.ok) throw await responseError(response, 'Failed to load the model pairs')
    return response.json()
  }

  /**
   * The built-in text samples, each with a few of its texts.
   */
  async listDiffSamples(): Promise<DiffSample[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/samples`)
    if (!response.ok) throw await responseError(response, 'Failed to load the text samples')
    return response.json()
  }

  /**
   * Estimate a Model Diff run's cost: the layers, the directions at one, or a patch.
   */
  async estimateDiff(request: {
    kind: 'layers' | 'directions' | 'patch'
    base: string
    other: string
    chat_template?: boolean
    texts?: TextSpec
    prompt?: string
  }): Promise<DiffEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the run')
    return response.json()
  }

  /**
   * Compare two models at every layer and token (one GPU call; charged).
   */
  async runDiffLayers(request: { base: string; other: string; texts: TextSpec; chat_template?: boolean }): Promise<LayersRun> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/layers`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'The comparison failed')
    notifyCreditsChanged()
    return decodeLayersRun(await response.json())
  }

  /**
   * The directions two models differ along at one layer, and what adding them does (one GPU call; charged).
   */
  async runDiffDirections(request: {
    base: string
    other: string
    texts: TextSpec
    layer: number
    chat_template?: boolean
    seed?: number
  }): Promise<DirectionsRun> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/directions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Finding directions failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Patch one model's activations into the other on one prompt (one GPU call; charged).
   */
  async runDiffPatch(request: {
    base: string
    other: string
    prompt: string
    donor: Donor
    kind: PatchKind
    chat_template?: boolean
  }): Promise<PatchRun> {
    const response = await fetchWithTimeout(`${this.baseUrl}/diff/patch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Patching failed')
    notifyCreditsChanged()
    return response.json()
  }

  // ============= Circuit Tracing =============

  /**
   * The models that can be traced, each with its transcoder sets.
   */
  async getCircuitModels(): Promise<CircuitModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/models`)
    if (!response.ok) throw await responseError(response, 'Failed to load models')
    return response.json()
  }

  async estimateCircuit(request: TraceRequest): Promise<TraceEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the graph')
    return response.json()
  }

  /**
   * Start a graph job (charged its estimate now; a failed job is refunded all but the GPU time it used).
   */
  async submitCircuitJob(request: TraceRequest): Promise<CircuitJob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, TRAINING_START_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to start the graph')
    notifyCreditsChanged()
    return response.json()
  }

  /** The user's graphs, newest first. */
  async listCircuitJobs(): Promise<CircuitJob[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/jobs`, { headers: getAuthHeaders() }, ATLAS_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to load your graphs')
    return (await response.json()).jobs
  }

  async getCircuitJob(jobId: string): Promise<CircuitJob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/jobs/${encodeURIComponent(jobId)}`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to load the graph job')
    return response.json()
  }

  /** A completed job's graph (read from the SAE volume through the backend). */
  async getCircuitGraph(jobId: string): Promise<CircuitGraph> {
    const response = await fetchWithTimeout(
      `${this.baseUrl}/circuits/jobs/${encodeURIComponent(jobId)}/graph`,
      { headers: getAuthHeaders() },
      ATLAS_READ_TIMEOUT_MS,
    )
    if (!response.ok) throw await responseError(response, 'Failed to load the graph')
    return response.json()
  }

  async estimateIntervention(request: InterveneRequest): Promise<InterveneEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/intervene/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the intervention')
    return response.json()
  }

  /**
   * Scale a graph's feature nodes and read the target again, next to control sets (one GPU call; charged).
   */
  async runIntervention(request: InterveneRequest): Promise<InterveneResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/circuits/intervene`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, CIRCUIT_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'The intervention failed')
    notifyCreditsChanged()
    return response.json()
  }

  // ============= Figure Export =============

  /**
   * The venue presets a figure can be exported for, in the order they're offered.
   */
  async getExportPresets(): Promise<ExportPreset[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/presets`)
    if (!response.ok) throw await responseError(response, 'Failed to load the export presets')
    return response.json()
  }

  /**
   * Export attention heatmap as publication-ready figure.
   * Returns the file as a Blob for download.
   */
  async exportAttentionHeatmap(request: AttentionHeatmapExportRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/attention-heatmap`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to export attention heatmap: ${response.statusText}`)
    }

    return response.blob()
  }

  /**
   * Export multi-head attention heatmap as publication-ready figure.
   * Returns the file as a Blob for download.
   */
  async exportMultiHeadHeatmap(request: MultiHeadHeatmapExportRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/attention-heatmap/multi-head`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to export multi-head heatmap: ${response.statusText}`)
    }

    return response.blob()
  }

  /**
   * Export a generation's logit lens as publication-ready figure.
   * Returns the file as a Blob for download.
   */
  async exportLogitLens(request: LogitLensExportRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/logit-lens`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to export logit lens: ${response.statusText}`)
    }

    return response.blob()
  }

  /**
   * Export one position's logit attribution as publication-ready figure.
   * Returns the file as a Blob for download.
   */
  async exportLogitAttribution(request: LogitAttributionExportRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/logit-attribution`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to export logit attribution: ${response.statusText}`)
    }

    return response.blob()
  }

  /**
   * Export a chart's data as a publication-ready figure (every lab's charts).
   * Returns the file as a Blob for download.
   */
  async exportDataFigure(request: DataFigureRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/figure`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to export the figure')
    return response.blob()
  }

  /**
   * Export multiple figures as a ZIP archive.
   * Returns the ZIP file as a Blob for download.
   */
  async exportBatch(request: BatchExportRequest): Promise<Blob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/export/batch`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    })

    if (!response.ok) {
      const error = await response.json()
      throw new Error(error.detail || `Failed to batch export: ${response.statusText}`)
    }

    return response.blob()
  }

  // ============= Probe Lab =============

  /**
   * List the built-in probe datasets (free).
   */
  async listProbeDatasets(): Promise<ProbeDatasetSummary[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/datasets`)
    if (!response.ok) throw await responseError(response, 'Failed to list probe datasets')
    return response.json()
  }

  /**
   * Get a built-in probe dataset with its rows (free).
   */
  async getProbeDataset(datasetId: string): Promise<ProbeDatasetDetail> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/datasets/${encodeURIComponent(datasetId)}`)
    if (!response.ok) throw await responseError(response, 'Failed to load the dataset')
    return response.json()
  }

  /**
   * Read an uploaded CSV/TSV/JSONL file into (text, label) rows. Nothing is stored (free).
   */
  async parseProbeDataset(file: File): Promise<ParsedProbeDataset> {
    const form = new FormData()
    form.append('file', file)
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/datasets/parse`, {
      method: 'POST',
      headers: getAuthHeaders(),
      body: form,
    })
    if (!response.ok) throw await responseError(response, 'Failed to read the file')
    return response.json()
  }

  /**
   * List the models probes can be trained on (free).
   */
  async getProbeModels(): Promise<ProbeModelInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/models`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to list models')
    return response.json()
  }

  /**
   * Estimate a probe training run's cost from its size (free).
   */
  async estimateProbeRun(request: {
    model: string
    num_examples: number
    total_chars: number
    chat_template: boolean
    kind?: 'train' | 'ablate' | 'sae'
    method?: ProbeMethod
    sae?: SaeRef
  }): Promise<ProbeEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the run')
    return response.json()
  }

  /**
   * Train probes at every layer (one GPU call; charged).
   */
  async trainProbes(request: TrainProbesRequest): Promise<ProbeRunResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Probe training failed')
    notifyCreditsChanged()
    return decodeTensorData(await response.json())
  }

  /**
   * Score texts token by token with a saved or inline probe (one GPU call; charged).
   */
  async scoreProbe(request: ScoreProbeRequest): Promise<ScoreProbeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/score`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Probe scoring failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Estimate a steering run's cost (free).
   */
  async estimateSteering(request: {
    model: string
    prompt_chars: number
    num_alphas: number
    ablate: boolean
    max_tokens: number
  }): Promise<SteeringEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/steer/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate steering')
    return response.json()
  }

  /**
   * Generate with a probe's direction added at several strengths, next to a baseline (one GPU call; charged).
   */
  async steerProbe(request: SteerProbeRequest): Promise<SteerProbeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/steer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Steering failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Ablate a probe's direction everywhere and test what changes over a dataset (one GPU call; charged).
   */
  async ablateProbe(request: AblateProbeRequest): Promise<AblateProbeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/ablate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Ablation failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Estimate a generalization run's cost from its datasets' sizes (free).
   */
  async estimateGeneralization(request: {
    model: string
    transfer_model?: string | null
    datasets: { num_examples: number; total_chars: number }[]
    chat_template: boolean
    test_fraction: number
  }): Promise<ProbeEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/generalize/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the run')
    return response.json()
  }

  /**
   * Train probes on each dataset and test them on every other, optionally across a base/instruct pair (one GPU call; charged).
   */
  async generalizeProbes(request: GeneralizeRequest): Promise<GeneralizeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/generalize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Generalization run failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * SAEs that read a model's residual stream: Ozera's (nano, mini) and ones the user loaded on the SAE page (free).
   */
  async listProbeSaes(model: string): Promise<ProbeSaeInfo[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/saes?model=${encodeURIComponent(model)}`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to list SAEs')
    return response.json()
  }

  /**
   * Compare a probe with an SAE at its layer: nearest features, and sparse vs dense probes (one GPU call; charged).
   */
  async saeProbe(request: SaeProbeRequest): Promise<SaeProbeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/sae`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'SAE comparison failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * List the user's saved probes.
   */
  async listProbes(model?: string): Promise<SavedProbe[]> {
    const query = model ? `?model=${encodeURIComponent(model)}` : ''
    const response = await fetchWithTimeout(`${this.baseUrl}/probes${query}`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to list saved probes')
    return response.json()
  }

  /**
   * Save a probe from a training run.
   */
  async saveProbe(request: SaveProbeRequest): Promise<SavedProbe> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to save the probe')
    return response.json()
  }

  /**
   * Get a saved probe, optionally with its weights (for exporting it).
   */
  async getProbe(probeId: number, includeWeights = false): Promise<SavedProbe> {
    const response = await fetchWithTimeout(
      `${this.baseUrl}/probes/${probeId}${includeWeights ? '?include_weights=true' : ''}`,
      { headers: getAuthHeaders() },
    )
    if (!response.ok) throw await responseError(response, 'Failed to load the probe')
    return response.json()
  }

  /**
   * Delete a saved probe.
   */
  async deleteProbe(probeId: number): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/probes/${probeId}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to delete the probe')
  }

  // ============= Geometry Lab =============

  /**
   * List the built-in concepts (free).
   */
  async listGeometryConcepts(): Promise<ConceptSummary[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/concepts`)
    if (!response.ok) throw await responseError(response, 'Failed to list concepts')
    return response.json()
  }

  /**
   * Get a built-in concept with its templates (free).
   */
  async getGeometryConcept(conceptId: string): Promise<ConceptDetail> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/concepts/${encodeURIComponent(conceptId)}`)
    if (!response.ok) throw await responseError(response, 'Failed to load the concept')
    return response.json()
  }

  /**
   * Estimate a geometry run's cost (free).
   */
  async estimateGeometryRun(request: { model: string; concept: ConceptSpec; chat_template: boolean }): Promise<GeometryEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the run')
    return response.json()
  }

  /**
   * Read a concept's geometry at every layer, with shape tests (one GPU call; charged).
   */
  async runGeometry(request: GeometryRunRequest): Promise<GeometryRun> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Geometry run failed')
    notifyCreditsChanged()
    return decodeTensorData(await response.json())
  }

  /**
   * Align one run's class means at a layer with another run's at every layer (CPU; free).
   */
  async compareGeometry(request: CompareRequest): Promise<CompareResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/compare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GEOMETRY_COMPARE_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Comparison failed')
    return response.json()
  }

  /**
   * Estimate a steering run's cost (free).
   */
  async estimateGeometrySteer(request: SteerRequest): Promise<SteerEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/steer/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate steering')
    return response.json()
  }

  /**
   * Walk an eval prompt from one value to another along the concept's manifold and along a
   * straight line, reading the next-token distribution at each step (one GPU call; charged).
   */
  async steerGeometry(request: SteerRequest): Promise<SteerResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/steer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Steering failed')
    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Estimate an SAE run's cost (free).
   */
  async estimateGeometrySae(request: GeometrySaeRequest): Promise<GeometrySaeEstimate> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/sae/estimate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    })
    if (!response.ok) throw await responseError(response, 'Failed to estimate the SAE run')
    return response.json()
  }

  /**
   * Read a concept through an SAE at the layer it reads: tuning curves, restricted-support R²
   * and a capture / shatter / dilute verdict (one GPU call; charged).
   */
  async saeGeometry(request: GeometrySaeRequest): Promise<GeometrySaeResult> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/sae`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, GPU_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'SAE run failed')
    notifyCreditsChanged()
    return decodeTensorData(await response.json())
  }

  // Atlas: feature statistics over a corpus, communities and their geometry (jobs charged when submitted; reads free)

  private async atlasPost<T>(path: string, body: unknown, fallback: string, timeout = DEFAULT_TIMEOUT_MS): Promise<T> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/atlas/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(body),
    }, timeout)
    if (!response.ok) throw await responseError(response, fallback)
    return response.json()
  }

  async listAtlasCorpora(): Promise<AtlasCorpus[]> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/atlas/corpora`)
    if (!response.ok) throw await responseError(response, 'Failed to list corpora')
    return response.json()
  }

  /** An SAE's stored atlases on a model, and any job computing one. */
  async atlasStatus(request: { model: string; sae: SaeRef }): Promise<AtlasStatus> {
    return this.atlasPost('status', request, 'Failed to load the atlas status', ATLAS_READ_TIMEOUT_MS)
  }

  async estimateAtlas(request: AtlasJobRequest): Promise<AtlasEstimate> {
    return this.atlasPost('estimate', request, 'Failed to estimate the atlas')
  }

  /** Start an atlas job (charged its estimate now; a failed job is refunded all but the GPU time it used). */
  async submitAtlasJob(request: AtlasJobRequest): Promise<AtlasJob> {
    const job = await this.atlasPost<AtlasJob>('jobs', request, 'Failed to start the atlas job', TRAINING_START_TIMEOUT_MS)
    notifyCreditsChanged()
    return job
  }

  async getAtlasJob(jobId: string): Promise<AtlasJob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/geometry/atlas/jobs/${encodeURIComponent(jobId)}`, {
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to load the atlas job')
    return response.json()
  }

  async atlasSummary(ref: AtlasRef): Promise<AtlasSummary> {
    return this.atlasPost('summary', ref, 'Failed to load the atlas', ATLAS_READ_TIMEOUT_MS)
  }

  async atlasCommunity(ref: AtlasRef, community: number): Promise<AtlasCommunity> {
    return this.atlasPost('community', { ...ref, community }, 'Failed to load the community', ATLAS_READ_TIMEOUT_MS)
  }

  async atlasFeatures(request: AtlasFeaturesRequest): Promise<AtlasFeaturesResponse> {
    return this.atlasPost('features', request, 'Failed to load features', ATLAS_READ_TIMEOUT_MS)
  }

  async atlasFeature(ref: AtlasRef, feature: number): Promise<AtlasFeature> {
    return this.atlasPost('feature', { ...ref, feature }, 'Failed to load the feature', ATLAS_READ_TIMEOUT_MS)
  }

  /** Every stored atlas of an SAE, on any model (for the SAE browser). */
  async atlasLookup(sae: SaeRef): Promise<AtlasMeta[]> {
    const result = await this.atlasPost<{ atlases: AtlasMeta[] }>('lookup', { sae }, 'Failed to look up corpus statistics', ATLAS_READ_TIMEOUT_MS)
    return result.atlases
  }

  // Autointerp: explanations of SAE features (reads free and shared; explaining one is charged its usage)

  private async autointerpPost<T>(path: string, body: unknown, fallback: string, timeout = DEFAULT_TIMEOUT_MS): Promise<T> {
    const response = await fetchWithTimeout(`${this.baseUrl}/autointerp/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(body),
    }, timeout)
    if (!response.ok) throw await responseError(response, fallback)
    return response.json()
  }

  /** Whether an SAE's features can be explained from its atlas on a model, and the price of one. */
  async autointerpStatus(request: { model: string; sae: SaeRef; corpus?: string }): Promise<AutointerpStatus> {
    return this.autointerpPost('status', request, 'Failed to load the autointerp status', ATLAS_READ_TIMEOUT_MS)
  }

  /** A feature's explanation and scores, top tokens, and the tokens its decoder row promotes. */
  async autointerpFeature(ref: AutointerpFeatureRef): Promise<FeatureAutointerp> {
    return this.autointerpPost('feature', ref, 'Failed to load the explanation', ATLAS_READ_TIMEOUT_MS)
  }

  /** Explain and score a feature (charged its usage; free when it's already explained). */
  async explainFeature(ref: AutointerpFeatureRef & { explainer?: string; scorer?: string }): Promise<ExplainResponse> {
    try {
      const result = await this.autointerpPost<ExplainResponse>('explain', ref, 'Failed to explain the feature', AUTOINTERP_EXPLAIN_TIMEOUT_MS)
      if (result.cost > 0) notifyCreditsChanged()
      return result
    } catch (err) {
      // A run whose requests failed is still charged the tokens they used
      notifyCreditsChanged()
      throw err
    }
  }

  /** Explanations of an SAE's features, for labels (features without one are left out). */
  async featureLabels(request: { sae: SaeRef; model?: string; features: number[] }): Promise<LabelsResponse> {
    return this.autointerpPost('labels', request, 'Failed to load feature labels')
  }

  /** What a job would explain, its expected charge, and about what it would hold. */
  async estimateAutointerpJob(request: JobRequest): Promise<JobEstimate> {
    return this.autointerpPost('estimate', request, 'Failed to estimate the job', ATLAS_READ_TIMEOUT_MS)
  }

  /** Start a job (it holds what counting can cost now, then its upper bound; settled on usage). */
  async submitAutointerpJob(request: JobRequest): Promise<AutointerpJob> {
    const job = await this.autointerpPost<AutointerpJob>('jobs', request, 'Failed to start the job', TRAINING_START_TIMEOUT_MS)
    notifyCreditsChanged()
    return job
  }

  async getAutointerpJob(jobId: string): Promise<AutointerpJob> {
    const response = await fetchWithTimeout(`${this.baseUrl}/autointerp/jobs/${encodeURIComponent(jobId)}`, {
      headers: getAuthHeaders(),
    }, ATLAS_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to load the job')
    return response.json()
  }

  /** A page of an atlas's explained features, filtered and sorted. */
  async explainedFeatures(request: FeaturesRequest): Promise<FeaturesResponse> {
    return this.autointerpPost('features', request, 'Failed to load explanations', ATLAS_READ_TIMEOUT_MS)
  }

  /** An atlas's scores against its random-direction controls, with one pair of models. */
  async autointerpSummary(request: { model: string; sae: SaeRef; corpus: string; explainer?: string; scorer?: string }): Promise<SummaryResponse> {
    return this.autointerpPost('summary', request, 'Failed to load the summary', ATLAS_READ_TIMEOUT_MS)
  }

  /** A feature's explain set and the scorer's mistakes on its explanation (the one shown, or the explanation or hypothesis named). */
  async featureExamples(ref: AutointerpFeatureRef & ExplanationSource): Promise<ExamplesResponse> {
    return this.autointerpPost('examples', ref, 'Failed to load the examples', ATLAS_READ_TIMEOUT_MS)
  }

  /** Score the user's own explanation of a feature on its held-out set (charged its usage; free when already scored). */
  async scoreHypothesis(request: AutointerpFeatureRef & { text: string; scorer?: string }): Promise<HypothesisResponse> {
    try {
      // Scoring runs Claude on the backend for at most EXPLAIN_DEADLINE_SECONDS, like explaining
      const result = await this.autointerpPost<HypothesisResponse>('hypothesis', request, 'Failed to score the hypothesis', AUTOINTERP_EXPLAIN_TIMEOUT_MS)
      if (result.cost > 0) notifyCreditsChanged()
      return result
    } catch (err) {
      // A run whose requests failed is still charged the tokens they used
      notifyCreditsChanged()
      throw err
    }
  }

  async deleteHypothesis(id: number): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/autointerp/hypotheses/${id}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    })
    if (!response.ok) throw await responseError(response, 'Failed to delete the hypothesis')
  }

  /**
   * Generation test of an explanation or a hypothesis: Claude writes texts from it, and a GPU
   * call reads them through the model and SAE (charged both; free when already stored).
   */
  async generationTest(request: AutointerpFeatureRef & ExplanationSource & { generator?: string }): Promise<GenerationTestResponse> {
    try {
      const result = await this.autointerpPost<GenerationTestResponse>('generation-test', request, 'Failed to run the generation test', AUTOINTERP_GENERATION_TIMEOUT_MS)
      if (result.cost > 0) notifyCreditsChanged()
      return result
    } catch (err) {
      // A test that failed part-way is still charged the tokens Claude used
      notifyCreditsChanged()
      throw err
    }
  }

  /** Names of an atlas's communities (each one's newest, for the atlas as stored now). */
  async communityNames(ref: { model: string; sae: SaeRef; corpus: string }): Promise<CommunityName[]> {
    const result = await this.autointerpPost<{ names: CommunityName[] }>('communities', ref, 'Failed to load community names', ATLAS_READ_TIMEOUT_MS)
    return result.names
  }

  /** Download every explanation an atlas shows, with its scores, as CSV or JSON. */
  async exportExplanations(request: { model: string; sae: SaeRef; corpus: string; format: 'csv' | 'json' }, name: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/autointerp/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(request),
    }, ATLAS_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to export explanations')
    const url = window.URL.createObjectURL(await response.blob())
    const a = document.createElement('a')
    a.href = url
    a.download = `${name}.${request.format}`
    document.body.appendChild(a)
    a.click()
    window.URL.revokeObjectURL(url)
    document.body.removeChild(a)
  }
}

// ============= SAE API Types =============

export interface ExternalSAEInfo {
  id: string
  path: string
  source?: string
  source_id?: string
  display_name?: string
  base_model?: string
  hookpoint?: string
  activation_type?: string
  d_input?: number
  d_hidden?: number
  created_at?: string
  num_parameters?: number
  extra?: Record<string, any>
}

export interface SAEListResponse {
  models: {
    [modelName: string]: {
      num_layers: number
      d_model: number
      sae_d_hidden: number
      saes: Array<{
        layer: number
        activation_type: 'residual' | 'mlp_output'
        path: string
        d_input?: number
        d_hidden?: number
        activation?: string
        created_at?: string
        num_parameters?: number
        training?: {
          final_loss?: number
          final_l0?: number
          dead_features?: number
        }
      }>
    }
  }
  external_saes?: ExternalSAEInfo[]
  total_saes: number
}

export interface ExternalSAELoadRequest {
  repo_id: string
  hookpoint?: string
  name?: string
}

export interface ExternalSAELoadResponse {
  status?: string
  sae_id?: string
  display_name?: string
  source?: string
  source_id?: string
  base_model?: string
  hookpoint?: string
  d_input?: number
  d_hidden?: number
  activation_type?: string
  extra?: Record<string, any>
  error?: string
}

export interface ExternalSAESourcesResponse {
  repo_id: string
  available: Array<{
    hookpoint: string
    repo_id: string
    d_in?: number
    num_latents?: number
    k?: number
    layer?: number
    width?: number
    l0?: number
    site?: string
    error?: string
    [key: string]: any
  }>
  count: number
  error?: string
}

export interface ExternalSAEFeatureInfoResponse {
  sae_id: string
  feature_id: number
  d_input: number
  d_hidden: number
  decoder_direction: number[]
  decoder_norm: number
  encoder_weights: number[]
  encoder_bias: number | null
  display_name: string
  activation_type: string
  error?: string
}

export interface ExternalSAEUploadRequest {
  name: string
  weights_base64: string
  config?: Record<string, any>
}

export interface SAEAnalyzeRequest {
  model: 'nano' | 'mini'
  layer: number
  activation_type: 'residual' | 'mlp_output'
  text: string
  top_k?: number
}

export interface ExternalSAEAnalyzeRequest {
  sae_id: string
  text: string
  top_k?: number
}

export interface SAEAnalyzeResponse {
  tokens: string[]
  token_ids: number[]
  num_tokens: number
  model: string
  layer: number
  activation_type: string
  features: {
    shape: [number, number]
    sparse_activations: Array<Record<string, number>>
    l0_per_token: number[]
  }
  top_features: Array<{
    token_idx: number
    token: string
    feature_id: number
    activation: number
  }>
  metrics: {
    avg_l0: number
    max_activation: number
    num_active_features: number
    total_features: number
  }
  error?: string
}

export interface SAEFeatureInfoResponse {
  feature_id: number
  model: string
  layer: number
  activation_type: string
  d_input: number
  d_hidden: number
  decoder_direction: number[]
  decoder_norm: number
  encoder_weights: number[]
  encoder_bias: number | null
  error?: string
}

export interface SAEAnalyzeBatchRequest {
  model: 'nano' | 'mini'
  layer: number
  activation_type: 'residual' | 'mlp_output'
  texts: string[]
  top_k_per_text?: number
}

export interface SAEAnalyzeBatchResponse {
  model: string
  layer: number
  activation_type: string
  num_texts: number
  results: Array<{
    text: string
    tokens: string[]
    num_tokens: number
    top_features: Array<{
      token_idx: number
      token: string
      feature_id: number
      activation: number
    }>
    metrics: {
      avg_l0: number
      num_active_features: number
    }
  }>
  error?: string
}

// ============= SAE API Client =============

class SAEAPIClient {
  private baseUrl: string

  constructor(baseUrl: string = API_BASE_URL) {
    // Use backend API instead of direct Modal access
    this.baseUrl = baseUrl
  }

  /**
   * List all available SAEs with metadata.
   * Requires auth and is charged (it starts the SAE GPU service).
   */
  async listSAEs(): Promise<SAEListResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/list`, {
      headers: getAuthHeaders(),
    }, SAE_QUICK_TIMEOUT_MS)

    if (!response.ok) {
      throw new Error(`Failed to list SAEs: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Analyze text through transformer + SAE.
   * Requires authentication and charges credits.
   */
  async analyzeText(request: SAEAnalyzeRequest): Promise<SAEAnalyzeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      // Check for insufficient credits (402 Payment Required)
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to analyze text: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Analyze text using an external SAE.
   * Loads the base model from HuggingFace and runs the full pipeline.
   * Requires authentication and charges credits.
   */
  async analyzeExternalSAE(request: ExternalSAEAnalyzeRequest): Promise<SAEAnalyzeResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to analyze with external SAE: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Get information about a specific SAE feature.
   * Requires authentication and charges a small fee.
   */
  async getFeatureInfo(
    model: 'nano' | 'mini',
    layer: number,
    activationType: 'residual' | 'mlp_output',
    featureId: number
  ): Promise<SAEFeatureInfoResponse> {
    const params = new URLSearchParams({
      model,
      layer: layer.toString(),
      activation_type: activationType,
      feature_id: featureId.toString(),
    })

    const response = await fetchWithTimeout(`${this.baseUrl}/sae/feature?${params}`, {
      headers: {
        ...getAuthHeaders(),
      },
    }, SAE_QUICK_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to get feature info: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Analyze multiple texts through transformer + SAE in batch.
   * Requires authentication and charges credits.
   */
  async analyzeBatch(request: SAEAnalyzeBatchRequest): Promise<SAEAnalyzeBatchResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/analyze-batch`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to analyze batch: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Compare features between two SAEs.
   * Requires authentication and charges credits.
   */
  async compareSAEs(request: SAECompareRequest): Promise<SAECompareResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/compare`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to compare SAEs: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Compute layer-by-layer CKA similarity matrix.
   * Requires authentication and charges credits.
   */
  async compareLayers(request: SAECompareLayersRequest): Promise<SAECompareLayersResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/compare-layers`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to compare layers: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * Health check endpoint.
   * Requires auth and is charged (it starts the SAE GPU service).
   */
  async health(): Promise<{ status: string; cuda_available: boolean; cuda_device: string | null }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/health`, {
      headers: getAuthHeaders(),
    })

    if (!response.ok) {
      throw new Error(`Health check failed: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  // ============= External SAE Methods =============

  /**
   * Load an external SAE from HuggingFace or Gemma Scope.
   * Requires authentication.
   */
  async loadExternalSAE(request: ExternalSAELoadRequest): Promise<ExternalSAELoadResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/load`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, SAE_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to load external SAE: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * List available hookpoints in an external SAE repository.
   */
  async listExternalSAESources(repoId: string): Promise<ExternalSAESourcesResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/list-sources`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify({ repo_id: repoId }),
    }, SAE_LIST_SOURCES_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      // A 422 (e.g. not an "org/name" repo ID) has a list of validation errors as its detail
      if (response.status === 422) {
        throw new Error('Enter a repository ID in the form org/repo-name')
      }
      throw new Error(error.detail || `Failed to list external SAE sources: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }

  /**
   * List loaded external SAEs for the current user.
   * Requires authentication.
   */
  async listLoadedExternalSAEs(): Promise<{ external_saes: ExternalSAEInfo[]; count: number }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/list-loaded`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to list loaded external SAEs: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Check if the current user already has an uploaded SAE.
   * Requires authentication.
   */
  async hasUploadedSAE(): Promise<{ has_upload: boolean; upload_name: string | null; upload_sae_id: string | null }> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/has-upload`, {
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      throw new Error(`Failed to check upload status: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Delete a loaded external SAE.
   * Requires authentication.
   */
  async deleteExternalSAE(saeId: string): Promise<{ status?: string; error?: string }> {
    const params = new URLSearchParams({ sae_id: saeId })
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/delete?${params}`, {
      method: 'DELETE',
      headers: {
        ...getAuthHeaders(),
      },
    })

    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to delete external SAE: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Get feature info for an external SAE.
   * Requires authentication and charges a small fee.
   */
  async getExternalFeatureInfo(
    saeId: string,
    featureId: number
  ): Promise<ExternalSAEFeatureInfoResponse> {
    const params = new URLSearchParams({
      sae_id: saeId,
      feature_id: featureId.toString(),
    })

    const response = await fetchWithTimeout(`${this.baseUrl}/sae/external/feature?${params}`, {
      headers: {
        ...getAuthHeaders(),
      },
    }, SAE_QUICK_TIMEOUT_MS)

    if (!response.ok) {
      if (response.status === 402) {
        throw new Error('INSUFFICIENT_CREDITS')
      }
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to get external feature info: ${response.statusText}`)
    }

    return response.json()
  }

  /**
   * Upload a user SAE (base64-encoded safetensors).
   * Requires authentication.
   */
  async uploadSAE(request: ExternalSAEUploadRequest): Promise<ExternalSAELoadResponse> {
    const response = await fetchWithTimeout(`${this.baseUrl}/sae/upload`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...getAuthHeaders(),
      },
      body: JSON.stringify(request),
    }, UPLOAD_TIMEOUT_MS)

    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      throw new Error(error.detail || `Failed to upload SAE: ${response.statusText}`)
    }

    notifyCreditsChanged()
    return response.json()
  }
}

// ============= SAE Comparison API Types =============

export interface SAECompareRequest {
  model_a: 'nano' | 'mini'
  layer_a: number
  activation_type_a: 'residual' | 'mlp_output'
  model_b: 'nano' | 'mini'
  layer_b: number
  activation_type_b: 'residual' | 'mlp_output'
  external_id_a?: string
  external_id_b?: string
  text: string
  top_k?: number
}

export interface SAECompareResponse {
  overall_similarity: number
  cka_score: number
  matched_features: number
  unmatched_a: number
  unmatched_b: number
  top_matches: Array<{
    feature_a: number
    feature_b: number
    similarity: number
    shared_tokens: string[]
    label_a: string
    label_b: string
  }>
  divergent_features_a: number[]
  divergent_features_b: number[]
  similarity_matrix_sample: number[][] | null
  feature_indices_a: number[] | null
  feature_indices_b: number[] | null
  sae_a: {
    model: string
    layer: number
    activation_type: string
    d_hidden: number
  }
  sae_b: {
    model: string
    layer: number
    activation_type: string
    d_hidden: number
  }
  tokens: string[]
  num_tokens: number
  error?: string
}

export interface SAECompareLayersRequest {
  model_a: 'nano' | 'mini'
  activation_type_a: 'residual' | 'mlp_output'
  model_b?: 'nano' | 'mini'
  activation_type_b?: 'residual' | 'mlp_output'
  external_id_a?: string
  external_id_b?: string
  text: string
}

export interface SAECompareLayersResponse {
  model_a: string
  activation_type_a: string
  layers_a: number[]
  num_layers_a: number
  model_b: string
  activation_type_b: string
  layers_b: number[]
  num_layers_b: number
  cka_matrix: number[][]
  num_tokens: number
  error?: string
}

// Export SAE client singleton
export const saeClient = new SAEAPIClient()

/**
 * The assistant (backend/api/assistant.py): chats, and messages streamed back as Server-Sent
 * Events. A turn runs on the backend whatever happens to the stream, so aborting only stops
 * listening; stop() stops the turn.
 */
class AssistantAPIClient {
  private baseUrl: string

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl
  }

  private async json<T>(path: string, init: RequestInit = {}, fallback = 'Request failed'): Promise<T> {
    const response = await fetchWithTimeout(`${this.baseUrl}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders(), ...(init.headers ?? {}) },
    })
    if (!response.ok) throw await responseError(response, fallback)
    return response.json()
  }

  models(): Promise<AssistantModels> {
    return this.json('/assistant/models', {}, 'Failed to load the assistant')
  }

  async chats(): Promise<ChatInfo[]> {
    return (await this.json<{ chats: ChatInfo[] }>('/assistant/chats', {}, 'Failed to load chats')).chats
  }

  createChat(model?: AssistantModelId, mode?: AssistantMode, budget?: number | null): Promise<ChatInfo> {
    return this.json(
      '/assistant/chats',
      { method: 'POST', body: JSON.stringify({ model: model ?? null, mode: mode ?? null, budget: budget ?? null }) },
      'Failed to start a chat',
    )
  }

  chat(id: number): Promise<ChatDetail> {
    return this.json(`/assistant/chats/${id}`, {}, 'Failed to load the chat')
  }

  /** budget: null removes it; left out, it stays */
  updateChat(id: number, patch: { title?: string; model?: AssistantModelId; mode?: AssistantMode; budget?: number | null }): Promise<ChatInfo> {
    return this.json(`/assistant/chats/${id}`, { method: 'PATCH', body: JSON.stringify(patch) }, 'Failed to update the chat')
  }

  async deleteChat(id: number): Promise<void> {
    await this.json(`/assistant/chats/${id}`, { method: 'DELETE' }, 'Failed to delete the chat')
  }

  async stop(id: number): Promise<void> {
    await this.json(`/assistant/chats/${id}/stop`, { method: 'POST' }, 'Failed to stop')
  }

  /** Send a message with the page's snapshot, dispatching the turn's events to the handlers. */
  async send(id: number, text: string, snapshot: Record<string, unknown>, handlers: AssistantStreamHandlers, signal?: AbortSignal): Promise<void> {
    await this.stream(`/assistant/chats/${id}/messages`, { text, snapshot }, handlers, signal)
  }

  /** Allow or skip a paused turn's waiting calls (each call ID: 'run' or 'skip'), dispatching the rest of the turn's events. */
  async approve(id: number, decisions: Record<string, 'run' | 'skip'>, handlers: AssistantStreamHandlers, signal?: AbortSignal): Promise<void> {
    await this.stream(`/assistant/chats/${id}/approvals`, { decisions }, handlers, signal)
  }

  private async stream(path: string, body: unknown, handlers: AssistantStreamHandlers, signal?: AbortSignal): Promise<void> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
      body: JSON.stringify(body),
      signal,
    })
    if (!response.ok) throw await responseError(response, 'The assistant failed')

    const reader = response.body?.getReader()
    if (!reader) throw new Error('Failed to get response reader')
    const decoder = new TextDecoder('utf-8')
    let buffer = ''
    let ended = false
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          let event: any
          try {
            event = JSON.parse(line.slice(6))
          } catch {
            continue
          }
          switch (event.type) {
            case 'start':
              handlers.onStart?.(event)
              break
            case 'call':
              handlers.onCall?.(event.index)
              break
            case 'text':
              if (event.text) handlers.onText?.(event.text)
              break
            case 'tool':
              handlers.onTool?.(event)
              break
            case 'ui':
              handlers.onUi?.(event.action)
              break
            case 'result':
              // Runs' results carry tensors in the wire format, as their pages' own responses do
              handlers.onResult?.({ ...event, data: decodeTensorData(event.data) })
              break
            case 'approval':
              handlers.onApproval?.(event.runs ?? [])
              break
            case 'status':
              handlers.onStatus?.(event.status, event.seconds)
              break
            case 'refusal':
              handlers.onRefusal?.(event.category ?? null)
              break
            case 'done':
              ended = true
              handlers.onDone?.(event)
              break
            case 'error':
              ended = true
              handlers.onError?.({ ...event, message: event.message || 'The assistant failed' })
              break
          }
        }
      }
    } finally {
      reader.releaseLock()
      notifyCreditsChanged()
    }
    if (!ended) handlers.onError?.({ message: 'The connection was lost; the reply is saved when it finishes' })
  }
}

export const assistantClient = new AssistantAPIClient()

/** A stored run as it was read: what lists show of it, its request with uploaded inputs put back, and its result. */
export interface ReadRun {
  run: Omit<RunDetail, 'parts' | 'inputs'>
  inputs: unknown
  result: unknown
}

/** Stored runs (backend/api/runs.py): listed, read, saved, renamed and deleted. None of it starts a GPU or charges. */
class RunsAPIClient {
  private baseUrl: string

  constructor(baseUrl: string = API_BASE_URL) {
    this.baseUrl = baseUrl
  }

  /** A page of the user's runs: every page's, or one app page's. */
  async list(options: { page?: string; saved?: boolean; sort?: RunSort; limit?: number; offset?: number } = {}): Promise<RunListResponse> {
    const params = new URLSearchParams({ sort: options.sort ?? 'newest', limit: String(options.limit ?? 50), offset: String(options.offset ?? 0) })
    if (options.page) params.set('page', options.page)
    if (options.saved != null) params.set('saved', String(options.saved))
    const response = await fetchWithTimeout(`${this.baseUrl}/runs?${params}`, { headers: getAuthHeaders() }, RUN_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to load your runs')
    return response.json()
  }

  /** A run with its request and its parts (410, code "expired", once its result is gone). */
  async get(id: string): Promise<RunDetail> {
    const response = await fetchWithTimeout(`${this.baseUrl}/runs/${encodeURIComponent(id)}`, { headers: getAuthHeaders() }, RUN_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to load the run')
    return response.json()
  }

  /**
   * A part's JSON. From its signed URL when it has one: a bare fetch, since the bucket refuses a
   * request with any custom header, and the same URL again comes from the browser's cache.
   * Otherwise through the backend. Parts are stored gzipped; the browser decodes them.
   */
  async part(id: string, part: RunPart): Promise<unknown> {
    const response = part.url
      ? await fetchWithTimeout(part.url, undefined, RUN_READ_TIMEOUT_MS)
      : await fetchWithTimeout(
          `${this.baseUrl}/runs/${encodeURIComponent(id)}/parts/${encodeURIComponent(part.name)}`,
          { headers: getAuthHeaders() },
          RUN_READ_TIMEOUT_MS,
        )
    if (!response.ok) throw part.url ? new Error('Failed to read the run') : await responseError(response, 'Failed to read the run')
    return response.json()
  }

  /** What the account stores: used of the limit, the runs, and the lines for chats, saved probes, the custom model, dataset and uploaded SAE. */
  async usage(): Promise<RunUsage> {
    const response = await fetchWithTimeout(`${this.baseUrl}/runs/usage`, { headers: getAuthHeaders() }, RUN_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to load your storage')
    return response.json()
  }

  /**
   * Rename a run, save it (it is then kept until deleted and counts against the storage limit)
   * or stop saving it. A Save that doesn't fit fails with code STORAGE_FULL and a message that
   * says what is used and the two ways out.
   */
  async update(id: string, change: { title?: string; saved?: boolean }): Promise<StoredRun> {
    const response = await fetchWithTimeout(
      `${this.baseUrl}/runs/${encodeURIComponent(id)}`,
      { method: 'PATCH', headers: { 'Content-Type': 'application/json', ...getAuthHeaders() }, body: JSON.stringify(change) },
      RUN_READ_TIMEOUT_MS,
    )
    if (!response.ok) throw await responseError(response, 'Failed to update the run')
    // What the account stores changed: the menu's storage line follows
    if (change.saved != null) notifyCreditsChanged()
    return response.json()
  }

  /** A run whole: what the list shows of it, its request with uploaded inputs put back, and its result. */
  async download(id: string): Promise<ReadRun> {
    const { parts, inputs, ...run } = await this.get(id)
    const read: Record<string, unknown> = {}
    for (const part of parts) read[part.name] = await this.part(id, part)
    const resolve = (value: unknown): unknown => {
      if (Array.isArray(value)) return value.map(resolve)
      if (value && typeof value === 'object') {
        const entries = Object.entries(value as Record<string, unknown>)
        if (entries.length === 1 && entries[0][0] === '$blob') return read[`in-${String(entries[0][1])}`] ?? value
        return Object.fromEntries(entries.map(([key, v]) => [key, resolve(v)]))
      }
      return value
    }
    return { run, inputs: resolve(inputs), result: read.result ?? null }
  }

  /** Delete a run: its result, the inputs no other run uses, and its row. */
  async delete(id: string): Promise<void> {
    const response = await fetchWithTimeout(`${this.baseUrl}/runs/${encodeURIComponent(id)}`, { method: 'DELETE', headers: getAuthHeaders() }, RUN_READ_TIMEOUT_MS)
    if (!response.ok) throw await responseError(response, 'Failed to delete the run')
    notifyCreditsChanged()
  }
}

export const runsClient = new RunsAPIClient()

// Export singleton instance
export const apiClient = new OzeraAPIClient()

// Export class for custom instances
export default OzeraAPIClient
