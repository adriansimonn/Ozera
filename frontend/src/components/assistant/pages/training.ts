/**
 * The Custom Models page's assistant bridge: the training form (TrainingPanel), and what the
 * page lists (the user's custom models and recent jobs). The assistant fills the form and points
 * at Start Training; only the user starts a job.
 */

import type { BridgeParts } from '../../../hooks/useAssistantPage'
import { asNumber, asString, round, type ControlSpec, type Fields } from './common'

export const TRAINING_CONTROLS: ControlSpec[] = [
  { id: 'dataset' },
  { id: 'architecture' },
  { id: 'model_name' },
  { id: 'gpu' },
  { id: 'epochs' },
  { id: 'batch_size' },
  { id: 'learning_rate' },
  { id: 'seq_len' },
  { id: 'start_button' },
]

const GPUS = ['t4', 'a10g', 'a100'] as const
const BATCH_SIZES = [8, 16, 32, 64]
const SEQ_LENS = [128, 256, 512]
const GENERIC = 'generic:'

export interface TrainingFormArgs {
  /** 'uploaded', 'upload-new', or a built-in corpus's ID (generic:<name>) */
  datasetSource: string
  setDatasetSource: (source: string) => void
  uploaded: { name: string; tokens: number } | null
  corpora: string[]
  architecture: 'nano' | 'mini'
  setArchitecture: (config: 'nano' | 'mini') => void
  modelName: string
  setModelName: (name: string) => void
  gpu: string
  setGpu: (gpu: (typeof GPUS)[number]) => void
  epochs: number
  setEpochs: (n: number) => void
  batchSize: number
  setBatchSize: (n: number) => void
  learningRate: number
  setLearningRate: (rate: number) => void
  seqLen: number
  setSeqLen: (n: number) => void
  estimate: { estimated_minutes: number; estimated_cost_usd: number; warning?: string | null } | null
  starting: boolean
}

/** The training form's inputs and the page's own estimate. */
export function trainingFormBridge(a: TrainingFormArgs): BridgeParts {
  return {
    controls: TRAINING_CONTROLS.map((c) => c.id),
    tools: [],
    snapshot: () => ({
      page: 'training',
      dataset: a.datasetSource.startsWith(GENERIC)
        ? a.datasetSource.slice(GENERIC.length)
        : a.uploaded ? `uploaded: ${a.uploaded.name} (${a.uploaded.tokens} tokens)` : 'none uploaded',
      built_in_corpora: a.corpora.map((id) => id.replace(GENERIC, '')),
      architecture: a.architecture,
      model_name: a.modelName || null,
      gpu: a.gpu,
      epochs: a.epochs,
      batch_size: a.batchSize,
      learning_rate: a.learningRate,
      seq_len: a.seqLen,
      estimate_usd: a.estimate ? round(a.estimate.estimated_cost_usd, 2) : null,
      estimated_minutes: a.estimate ? round(a.estimate.estimated_minutes, 0) : null,
      estimate_warning: a.estimate?.warning || undefined,
      starting: a.starting || undefined,
    }),
    apply: (fields: Fields) => {
      const dataset = asString(fields.dataset)
      if (dataset === 'uploaded') a.setDatasetSource('uploaded')
      else if (dataset && a.corpora.includes(GENERIC + dataset)) a.setDatasetSource(GENERIC + dataset)
      const architecture = asString(fields.architecture)
      if (architecture === 'nano' || architecture === 'mini') a.setArchitecture(architecture)
      const name = asString(fields.model_name)
      if (name != null) a.setModelName(name.trim())
      const gpu = asString(fields.gpu)
      if (gpu && (GPUS as readonly string[]).includes(gpu)) a.setGpu(gpu as (typeof GPUS)[number])
      const epochs = asNumber(fields.epochs)
      // The slider moves in steps of 5
      if (epochs != null) a.setEpochs(Math.max(5, Math.min(100, Math.round(epochs / 5) * 5)))
      const batch = asNumber(fields.batch_size)
      if (batch != null && BATCH_SIZES.includes(batch)) a.setBatchSize(batch)
      const rate = asNumber(fields.learning_rate)
      if (rate != null) a.setLearningRate(Math.max(1e-5, Math.min(1e-2, rate)))
      const seqLen = asNumber(fields.seq_len)
      if (seqLen != null && SEQ_LENS.includes(seqLen)) a.setSeqLen(seqLen)
    },
  }
}

/** What the page lists besides the form: the user's custom models and recent jobs. */
export function trainingListBridge(a: {
  models: { name: string; type: 'trained' | 'uploaded'; base?: string | null }[]
  jobs: { model_name?: string | null; status: string; error?: string | null }[]
  running: { epoch?: number | null; epochs?: number | null; status: string } | null
}): BridgeParts {
  return {
    controls: [],
    tools: [],
    snapshot: () => ({
      custom_models: a.models.map((m) => ({ name: m.name, kind: m.type, base: m.base ?? undefined })),
      recent_jobs: a.jobs.slice(0, 5).map((j) => ({ model_name: j.model_name ?? null, status: j.status, error: j.error ? j.error.slice(0, 200) : undefined })),
      running_job: a.running ?? undefined,
    }),
    apply: () => false,
  }
}
