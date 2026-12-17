/**
 * Stored runs (backend/api/runs.py): every charged lab run is kept in the user's account when it
 * finishes, for 30 days; an expired one stays listed as a record.
 */

/** What a run's response says about its storing */
export type Stored =
  | { kept: true; run_id: string; bytes: number; expires_at: string }
  | { kept: false; reason: 'error' | 'too_large' }

export interface RunModel {
  role: string
  id: string
  kind: 'ozera' | 'open' | 'custom'
  /** A custom model's version when the run was made (null for shared models) */
  version: string | null
  revision: string | null
}

export interface StoredRun {
  /** The run's ID: what its response called run_id */
  id: string
  kind: string
  view: string | null
  /** The app page it belongs to */
  page: string | null
  /** Its kind as a list names it ("Probe sweep") */
  label: string
  title: string
  model: string | null
  models: RunModel[]
  /** Display facts; `line` is what a list prints under the title */
  summary: { line?: string } & Record<string, unknown>
  status: 'stored' | 'expired' | 'lost'
  saved: boolean
  bytes: number
  cost: number | null
  /** UTC */
  created_at: string
  expires_at: string | null
}

export interface RunPart {
  /** `result`, or `in-<sha256>` for an uploaded input the request refers to as {"$blob": sha256} */
  name: string
  bytes: number
  /** A signed URL to read it from directly (with a bare fetch), or null: read it through the backend */
  url: string | null
}

export interface RunDetail extends StoredRun {
  inputs: unknown
  parts: RunPart[]
}

export interface RunUsage {
  runs: number
  bytes: number
  recent_bytes: number
  saved_bytes: number
  limit_bytes: number
}

export interface RunListResponse {
  runs: StoredRun[]
  total: number
  usage: RunUsage
}

export type RunSort = 'newest' | 'largest'
