/**
 * Stored runs (backend/api/runs.py): every charged lab run is kept in the user's account when it
 * finishes, for 30 days, or until it is deleted once saved (saved runs count against the
 * storage limit); an expired one stays listed as a record.
 */

/**
 * What a run's response says about its storing. A follow-up of a saved run is saved with it
 * (`saved`), unless the storage limit is full (`note`): it is then kept unsaved for its own 30 days.
 * One that follows a run that couldn't be kept isn't kept either (`parent`).
 */
export type Stored =
  | { kept: true; run_id: string; bytes: number; expires_at: string | null; saved?: boolean; note?: 'storage_full' }
  | { kept: false; reason: 'error' | 'too_large' | 'parent' }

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
  /** For a follow-up (a verify of a sweep), the ID of the run it follows: kept, saved and deleted with it */
  parent?: string | null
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
  /** "unkept": a generation that couldn't be stored, held by the server for a few hours */
  status: 'stored' | 'expired' | 'lost' | 'unkept'
  saved: boolean
  /** A stored generation's attention: kept, or dropped once its own time has passed */
  attention?: 'kept' | 'dropped' | null
  attention_expires_at?: string | null
  /** A custom model it was made on has since been retrained, replaced or deleted */
  model_changed?: boolean
  /** The kind of input of the user's own it ran on, which can be saved under a name (null on a built-in one) */
  input?: 'dataset' | 'pairs' | 'texts' | 'concept' | null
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
  /** application/json, or application/octet-stream for a stored generation's attention */
  type?: string
  /** A signed URL to read it from directly (with a bare fetch), or null: read it through the backend */
  url: string | null
}

export interface RunDetail extends StoredRun {
  inputs: unknown
  parts: RunPart[]
  /** Its follow-ups that still have their result, newest first */
  follow_ups?: StoredRun[]
}

/** Something besides runs that counts against the storage limit */
export interface StorageLine {
  id: 'inputs' | 'chats' | 'probes' | 'model' | 'dataset' | 'sae'
  label: string
  /** How many there are, where it is a count of things (saved inputs) */
  items?: number
  /** Its real size */
  bytes: number
  /** What it counts for against the limit (bytes in the database count 12.5 times) */
  counted_bytes: number
}

export interface RunUsage {
  /** Stored runs, saved or not, and their size */
  runs: number
  bytes: number
  /** Unsaved runs' bytes: kept 30 days, outside the limit */
  recent_bytes: number
  /** What saved runs count for */
  saved_bytes: number
  saved_runs?: number
  /** Everything counted against the limit */
  used_bytes?: number
  limit_bytes: number
  lines?: StorageLine[]
  /** What each purchased dollar adds to the limit, and how many days an unsaved run is kept */
  bytes_per_usd?: number
  recent_days?: number
}

/** A run that can't be opened: expired (its record is left), missing, or unreadable right now */
export interface RunGoneInfo {
  id: string
  code: 'expired' | 'lost' | 'missing' | 'error'
  /** The server's line: "Expired 12 Nov" */
  message: string
  /** What is left of it: its record, with the settings that weren't the user's text */
  run: (StoredRun & { inputs?: unknown }) | null
}

export interface RunListResponse {
  runs: StoredRun[]
  total: number
  usage: RunUsage
}

export type RunSort = 'newest' | 'largest'
