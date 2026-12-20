/**
 * Saved inputs (backend/api/inputs.py): a dataset, pair set, text set or concept of the user's
 * own that a run used, saved under a name from that run. Each page's picker lists its kind, and
 * a run names one by its ID (`saved`) instead of sending it again. A saved input counts against
 * the storage limit and never expires.
 */

export type InputKind = 'dataset' | 'pairs' | 'texts' | 'concept'

export interface SavedInput {
  id: number
  kind: InputKind
  /** The app page whose picker offers it */
  page: string | null
  name: string
  /**
   * What a list shows of it without reading it. dataset: rows, positive, chars, label_names;
   * pairs: pairs, answers, chars; texts: texts, chars; concept: values, templates, structure
   */
  meta: Record<string, unknown>
  /** Its stored size, and what it counts for against the limit */
  bytes: number
  counted_bytes: number
  /** When it was saved (UTC) */
  created_at: string | null
}

/** What saving answers: the input, and whether this content already had a name (it keeps it) */
export interface SavedInputResult extends SavedInput {
  existing: boolean
}

/** A saved input with what it holds: rows, pairs, texts, or a custom concept */
export interface SavedInputContent<T = unknown> extends SavedInput {
  content: T
}
