/** The assistant (backend/api/assistant.py). */

export type AssistantModelId = 'claude-sonnet-5-5' | 'claude-opus-5-5' | 'claude-haiku-5-5'

/** manual: every tool call waits for the user's approval; auto: tool calls run without asking */
export type AssistantMode = 'manual' | 'auto'

export interface AssistantModelInfo {
  id: AssistantModelId
  name: string
  free: boolean
  /** About what a message costs (an estimate, USD) */
  per_message: number
  /** About what a chat's first call holds */
  first_hold: number
}

export interface AssistantModels {
  available: boolean
  default: AssistantModelId
  free_model: AssistantModelId
  free_per_day: number
  free_left: number
  models: AssistantModelInfo[]
}

/**
 * A tool call waiting for the user's approval: a run with its quote (services/assistant_runs.py),
 * or in manual mode a read or ui call (free: no details, estimate 0).
 */
export interface PendingRun {
  id: string
  name: string
  kind: 'read' | 'ui' | 'run' | null
  chip: string
  title: string
  /** [label, value] pairs: what runs */
  details: [string, string][]
  /** The expected charge (USD) */
  estimate: number
  /** The most it holds or needs the balance to cover, when that's more than the estimate */
  hold: number | null
  note: string
}

export interface ChatInfo {
  id: number
  title: string
  model: AssistantModelId
  status: 'idle' | 'running' | 'awaiting_approval'
  tokens: number
  cost: number
  created_at: string
  updated_at: string
  /** Tool calls waiting for Allow or Skip */
  pending: PendingRun[] | null
  mode: AssistantMode
  /** A hard cap on everything the chat costs (USD), or null */
  budget: number | null
  /** What its runs were charged (cost is its replies) */
  run_cost: number
  /** Everything it has cost: replies and runs */
  spent: number
}

/** A run's quote, as its approval card shows it */
export type RunQuote = Omit<PendingRun, 'id' | 'name' | 'chip' | 'kind'>

export interface ToolChipInfo {
  id: string
  name: string
  kind: 'read' | 'ui' | 'run' | null
  chip: string
  error?: boolean
  status?: 'running' | 'pricing' | 'approval' | 'done' | 'error' | 'skipped'
  /** A run: what its service charged */
  charged?: number
  /** A run started in auto mode: its quote */
  auto?: RunQuote
  /** A run that wasn't run because it didn't fit in the chat's budget */
  blocked?: 'budget'
  /** A run that was kept in the account: its ID and the page it opens on (so the chip opens it after a reload, and on a later day) */
  run_id?: string
  run_page?: string
}

export type TurnStatus =
  | 'running' | 'done' | 'max_tokens' | 'refused' | 'stopped' | 'budget' | 'limit' | 'full' | 'error' | 'approval' | 'awaiting_approval' | 'skipped'

/** A reply's text and tool calls in the order it made them (a tool by its ID in tools) */
export type TurnPart = { type: 'text'; text: string } | { type: 'tool'; id: string }

export interface ChatTurn {
  turn: number
  text: string
  page: string | null
  reply: string
  /** Missing from an older backend: reply, then tools */
  parts?: TurnPart[]
  tools: ToolChipInfo[]
  status: TurnStatus
  detail: { message?: string; category?: string | null; code?: string }
  cost: number
  free: boolean
  created_at: string
}

export interface ChatDetail extends ChatInfo {
  turns: ChatTurn[]
}

/** A value set_inputs sets (patches come as a list of objects) */
export type FieldValue = string | number | boolean | Record<string, unknown>[]

/** An action a ui tool sends to the page (see core/assistant/pages.py) */
export type UiAction =
  | { type: 'navigate'; page: string; route: string }
  | { type: 'set_inputs'; page: string; fields: Record<string, FieldValue> }
  | { type: 'highlight'; page: string; control: string }

/**
 * A run's full result, for the page it opens in (services/assistant_runs.py): page is null for
 * a run with nothing to open (its feature labels are refreshed instead, `labels` the SAE key).
 */
export interface RunResult {
  id: string
  tool: string
  page: string | null
  route?: string | null
  labels?: string | null
  data: unknown
}

export interface TurnSummary {
  status: TurnStatus
  message?: string
  category?: string | null
  code?: string
  cost: number
  free: boolean
  chat_cost: number | null
  tokens: number | null
  free_left: number
  /** status approval: the balance, for the card */
  balance?: number
}

export interface AssistantStreamHandlers {
  onStart?: (info: { turn: number; free: boolean; model: string; resumed?: boolean }) => void
  onCall?: (index: number) => void
  onText?: (text: string) => void
  onTool?: (tool: ToolChipInfo) => void
  onUi?: (action: UiAction) => void
  onResult?: (result: RunResult) => void
  onApproval?: (runs: PendingRun[]) => void
  onStatus?: (status: string, seconds?: number) => void
  onRefusal?: (category: string | null) => void
  onDone?: (summary: TurnSummary) => void
  onError?: (summary: Partial<TurnSummary> & { message: string }) => void
}
