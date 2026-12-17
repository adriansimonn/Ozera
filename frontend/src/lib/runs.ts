/**
 * Stored runs on the pages: which page a run opens on, how one is read from the account, and for
 * each kind the page loader that puts it back on screen with its inputs in the form (the
 * loaders the assistant's bridge already uses for a run it made).
 *
 * A run is opened by its address, `?run=<id>` on its page (hooks/useRunParam.ts). Reading one
 * starts no GPU and charges nothing.
 */

import {
  decodeAttributionRun,
  decodeLayersRun,
  decodeTensorData,
  isJsonPart,
  runsClient,
  type ReadRun,
  type SAEAnalyzeResponse,
} from '../api/client'
import type { CircuitGraph } from '../types/circuits'
import type { PatchingResult, RunPatchingRequest } from '../types/patching'
import type { AttributionRun, PairSpec } from '../types/attribution'
import type { DirectionsRun, LayersRun, PatchRun, TextSpec } from '../types/diff'
import type { GeometryRun } from '../types/geometry'
import type { ParsedProbeDataset, ProbeRunResult, ReadSpan, TrainProbesRequest } from '../types/probes'
import type { Stored, StoredRun } from '../types/runs'

/** The app pages whose runs are stored */
export type RunPage = 'generate' | 'probes' | 'geometry' | 'attribution' | 'diff' | 'circuits' | 'sae'

/** Each page's path, and the address parameter its runs open by (`run`, unless it says otherwise) */
export const RUN_PAGES: Record<RunPage, { path: string; label: string; param?: string }> = {
  generate: { path: '/generate', label: 'Generate', param: 'id' },
  probes: { path: '/probes', label: 'Probe Lab' },
  geometry: { path: '/geometry', label: 'Geometry Lab' },
  attribution: { path: '/attribution', label: 'Attribution' },
  diff: { path: '/diff', label: 'Model Diff' },
  circuits: { path: '/circuits', label: 'Circuit Tracing' },
  sae: { path: '/sae', label: 'SAE Analysis' },
}

/** Where a run opens: its page with `?run=` (a generation: `?id=`), or null for a kind no page opens yet. */
export function runPath(run: Pick<StoredRun, 'id' | 'page'>): string | null {
  const page = run.page && run.page in RUN_PAGES ? RUN_PAGES[run.page as RunPage] : null
  return page ? `${page.path}?${page.param ?? 'run'}=${encodeURIComponent(run.id)}` : null
}

/**
 * The ID a run on screen has in the account: its run_id, unless its response said it wasn't
 * kept. (A run read back from the account has no `stored`: it is its own proof.)
 */
export function storedId(run: { run_id?: string | null; stored?: Stored | null } | null | undefined): string | null {
  if (!run?.run_id) return null
  return run.stored && !run.stored.kept ? null : run.run_id
}

/** A run on screen for a page's address: its ID in the account, or why it has none. */
export function shownRun(run: { run_id?: string | null; stored?: Stored | null } | null | undefined): ShownRun | null {
  if (!run) return null
  return { key: run, id: storedId(run), notKept: run.stored && !run.stored.kept ? run.stored.reason : null }
}

/** The run a page shows: `key` changes with every new result, `id` is its ID in the account (null when it wasn't kept, with why) */
export interface ShownRun {
  key: unknown
  id: string | null
  notKept?: 'error' | 'too_large' | 'parent' | null
}

// Results don't change once kept, so the last few read are held for the session: going back to
// a page reads its run's row again (which may have been renamed, saved or expired), not its parts.
// A run opens with its follow-ups, so a few trees' worth.
const HELD = 12
const held = new Map<string, { inputs: unknown; result: unknown }>()

/** A run from the account: its info as it is now, its request with uploaded inputs put back, and its result. */
export async function readRun(id: string): Promise<ReadRun> {
  const { parts, inputs, ...run } = await runsClient.get(id)
  let body = held.get(id)
  if (!body) {
    const read: Record<string, unknown> = {}
    // A capture is read piece by piece by its own page: nothing of it is fetched here (a text-only generation is one document)
    const whole = run.kind !== 'generation' || run.view === 'text'
    for (const part of whole ? parts : []) if (isJsonPart(part)) read[part.name] = await runsClient.part(id, part)
    const resolve = (value: unknown): unknown => {
      if (Array.isArray(value)) return value.map(resolve)
      if (value && typeof value === 'object') {
        const entries = Object.entries(value as Record<string, unknown>)
        if (entries.length === 1 && entries[0][0] === '$blob') return read[`in-${String(entries[0][1])}`] ?? value
        return Object.fromEntries(entries.map(([key, v]) => [key, resolve(v)]))
      }
      return value
    }
    body = { inputs: resolve(inputs), result: read.result ?? null }
    held.set(id, body)
    while (held.size > HELD) held.delete(held.keys().next().value as string)
  }
  return { run, ...body }
}

/** A run that was deleted is no longer held. */
export function forgetRun(id: string): void {
  held.delete(id)
}

/** A run with the follow-ups that open with it: the newest of each kind, and the one that was asked for by its own ID. */
export interface ReadTree {
  root: ReadRun
  followUps: ReadRun[]
  /** The follow-up the address named, whose view the page shows */
  focus: ReadRun | null
}

/**
 * A run by its ID, with what opens with it. A follow-up's ID gives the run it follows, with that
 * follow-up in its view; a run's own ID gives it with the newest follow-up of each kind. A
 * follow-up whose run can't be read any more opens on its own.
 */
export async function readTree(id: string): Promise<ReadTree> {
  const read = await readRun(id)
  let root = read
  let focus: ReadRun | null = null
  if (read.run.parent) {
    try {
      root = await readRun(read.run.parent)
      focus = read
    } catch {
      return { root: read, followUps: [], focus: null }
    }
  }
  // Newest first: the first of each kind is the one its view shows
  const picked = new Map<string, string>()
  for (const child of root.run.follow_ups ?? []) if (!picked.has(child.kind)) picked.set(child.kind, child.id)
  if (focus) picked.set(focus.run.kind, focus.run.id)
  const followUps = await Promise.all([...picked.values()].map((child) => (child === focus?.run.id ? focus : readRun(child).catch(() => null))))
  return { root, followUps: followUps.filter((child): child is ReadRun => child !== null), focus }
}

/**
 * What a page gives to have its runs opened: for each kind (and a model diff's views) the
 * loader that shows a result with its settings, as if the page's own button had run it.
 */
export interface RunLoaders {
  /**
   * A follow-up (a steer of a sweep, a verify of an attribution sweep, an intervention on a
   * graph) put back in its view, with its settings. `focus`: it was opened by its own ID, so
   * the page shows its view; otherwise it comes back with the run it follows, in the background.
   * `root`: the run it follows, when it is opened with it. False: it can't be shown here (its
   * view needs the run it followed, which is gone).
   */
  followUp?: (read: ReadRun, focus: boolean, root: ReadRun | null) => boolean | void
  /** A continuation: its prompts, patches and both texts */
  continuation?: (result: PatchingResult, request: RunPatchingRequest) => void
  /** A circuit graph, with the request its job was made by (the target as it was asked for) */
  circuit?: (graph: CircuitGraph, request: Record<string, unknown>) => void
  /** An SAE analysis, with the request it was made by */
  saeAnalyze?: (result: SAEAnalyzeResponse, request: Record<string, unknown>) => void
  /** A comparison of two SAEs' features, or of their layers (no page gives one yet) */
  saeCompareFeatures?: (result: unknown, request: Record<string, unknown>) => void
  saeCompareLayers?: (result: unknown, request: Record<string, unknown>) => void
  /** A text-only generation: its prompt, text and settings */
  generationText?: (id: string, doc: StoredText) => void
  sweep?: (
    run: ProbeRunResult,
    request: { testFraction: number; readSpan: ReadSpan | null; upload: ParsedProbeDataset | null; ood: ParsedProbeDataset | null; useBuiltinOod: boolean | null },
  ) => void
  geometry?: (run: GeometryRun) => void
  attribution?: (run: AttributionRun, pairs: PairSpec) => void
  diffLayers?: (run: LayersRun, texts?: TextSpec) => void
  diffDirections?: (run: DirectionsRun, texts?: TextSpec) => void
  diffPatch?: (run: PatchRun) => void
  /** A stored generation is opened by its ID: the Generate page reads it itself */
  generation?: (id: string) => void
}

/** A text-only generation as it is stored */
export interface StoredText {
  text: string
  prompt: string
  model: string | null
  prompt_tokens: number
  generated_tokens: number
  total_tokens: number
  finish_reason: string | null
  max_tokens?: number | null
  temperature?: number | null
  top_k?: number | null
  top_p?: number | null
  stop_at_eos?: boolean | null
  probe_id?: number | null
  /** A monitoring probe's score of each position (null where it read none) */
  probe?: { layer: number | null; prompt_tokens: number | null; tokens: (string | null)[]; scores: (number | null)[] } | null
}

const record = (value: unknown): Record<string, unknown> => (value && typeof value === 'object' ? (value as Record<string, unknown>) : {})

/** A follow-up goes to the page's own loader for follow-ups, which knows its views. */
const followUp = (read: ReadRun, loaders: RunLoaders, focus: boolean, root: ReadRun | null): boolean => {
  if (!loaders.followUp) return false
  return loaders.followUp(read, focus, root) !== false
}

/** A stored result with the ID it is kept under (a result written before its ID was minted has none inside). */
function result<T>(read: ReadRun): T {
  return { ...(decodeTensorData(read.result) as object), run_id: read.run.id } as T
}

/**
 * One opener per kind the store holds for a page: it decodes the stored result as the page's
 * client decodes the route's response, and hands it to the page's loader. False: the page has
 * no loader for it.
 */
export const OPENERS: Record<string, (read: ReadRun, loaders: RunLoaders, focus: boolean, root: ReadRun | null) => boolean> = {
  sweep: (read, loaders) => {
    if (!loaders.sweep) return false
    const request = record(read.inputs) as Partial<TrainProbesRequest>
    const dataset = request.dataset ?? {}
    const run = result<ProbeRunResult>(read)
    const names = dataset.label_names ?? run.dataset.label_names
    const upload: ParsedProbeDataset | null = Array.isArray(dataset.rows)
      ? { filename: dataset.name || run.dataset.name || 'Your rows', rows: dataset.rows, label_names: names, warnings: [] }
      : null
    const ood: ParsedProbeDataset | null = Array.isArray(dataset.ood_rows)
      ? { filename: dataset.ood_name || 'Out-of-distribution rows', rows: dataset.ood_rows, label_names: names, warnings: [] }
      : null
    loaders.sweep(run, {
      testFraction: request.test_fraction ?? 0.2,
      readSpan: request.read_span ?? null,
      upload,
      ood,
      useBuiltinOod: dataset.use_builtin_ood ?? null,
    })
    return true
  },
  geometry: (read, loaders) => {
    if (!loaders.geometry) return false
    loaders.geometry(result<GeometryRun>(read))
    return true
  },
  attribution: (read, loaders) => {
    if (!loaders.attribution) return false
    const pairs = (record(read.inputs).pairs ?? {}) as PairSpec
    loaders.attribution(decodeAttributionRun({ ...(read.result as object), run_id: read.run.id }), pairs)
    return true
  },
  diff: (read, loaders) => {
    const texts = record(read.inputs).texts as TextSpec | undefined
    if (read.run.view === 'layers' && loaders.diffLayers) {
      loaders.diffLayers(decodeLayersRun({ ...(read.result as object), run_id: read.run.id }), texts)
      return true
    }
    if (read.run.view === 'directions' && loaders.diffDirections) {
      loaders.diffDirections(result<DirectionsRun>(read), texts)
      return true
    }
    if (read.run.view === 'patch' && loaders.diffPatch) {
      loaders.diffPatch(result<PatchRun>(read))
      return true
    }
    return false
  },
  generation: (read, loaders) => {
    if (read.run.view === 'text') {
      if (!loaders.generationText) return false
      loaders.generationText(read.run.id, read.result as StoredText)
      return true
    }
    if (!loaders.generation) return false
    loaders.generation(read.run.id)
    return true
  },
  probe_score: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  probe_steer: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  probe_ablate: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  probe_sae: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  probe_generalize: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  geometry_steer: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  geometry_sae: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  attribution_verify: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  attribution_ablate: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  circuit_intervene: (read, loaders, focus, root) => followUp(read, loaders, focus, root),
  continuation: (read, loaders) => {
    if (!loaders.continuation) return false
    loaders.continuation(result<PatchingResult>(read), record(read.inputs) as unknown as RunPatchingRequest)
    return true
  },
  circuit: (read, loaders) => {
    if (!loaders.circuit) return false
    // The worker's graph as it was written: its job's ID is the run's
    loaders.circuit({ ...(read.result as CircuitGraph), job_id: read.run.id }, record(read.inputs))
    return true
  },
  sae_analyze: (read, loaders) => {
    if (!loaders.saeAnalyze) return false
    loaders.saeAnalyze({ ...(read.result as SAEAnalyzeResponse), run_id: read.run.id }, record(read.inputs))
    return true
  },
  sae_compare: (read, loaders) => {
    // A comparison is kept, listed and downloaded; its dashboard has no loader for one yet
    const loader = read.run.view === 'layers' ? loaders.saeCompareLayers : read.run.view === 'features' ? loaders.saeCompareFeatures : undefined
    if (!loader) return false
    loader(read.result, record(read.inputs))
    return true
  },
}

/**
 * Put a run that was read on its page. False: no opener for its kind here. `focus`: a follow-up
 * opened by its own ID (its view is shown).
 */
export function openRun(read: ReadRun, loaders: RunLoaders, focus = true, root: ReadRun | null = null): boolean {
  return OPENERS[read.run.kind]?.(read, loaders, focus, root) ?? false
}

/** A stored follow-up's result as its route returned it, with the ID it is kept under. */
export function followUpResult<T>(read: ReadRun): T {
  return { ...(read.result as object), run_id: read.run.id } as T
}

/** A stored run's request, as an object. */
export function requestOf(read: ReadRun): Record<string, unknown> {
  return record(read.inputs)
}

/** Whether a kind of run opens on its page (a comparison of SAEs is only listed and downloaded). */
export function opensOnPage(run: Pick<StoredRun, 'kind'>): boolean {
  return run.kind !== 'sae_compare'
}

// How lists print a run

const DAY_MS = 86_400_000

/** The backend's timestamps are UTC, with or without a zone */
export function runDate(iso: string): Date {
  return new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`)
}

/** Bytes in decimal units, as the storage limit counts them */
export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`
  if (bytes < 1_000_000) return `${(bytes / 1000).toFixed(bytes < 10_000 ? 1 : 0)} KB`
  if (bytes < 1_000_000_000) return `${(bytes / 1_000_000).toFixed(bytes < 10_000_000 ? 1 : 0)} MB`
  return `${(bytes / 1_000_000_000).toFixed(bytes < 10_000_000_000 ? 2 : 1)} GB`
}

/** What a list prints under a run's name: its view when its kind has several, what it found, and the day it was made */
export function runLine(run: Pick<StoredRun, 'view' | 'summary' | 'created_at'>): string {
  const view = run.view ? run.view[0].toUpperCase() + run.view.slice(1) : null
  return [view, run.summary?.line, runDay(runDate(run.created_at))].filter(Boolean).join(' · ')
}

export function runDay(at: Date): string {
  const sameYear = at.getFullYear() === new Date().getFullYear()
  return at.toLocaleDateString('en-US', { month: 'short', day: 'numeric', ...(sameYear ? {} : { year: 'numeric' }) })
}

/** "Expires in 12 days", "Expires today", for a record "Expired 12 Nov", and nothing for a saved run */
export function runExpiry(run: Pick<StoredRun, 'expires_at' | 'status'>): string | null {
  if (!run.expires_at) return null
  const at = runDate(run.expires_at)
  if (Number.isNaN(at.getTime())) return null
  if (run.status !== 'stored') return `Expired ${runDay(at)}`
  // To the nearest day: a run made a minute ago expires in 30 days, not 29
  const days = Math.round((at.getTime() - Date.now()) / DAY_MS)
  if (days < 1) return 'Expires today'
  return `Expires in ${days} day${days === 1 ? '' : 's'}`
}

/** A run whole, as a JSON file */
export async function downloadRun(run: Pick<StoredRun, 'id' | 'title' | 'kind'>): Promise<void> {
  const data = await runsClient.download(run.id)
  const name = run.title.replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 60)
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `${name || run.kind}-${run.id}.json`
  document.body.appendChild(link)
  link.click()
  link.remove()
  // The download has started by the next tick; the URL can go
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
