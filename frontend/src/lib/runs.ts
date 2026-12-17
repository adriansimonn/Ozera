/**
 * Stored runs on the pages: which page a run opens on, how one is read from the account, and for
 * each kind the page loader that puts it back on screen with its inputs in the form (the
 * loaders the assistant's bridge already uses for a run it made).
 *
 * A run is opened by its address, `?run=<id>` on its page (hooks/useRunParam.ts). Reading one
 * starts no GPU and charges nothing.
 */

import { decodeAttributionRun, decodeLayersRun, decodeTensorData, isJsonPart, runsClient, type ReadRun } from '../api/client'
import type { AttributionRun, PairSpec } from '../types/attribution'
import type { DirectionsRun, LayersRun, PatchRun, TextSpec } from '../types/diff'
import type { GeometryRun } from '../types/geometry'
import type { ParsedProbeDataset, ProbeRunResult, ReadSpan, TrainProbesRequest } from '../types/probes'
import type { Stored, StoredRun } from '../types/runs'

/** The app pages whose runs are stored */
export type RunPage = 'generate' | 'probes' | 'geometry' | 'attribution' | 'diff'

/** Each page's path, and the address parameter its runs open by (`run`, unless it says otherwise) */
export const RUN_PAGES: Record<RunPage, { path: string; label: string; param?: string }> = {
  generate: { path: '/generate', label: 'Generate', param: 'id' },
  probes: { path: '/probes', label: 'Probe Lab' },
  geometry: { path: '/geometry', label: 'Geometry Lab' },
  attribution: { path: '/attribution', label: 'Attribution' },
  diff: { path: '/diff', label: 'Model Diff' },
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
  notKept?: 'error' | 'too_large' | null
}

// Results don't change once kept, so the last few read are held for the session: going back to
// a page reads its run's row again (which may have been renamed, saved or expired), not its parts
const HELD = 4
const held = new Map<string, { inputs: unknown; result: unknown }>()

/** A run from the account: its info as it is now, its request with uploaded inputs put back, and its result. */
export async function readRun(id: string): Promise<ReadRun> {
  const { parts, inputs, ...run } = await runsClient.get(id)
  let body = held.get(id)
  if (!body) {
    const read: Record<string, unknown> = {}
    // A generation is read piece by piece by its own page: nothing of it is fetched here
    for (const part of run.kind === 'generation' ? [] : parts) if (isJsonPart(part)) read[part.name] = await runsClient.part(id, part)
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

/**
 * What a page gives to have its runs opened: for each kind (and a model diff's views) the
 * loader that shows a result with its settings, as if the page's own button had run it.
 */
export interface RunLoaders {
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

const record = (value: unknown): Record<string, unknown> => (value && typeof value === 'object' ? (value as Record<string, unknown>) : {})

/** A stored result with the ID it is kept under (a result written before its ID was minted has none inside). */
function result<T>(read: ReadRun): T {
  return { ...(decodeTensorData(read.result) as object), run_id: read.run.id } as T
}

/**
 * One opener per kind the store holds for a page: it decodes the stored result as the page's
 * client decodes the route's response, and hands it to the page's loader. False: the page has
 * no loader for it.
 */
export const OPENERS: Record<string, (read: ReadRun, loaders: RunLoaders) => boolean> = {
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
    if (!loaders.generation) return false
    loaders.generation(read.run.id)
    return true
  },
}

/** Put a run that was read on its page. False: no opener for its kind here. */
export function openRun(read: ReadRun, loaders: RunLoaders): boolean {
  return OPENERS[read.run.kind]?.(read, loaders) ?? false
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
