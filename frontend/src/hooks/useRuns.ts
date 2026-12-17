/**
 * The user's stored runs, a page at a time: every app page's or one's, all or only the saved,
 * newest or largest first. A list reloads when the account's runs change elsewhere (a page made
 * one, another list saved or deleted one).
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { runsClient } from '../api/client'
import { forgetRun } from '../lib/runs'
import { useAuthStore } from '../stores/authStore'
import { useRunsStore } from '../stores/runsStore'
import type { RunListResponse, RunSort, StoredRun } from '../types/runs'

const RUNS_PAGE = 50

export interface RunsFilter {
  /** One app page's runs (all pages' when null) */
  page: string | null
  sort?: RunSort
  /** Only saved runs (true), only unsaved ones (false), or both */
  saved?: boolean | null
  /** Runs loaded at a time */
  size?: number
}

/**
 * Loads the first page when the filter or the order changes; `loadMore` appends the next;
 * `remove` deletes a run and takes it off the list; `save` and `rename` change one in place.
 */
export function useRuns({ page, sort = 'newest', saved = null, size = RUNS_PAGE }: RunsFilter) {
  // `next` is where the next page starts (rows deleted meanwhile shift the list up, so it follows the rows shown)
  const [data, setData] = useState<(RunListResponse & { next: number }) | null>(null)
  const [loading, setLoading] = useState<'first' | 'more' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const { isAuthenticated } = useAuthStore()
  const changed = useRunsStore((s) => s.changed)
  // Only the latest request's answer is shown (the filter can change while a page loads)
  const latest = useRef(0)
  // The counter as this list last saw it: a change the list made itself needs no reload
  const own = useRef(useRunsStore.getState().changed)
  const shown = useRef(0)

  const load = useCallback(
    async (offset: number, count: number = size) => {
      const request = ++latest.current
      setLoading(offset === 0 ? 'first' : 'more')
      setError(null)
      try {
        const response = await runsClient.list({ page: page ?? undefined, saved: saved ?? undefined, sort, limit: count, offset })
        if (request !== latest.current) return
        const next = offset + response.runs.length
        setData((prev) => {
          if (offset === 0 || !prev) return { ...response, next }
          const seen = new Set(prev.runs.map((r) => r.id))
          return { ...response, next, runs: [...prev.runs, ...response.runs.filter((r) => !seen.has(r.id))] }
        })
      } catch (err) {
        if (request !== latest.current) return
        if (offset === 0) setData(null)
        setError(err instanceof Error ? err.message : 'Couldn’t load your runs')
      } finally {
        if (request === latest.current) setLoading(null)
      }
    },
    [page, sort, saved, size],
  )

  useEffect(() => {
    if (isAuthenticated) load(0)
    else setData(null)
  }, [isAuthenticated, load])

  // Runs changed elsewhere: the rows shown, again
  shown.current = data?.runs.length ?? 0
  useEffect(() => {
    if (changed === own.current || !isAuthenticated) return
    own.current = changed
    load(0, Math.min(100, Math.max(size, shown.current)))
    // Only when the counter moves
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [changed])

  /** This list changed the account's runs: the other lists reload, this one already shows it and reads the totals again */
  const touched = () => {
    useRunsStore.getState().touch()
    own.current = useRunsStore.getState().changed
    runsClient
      .usage()
      .then((usage) => setData((prev) => (prev ? { ...prev, usage } : prev)))
      .catch(() => {})
  }

  const replace = (run: StoredRun) =>
    setData((prev) => {
      if (!prev) return prev
      // A run that no longer matches the filter leaves the list
      const gone = saved != null && run.saved !== saved
      const runs = gone ? prev.runs.filter((r) => r.id !== run.id) : prev.runs.map((r) => (r.id === run.id ? { ...r, ...run } : r))
      const left = prev.runs.length - runs.length
      return { ...prev, runs, total: Math.max(0, prev.total - left), next: Math.max(0, prev.next - left) }
    })

  const remove = useCallback(async (run: StoredRun) => {
    await runsClient.delete(run.id)
    forgetRun(run.id)
    setData((prev) => {
      if (!prev || !prev.runs.some((r) => r.id === run.id)) return prev
      return { ...prev, runs: prev.runs.filter((r) => r.id !== run.id), total: Math.max(0, prev.total - 1), next: Math.max(0, prev.next - 1) }
    })
    touched()
  }, [])

  /** Save a run, or stop saving it. Throws with code STORAGE_FULL when it doesn't fit. */
  const save = async (run: StoredRun, on: boolean) => {
    replace(await runsClient.update(run.id, { saved: on }))
    touched()
  }

  const rename = async (run: StoredRun, title: string) => {
    replace(await runsClient.update(run.id, { title }))
    touched()
  }

  return {
    runs: data?.runs ?? [],
    total: data?.total ?? 0,
    usage: data?.usage ?? null,
    loaded: data !== null,
    loading,
    error,
    hasMore: data !== null && data.next < data.total,
    loadMore: () => load(data?.next ?? 0),
    reload: () => load(0),
    remove,
    save,
    rename,
  }
}
