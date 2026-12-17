/**
 * The user's stored runs, a page at a time: every app page's, or one's; newest or largest first.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { runsClient } from '../api/client'
import { useAuthStore } from '../stores/authStore'
import type { RunListResponse, RunSort, StoredRun } from '../types/runs'

const RUNS_PAGE = 50

/**
 * Loads the first page when the filter or the order changes; `loadMore` appends the next;
 * `remove` deletes a run and takes it off the list.
 */
export function useRuns(page: string | null, sort: RunSort) {
  // `next` is where the next page starts (rows deleted meanwhile shift the list up, so it follows the rows shown)
  const [data, setData] = useState<(RunListResponse & { next: number }) | null>(null)
  const [loading, setLoading] = useState<'first' | 'more' | null>(null)
  const [error, setError] = useState<string | null>(null)
  const { isAuthenticated } = useAuthStore()
  // Only the latest request's answer is shown (the filter can change while a page loads)
  const latest = useRef(0)

  const load = useCallback(
    async (offset: number) => {
      const request = ++latest.current
      setLoading(offset === 0 ? 'first' : 'more')
      setError(null)
      try {
        const response = await runsClient.list({ page: page ?? undefined, sort, limit: RUNS_PAGE, offset })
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
    [page, sort],
  )

  useEffect(() => {
    if (isAuthenticated) load(0)
  }, [isAuthenticated, load])

  const remove = useCallback(async (run: StoredRun) => {
    await runsClient.delete(run.id)
    setData((prev) => {
      if (!prev || !prev.runs.some((r) => r.id === run.id)) return prev
      const stored = run.status === 'stored'
      return {
        ...prev,
        runs: prev.runs.filter((r) => r.id !== run.id),
        total: Math.max(0, prev.total - 1),
        next: Math.max(0, prev.next - 1),
        usage: stored ? { ...prev.usage, runs: Math.max(0, prev.usage.runs - 1), bytes: Math.max(0, prev.usage.bytes - run.bytes) } : prev.usage,
      }
    })
  }, [])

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
  }
}
