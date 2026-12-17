/**
 * A page's stored run and its address, kept the same in both directions. `?run=<id>` opens that
 * run on the page (read from the account: no GPU, no charge) through the page's loaders; a run
 * the page makes puts its ID in the address, so a reload, a link and the Back button all show
 * it. Coming back to the page in the same session reopens the run that was open (runsStore).
 *
 * An ID that can't be opened (expired, deleted, someone else's) is reported as `gone`, which the
 * page shows as RunGone in place of its results.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import type { ApiError } from '../api/client'
import { forgetRun, openRun, readRun, runPath, type RunLoaders, type RunPage } from '../lib/runs'
import { useAuthStore } from '../stores/authStore'
import { useRunsStore } from '../stores/runsStore'
import type { RunGoneInfo, StoredRun } from '../types/runs'

/** The run a page shows: `key` changes with every new result, `id` is its ID in the account (null when it wasn't kept) */
export interface ShownRun {
  key: unknown
  id: string | null
}

export function useRunParam(page: RunPage, shown: ShownRun | null, loaders: RunLoaders) {
  const [params, setParams] = useSearchParams()
  const navigate = useNavigate()
  const urlId = params.get('run')
  const { isAuthenticated, initialized } = useAuthStore()
  // The stored run on screen, and the latest read (only its answer is used)
  const applied = useRef<string | null>(null)
  const request = useRef(0)
  const latest = useRef(loaders)
  latest.current = loaders
  const [opening, setOpening] = useState(false)
  const [gone, setGone] = useState<RunGoneInfo | null>(null)
  const [retry, setRetry] = useState(0)

  const setRunParam = useCallback(
    (id: string | null, replace = true) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          if (id) next.set('run', id)
          else next.delete('run')
          return next
        },
        { replace },
      )
    },
    [setParams],
  )

  // Back on the page in the same session: the run that was open
  useEffect(() => {
    const last = useRunsStore.getState().open[page]
    if (!urlId && last) setRunParam(last)
    // Once, when the page mounts
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // The page showed a result of its own (its button's, or the assistant's): the address follows
  const shownKey = shown?.key ?? null
  const shownId = shown?.id ?? null
  useEffect(() => {
    // A run opened from the address is already there
    if (shownKey == null || (shownId !== null && shownId === applied.current)) return
    applied.current = shownId
    request.current += 1
    setOpening(false)
    setGone(null)
    const runs = useRunsStore.getState()
    runs.setOpen(page, shownId)
    if (shownId) runs.touch()
    if (urlId !== shownId) setRunParam(shownId)
    // shownKey stands for the result on screen
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownKey])

  // The address names a run that isn't on screen: read it and open it
  useEffect(() => {
    if (!initialized || !isAuthenticated || !urlId || urlId === applied.current) return
    const mine = ++request.current
    setOpening(true)
    setGone(null)
    readRun(urlId)
      .then((read) => {
        if (mine !== request.current) return
        if (read.run.page !== page) {
          // Another page's run: it opens there
          const path = runPath(read.run)
          if (path) navigate(path, { replace: true })
          else setGone({ id: urlId, code: 'missing', message: 'This run can’t be opened here', run: null })
          return
        }
        // Before the loaders run: the result they show is this run, not a new one
        applied.current = urlId
        if (!openRun(read, latest.current)) {
          applied.current = null
          setGone({ id: urlId, code: 'missing', message: 'This run can’t be opened here', run: null })
          return
        }
        useRunsStore.getState().setOpen(page, urlId)
      })
      .catch((err: ApiError) => {
        if (mine !== request.current) return
        const code = err.code === 'expired' || err.code === 'lost' ? err.code : err.status === 404 ? 'missing' : 'error'
        if (code !== 'error') {
          forgetRun(urlId)
          const runs = useRunsStore.getState()
          if (runs.open[page] === urlId) runs.setOpen(page, null)
        }
        setGone({
          id: urlId,
          code,
          message: code === 'missing' ? 'Run not found' : err.message || 'Couldn’t open the run',
          run: (err.run as StoredRun | undefined) ?? null,
        })
      })
      .finally(() => {
        if (mine === request.current) setOpening(false)
      })
  }, [urlId, isAuthenticated, initialized, page, navigate, retry])

  return {
    /** The stored run on screen (or being opened), by its ID */
    openId: gone ? null : urlId,
    opening,
    gone,
    /** Open a run of this page by its ID */
    open: useCallback((id: string) => setRunParam(id, false), [setRunParam]),
    /** Leave a run that couldn't be opened: back to what the page shows */
    dismiss: useCallback(() => {
      request.current += 1
      setGone(null)
      setOpening(false)
      setRunParam(applied.current)
    }, [setRunParam]),
    /** Read a run that failed to open again */
    retry: useCallback(() => setRetry((n) => n + 1), []),
    /** A run was deleted: if it is the one on screen, the address lets go of it */
    forget: useCallback(
      (id: string) => {
        forgetRun(id)
        const runs = useRunsStore.getState()
        if (runs.open[page] === id) runs.setOpen(page, null)
        if (applied.current === id) applied.current = null
        if (urlId === id) {
          request.current += 1
          setGone(null)
          setOpening(false)
          setRunParam(null)
        }
      },
      [page, urlId, setRunParam],
    ),
  }
}

export type RunParam = ReturnType<typeof useRunParam>
