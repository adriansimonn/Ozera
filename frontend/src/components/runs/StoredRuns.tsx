/**
 * The Settings page's Storage tab: every run kept in the account, by page, newest or largest
 * first, a page at a time, each with Download and Delete. Expired runs stay listed as records.
 */

import { useEffect, useState } from 'react'
import { AlertCircle } from 'lucide-react'
import { runsClient } from '../../api/client'
import { useRuns } from '../../hooks/useRuns'
import type { RunSort, StoredRun } from '../../types/runs'
import { EmptyState } from '../common/EmptyState'
import { Spinner } from '../common/Spinner'

// The pages whose runs are stored, by the names the nav uses
const PAGES: { value: string | null; label: string }[] = [
  { value: null, label: 'All' },
  { value: 'probes', label: 'Probe Lab' },
  { value: 'geometry', label: 'Geometry Lab' },
  { value: 'attribution', label: 'Attribution' },
  { value: 'diff', label: 'Model Diff' },
]

const SORTS: { value: RunSort; label: string }[] = [
  { value: 'newest', label: 'Newest' },
  { value: 'largest', label: 'Largest' },
]

const DAY_MS = 86_400_000

/** Bytes in decimal units, as the storage limit counts them */
export function formatBytes(bytes: number): string {
  if (bytes < 1000) return `${bytes} B`
  if (bytes < 1_000_000) return `${(bytes / 1000).toFixed(bytes < 10_000 ? 1 : 0)} KB`
  if (bytes < 1_000_000_000) return `${(bytes / 1_000_000).toFixed(bytes < 10_000_000 ? 1 : 0)} MB`
  return `${(bytes / 1_000_000_000).toFixed(2)} GB`
}

function day(at: Date): string {
  const sameYear = at.getFullYear() === new Date().getFullYear()
  return at.toLocaleDateString('en-US', { month: 'short', day: 'numeric', ...(sameYear ? {} : { year: 'numeric' }) })
}

/** "Expires in 12 days", "Expires today", or for a record "Expired 12 Nov" */
function expiry(run: StoredRun): string | null {
  if (!run.expires_at) return null
  const at = new Date(run.expires_at)
  if (Number.isNaN(at.getTime())) return null
  if (run.status !== 'stored') return `Expired ${day(at)}`
  // To the nearest day: a run made a minute ago expires in 30 days, not 29
  const days = Math.round((at.getTime() - Date.now()) / DAY_MS)
  if (days < 1) return 'Expires today'
  return `Expires in ${days} day${days === 1 ? '' : 's'}`
}

function fileName(run: StoredRun): string {
  const name = run.title.replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '').slice(0, 60)
  return `${name || run.kind}-${run.id}.json`
}

function save(name: string, data: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.appendChild(link)
  link.click()
  link.remove()
  // The download has started by the next tick; the URL can go
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function StoredRuns() {
  const [page, setPage] = useState<string | null>(null)
  const [sort, setSort] = useState<RunSort>('newest')
  const { runs, total, usage, loaded, loading, error, hasMore, loadMore, reload, remove } = useRuns(page, sort)
  // The run being downloaded or deleted, the one whose Delete waits for a second click, and what went wrong with one
  const [busy, setBusy] = useState<{ id: string; action: 'download' | 'delete' } | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)
  const [failed, setFailed] = useState<{ id: string; message: string } | null>(null)

  // A Delete that isn't confirmed goes back to Delete
  useEffect(() => {
    if (!confirming) return
    const timer = setTimeout(() => setConfirming(null), 4000)
    return () => clearTimeout(timer)
  }, [confirming])

  const act = async (run: StoredRun, action: 'download' | 'delete') => {
    setBusy({ id: run.id, action })
    setFailed(null)
    setConfirming(null)
    try {
      if (action === 'download') save(fileName(run), await runsClient.download(run.id))
      else await remove(run)
    } catch (err) {
      setFailed({ id: run.id, message: err instanceof Error ? err.message : 'Something went wrong' })
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="sr">
      <div className="sr-bar">
        <div className="oz-chips" role="radiogroup" aria-label="Runs shown">
          {PAGES.map((p) => (
            <button key={p.label} type="button" role="radio" aria-checked={page === p.value} className="oz-chip" onClick={() => setPage(p.value)}>
              {p.label}
            </button>
          ))}
        </div>
        <div className="oz-chips" role="radiogroup" aria-label="Order">
          {SORTS.map((s) => (
            <button key={s.value} type="button" role="radio" aria-checked={sort === s.value} className="oz-chip" onClick={() => setSort(s.value)}>
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {usage && (
        <div className="sr-totals">
          <span>
            <strong>{usage.runs.toLocaleString()}</strong> run{usage.runs === 1 ? '' : 's'} kept
          </span>
          <span>
            <strong>{formatBytes(usage.bytes)}</strong>
          </span>
          <span>Kept 30 days</span>
        </div>
      )}

      {error && (
        <div className="oz-note oz-note--error sr-error" role="alert">
          <AlertCircle />
          <span>{error}</span>
          <button type="button" className="oz-link" onClick={reload}>
            Try again
          </button>
        </div>
      )}

      {!loaded && loading && (
        <div className="sr-loading">
          <Spinner large label="Loading runs" />
        </div>
      )}

      {loaded && runs.length === 0 && loading !== 'first' && !error && <EmptyState glyph="ledger">No runs stored yet.</EmptyState>}

      {runs.length > 0 && (
        <ol className={`sr-list${loading === 'first' ? ' is-stale' : ''}`} aria-busy={loading === 'first'}>
          {runs.map((run) => {
            const stored = run.status === 'stored'
            const working = busy?.id === run.id ? busy.action : null
            return (
              <li key={run.id} className={`sr-row${stored ? '' : ' sr-row--gone'}`}>
                <div className="sr-main">
                  <span className="sr-title">{run.title}</span>
                  <span className="sr-meta">
                    {[run.label, run.summary.line, day(new Date(run.created_at))].filter(Boolean).join(' · ')}
                  </span>
                  {failed?.id === run.id && (
                    <span className="sr-failed" role="alert">
                      {failed.message}
                    </span>
                  )}
                </div>
                <div className="sr-side">
                  <span className="sr-size">{stored ? formatBytes(run.bytes) : '–'}</span>
                  <span className="sr-expiry">{expiry(run)}</span>
                </div>
                <div className="sr-actions">
                  {stored && (
                    <button type="button" className="oz-link" disabled={busy !== null} onClick={() => act(run, 'download')}>
                      {working === 'download' ? 'Downloading' : 'Download'}
                    </button>
                  )}
                  {confirming === run.id ? (
                    <button type="button" className="oz-link sr-danger" disabled={busy !== null} onClick={() => act(run, 'delete')}>
                      Delete for good
                    </button>
                  ) : (
                    <button type="button" className="oz-link" disabled={busy !== null} onClick={() => setConfirming(run.id)}>
                      {working === 'delete' ? 'Deleting' : 'Delete'}
                    </button>
                  )}
                </div>
              </li>
            )
          })}
        </ol>
      )}

      {runs.length > 0 && (
        <div className="sr-foot">
          <span className="oz-hint oz-num">
            {hasMore ? `${runs.length.toLocaleString()} of ${total.toLocaleString()}` : `${total.toLocaleString()} run${total === 1 ? '' : 's'}`}
          </span>
          {hasMore && (
            <button type="button" className="oz-btn oz-btn--ghost oz-btn--small" onClick={loadMore} disabled={loading !== null}>
              {loading === 'more' && <Spinner />}
              Show more
            </button>
          )}
        </div>
      )}

      <style>{`
        .sr .sr-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 0.75rem 1.5rem;
          padding: 1.5rem 0;
          border-bottom: 1px solid var(--oz-rule);
        }
        .sr .sr-totals {
          display: flex;
          flex-wrap: wrap;
          gap: 0.4rem 1.5rem;
          padding: 1.25rem 0;
          border-bottom: 1px solid var(--oz-rule);
          color: var(--oz-fg-dim);
          font-size: 0.875rem;
          font-variant-numeric: tabular-nums;
        }
        .sr .sr-totals strong {
          margin-right: 0.3rem;
          color: var(--oz-fg);
          font-size: 1.0625rem;
          font-weight: 500;
          letter-spacing: -0.02em;
        }
        .sr .sr-error {
          align-items: center;
          margin-top: 1.25rem;
        }
        .sr .sr-error svg {
          margin-top: 0;
        }
        .sr .sr-loading {
          display: flex;
          justify-content: center;
          padding: 3.5rem 0;
          color: var(--oz-fg-dim);
        }
        .sr .sr-list {
          margin: 0;
          padding: 0;
          list-style: none;
          transition: opacity 0.2s ease;
        }
        .sr .sr-list.is-stale {
          opacity: 0.45;
        }
        .sr .sr-row {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto auto;
          align-items: baseline;
          gap: 0.5rem 2rem;
          padding: 1rem 0;
          border-bottom: 1px solid var(--oz-rule);
        }
        .sr .sr-main {
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          min-width: 0;
        }
        .sr .sr-title {
          font-size: 0.9375rem;
          line-height: 1.4;
          overflow-wrap: anywhere;
        }
        .sr .sr-row--gone .sr-title {
          color: var(--oz-fg-dim);
        }
        .sr .sr-meta,
        .sr .sr-expiry {
          color: var(--oz-fg-dim);
          font-size: 0.85rem;
          font-variant-numeric: tabular-nums;
        }
        .sr .sr-failed {
          color: var(--oz-danger);
          font-size: 0.85rem;
        }
        .sr .sr-side {
          display: flex;
          flex-direction: column;
          align-items: flex-end;
          gap: 0.2rem;
          white-space: nowrap;
        }
        .sr .sr-size {
          font-size: 0.9375rem;
          font-weight: 500;
          font-variant-numeric: tabular-nums;
        }
        .sr .sr-actions {
          display: flex;
          justify-content: flex-end;
          gap: 1.25rem;
          min-width: 12.5rem;
          font-size: 0.85rem;
          white-space: nowrap;
        }
        /* Over the link's own hover colour: the pointer is on it when it appears */
        .sr .oz-link.sr-danger,
        .sr .oz-link.sr-danger:hover:not(:disabled) {
          border-color: var(--oz-danger);
          color: var(--oz-danger);
        }
        .sr .sr-foot {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 1rem;
          padding: 1.25rem 0;
        }
        @media (max-width: 800px) {
          .sr .sr-row { grid-template-columns: minmax(0, 1fr) auto; }
          .sr .sr-actions { grid-column: 1 / -1; justify-content: flex-start; min-width: 0; }
        }
      `}</style>
    </div>
  )
}

export default StoredRuns
