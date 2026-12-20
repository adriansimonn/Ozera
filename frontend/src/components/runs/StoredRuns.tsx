/**
 * The Settings page's Storage tab: what the account stores against its limit (saved runs, saved
 * inputs, chats, saved probes, the custom model, dataset and uploaded SAE), the inputs saved
 * under a name, and every run kept in it, by page, saved or not, newest or largest first, a
 * page at a time. A run opens on its page, and can be saved, downloaded and deleted. Expired
 * runs stay listed as records.
 */

import { useEffect, useState } from 'react'
import { AlertCircle } from 'lucide-react'
import { Link } from 'react-router-dom'
import { errorCode } from '../../api/client'
import { usePurchaseCredits } from '../../contexts/PurchaseCreditsContext'
import { useRuns } from '../../hooks/useRuns'
import { useSavedInputs } from '../../hooks/useSavedInputs'
import { INPUT_LABELS, inputLine } from '../../lib/inputs'
import { RUN_PAGES, downloadRun, formatBytes, runDate, runDay, runExpiry, runPath, type RunPage } from '../../lib/runs'
import type { SavedInput } from '../../types/inputs'
import type { RunSort, RunUsage, StoredRun } from '../../types/runs'
import { EmptyState } from '../common/EmptyState'
import { Spinner } from '../common/Spinner'

// The pages whose runs are stored, by the names the nav uses
const PAGES: { value: string | null; label: string }[] = [
  { value: null, label: 'All' },
  ...(Object.keys(RUN_PAGES) as RunPage[]).map((page) => ({ value: page, label: RUN_PAGES[page].label })),
]

const SORTS: { value: RunSort; label: string }[] = [
  { value: 'newest', label: 'Newest' },
  { value: 'largest', label: 'Largest' },
]

type Action = 'save' | 'unsave' | 'download' | 'delete'

/** Used of the limit, and what it is made of: saved runs, then each thing besides runs with its size and what it counts for. */
function Usage({ usage, onAddCredits }: { usage: RunUsage; onAddCredits: () => void }) {
  const used = usage.used_bytes ?? usage.saved_bytes
  const limit = usage.limit_bytes
  const full = limit > 0 && used >= limit
  const days = usage.recent_days ?? 30
  const lines = usage.lines ?? []
  return (
    <div className="sr-usage">
      <div className="sr-used">
        <span className="sr-used__value">{formatBytes(used)}</span>
        <span className="sr-used__limit">of {formatBytes(limit)}</span>
        {usage.bytes_per_usd != null && <span className="sr-used__rule">{formatBytes(usage.bytes_per_usd)} per $1 of credits bought</span>}
      </div>
      <div className={`sr-bar-track${full ? ' is-full' : ''}`} role="img" aria-label={`${formatBytes(used)} of ${formatBytes(limit)} used`}>
        <span style={{ width: `${limit > 0 ? Math.min(100, (used / limit) * 100) : 0}%` }} />
      </div>
      {full && (
        <div className="oz-note oz-note--error sr-full" role="status">
          <AlertCircle />
          <span>Storage is full. Nothing is deleted; delete something or add credits to save more.</span>
          <button type="button" className="oz-link" onClick={onAddCredits}>
            Add credits
          </button>
        </div>
      )}
      <dl className="sr-lines">
        <div>
          <dt>Saved runs</dt>
          <dd>{usage.saved_runs ? usage.saved_runs.toLocaleString() : ''}</dd>
          <dd>{usage.saved_bytes > 0 ? formatBytes(usage.saved_bytes) : '–'}</dd>
        </div>
        {lines.map((line) => (
          <div key={line.id}>
            <dt>{line.label}</dt>
            <dd>{line.items ? line.items.toLocaleString() : line.items == null && line.bytes > 0 && line.counted_bytes !== line.bytes ? formatBytes(line.bytes) : ''}</dd>
            <dd title={line.items == null && line.counted_bytes !== line.bytes ? 'Counts 12.5 times: it is kept in the database' : undefined}>
              {line.bytes > 0 ? formatBytes(line.counted_bytes) : '–'}
            </dd>
          </div>
        ))}
        <div className="sr-lines__recent">
          <dt>Unsaved runs</dt>
          <dd>Kept {days} days</dd>
          <dd title="Outside the limit">{formatBytes(usage.recent_bytes)}</dd>
        </div>
      </dl>
    </div>
  )
}

/** The inputs saved under a name, each with what it counts for: deleted here to make room (renamed where they are picked). */
function Inputs() {
  const list = useSavedInputs()
  const [confirming, setConfirming] = useState<number | null>(null)
  const [busy, setBusy] = useState<number | null>(null)
  const [failed, setFailed] = useState<{ id: number; message: string } | null>(null)

  // A Delete that isn't confirmed goes back to Delete
  useEffect(() => {
    if (confirming == null) return
    const timer = setTimeout(() => setConfirming(null), 4000)
    return () => clearTimeout(timer)
  }, [confirming])

  if (list.inputs.length === 0) return null

  const remove = async (input: SavedInput) => {
    setBusy(input.id)
    setFailed(null)
    setConfirming(null)
    try {
      await list.remove(input)
    } catch (err) {
      setFailed({ id: input.id, message: err instanceof Error ? err.message : 'Something went wrong' })
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="sr-inputs">
      <div className="oz-label">Saved inputs</div>
      <ol className="sr-list">
        {list.inputs.map((input) => (
          <li key={input.id} className="sr-row">
            <div className="sr-main">
              <span className="sr-title">{input.name}</span>
              <span className="sr-meta">{[INPUT_LABELS[input.kind], inputLine(input), input.created_at ? runDay(runDate(input.created_at)) : null].filter(Boolean).join(' · ')}</span>
              {failed?.id === input.id && (
                <span className="sr-failed" role="alert">
                  {failed.message}
                </span>
              )}
            </div>
            <div className="sr-side">
              <span className="sr-size">{formatBytes(input.counted_bytes)}</span>
            </div>
            <div className="sr-actions sr-actions--one">
              {confirming === input.id ? (
                <button type="button" className="oz-link sr-danger" disabled={busy !== null} onClick={() => remove(input)}>
                  Delete for good
                </button>
              ) : (
                <button type="button" className="oz-link" disabled={busy !== null} onClick={() => setConfirming(input.id)} title="Runs that used it keep their copy">
                  {busy === input.id ? 'Deleting' : 'Delete'}
                </button>
              )}
            </div>
          </li>
        ))}
      </ol>
    </div>
  )
}

export function StoredRuns() {
  const [page, setPage] = useState<string | null>(null)
  const [savedOnly, setSavedOnly] = useState(false)
  const [sort, setSort] = useState<RunSort>('newest')
  const { showPurchaseCredits } = usePurchaseCredits()
  const { runs, total, usage, loaded, loading, error, hasMore, loadMore, reload, remove, save } = useRuns({ page, sort, saved: savedOnly ? true : null })
  // The run being worked on, the one whose Delete waits for a second click, and what went wrong with one
  const [busy, setBusy] = useState<{ id: string; action: Action } | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)
  const [failed, setFailed] = useState<{ id: string; message: string; full: boolean } | null>(null)

  // A Delete that isn't confirmed goes back to Delete
  useEffect(() => {
    if (!confirming) return
    const timer = setTimeout(() => setConfirming(null), 4000)
    return () => clearTimeout(timer)
  }, [confirming])

  const act = async (run: StoredRun, action: Action) => {
    setBusy({ id: run.id, action })
    setFailed(null)
    setConfirming(null)
    try {
      if (action === 'download') await downloadRun(run)
      else if (action === 'delete') await remove(run)
      else await save(run, action === 'save')
    } catch (err) {
      setFailed({ id: run.id, message: err instanceof Error ? err.message : 'Something went wrong', full: errorCode(err) === 'STORAGE_FULL' })
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="sr">
      {usage && <Usage usage={usage} onAddCredits={showPurchaseCredits} />}
      <Inputs />

      <div className="sr-bar">
        <div className="oz-chips" role="radiogroup" aria-label="Runs shown">
          {PAGES.map((p) => (
            <button key={p.label} type="button" role="radio" aria-checked={page === p.value} className="oz-chip" onClick={() => setPage(p.value)}>
              {p.label}
            </button>
          ))}
        </div>
        <div className="sr-bar__side">
          <button type="button" role="switch" aria-checked={savedOnly} className={`oz-chip${savedOnly ? ' active' : ''}`} onClick={() => setSavedOnly(!savedOnly)}>
            Saved
          </button>
          <div className="oz-chips" role="radiogroup" aria-label="Order">
            {SORTS.map((s) => (
              <button key={s.value} type="button" role="radio" aria-checked={sort === s.value} className="oz-chip" onClick={() => setSort(s.value)}>
                {s.label}
              </button>
            ))}
          </div>
        </div>
      </div>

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

      {loaded && runs.length === 0 && loading !== 'first' && !error && (
        <EmptyState glyph="ledger">{savedOnly ? 'No saved runs.' : 'No runs stored yet.'}</EmptyState>
      )}

      {runs.length > 0 && (
        <ol className={`sr-list${loading === 'first' ? ' is-stale' : ''}`} aria-busy={loading === 'first'}>
          {runs.map((run) => {
            const stored = run.status === 'stored'
            const working = busy?.id === run.id ? busy.action : null
            const path = runPath(run)
            return (
              <li key={run.id} className={`sr-row${stored ? '' : ' sr-row--gone'}`}>
                <div className="sr-main">
                  {path ? (
                    <Link to={path} className="sr-title sr-title--link" title="Open on its page">
                      {run.title}
                    </Link>
                  ) : (
                    <span className="sr-title">{run.title}</span>
                  )}
                  <span className="sr-meta">
                    {[run.title.startsWith(run.label) ? null : run.label, run.summary.line, runDay(runDate(run.created_at))].filter(Boolean).join(' · ')}
                    {run.model_changed && (
                      <span className="oz-tag sr-tag" title="Its custom model was retrained, replaced or deleted since">
                        Model changed
                      </span>
                    )}
                  </span>
                  {failed?.id === run.id && (
                    <span className="sr-failed" role="alert">
                      {failed.message}{' '}
                      {failed.full && (
                        <button type="button" className="oz-link" onClick={showPurchaseCredits}>
                          Add credits
                        </button>
                      )}
                    </span>
                  )}
                </div>
                <div className="sr-side">
                  <span className="sr-size">{stored ? formatBytes(run.bytes) : '–'}</span>
                  {run.saved ? <span className="oz-tag">Saved</span> : <span className="sr-expiry">{runExpiry(run)}</span>}
                </div>
                <div className="sr-actions">
                  {stored && (
                    <button type="button" className="oz-link" disabled={busy !== null} onClick={() => act(run, run.saved ? 'unsave' : 'save')}>
                      {working === 'save' ? 'Saving' : working === 'unsave' ? 'Unsaving' : run.saved ? 'Unsave' : 'Save'}
                    </button>
                  )}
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
        /* Used of the limit, a bar, and what it is made of */
        .sr .sr-usage {
          padding: 1.5rem 0 1.25rem;
          border-bottom: 1px solid var(--oz-rule);
          font-variant-numeric: tabular-nums;
        }
        .sr .sr-used {
          display: flex;
          flex-wrap: wrap;
          align-items: baseline;
          gap: 0.3rem 0.6rem;
        }
        .sr .sr-used__value {
          font-size: 1.6rem;
          font-weight: 500;
          letter-spacing: -0.03em;
          line-height: 1.1;
        }
        .sr .sr-used__limit {
          color: var(--oz-fg-dim);
          font-size: 0.9375rem;
        }
        .sr .sr-used__rule {
          margin-left: auto;
          color: var(--oz-fg-dim);
          font-size: 0.85rem;
        }
        .sr .sr-bar-track {
          height: 4px;
          margin-top: 0.9rem;
          background: var(--oz-rule);
        }
        .sr .sr-bar-track span {
          display: block;
          height: 100%;
          background: var(--oz-fg);
        }
        .sr .sr-bar-track.is-full span {
          background: var(--oz-danger);
        }
        .sr .sr-full {
          align-items: center;
          margin-top: 1rem;
        }
        .sr .sr-full svg {
          margin-top: 0;
        }
        .sr .sr-lines {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(17rem, 1fr));
          gap: 0 2.5rem;
          margin: 1rem 0 0;
        }
        .sr .sr-lines > div {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto 5.5rem;
          align-items: baseline;
          gap: 0.75rem;
          padding: 0.45rem 0;
          border-bottom: 1px solid var(--oz-rule);
          font-size: 0.875rem;
        }
        .sr .sr-lines dt {
          color: var(--oz-fg-dim);
        }
        .sr .sr-lines dd {
          margin: 0;
          text-align: right;
          white-space: nowrap;
        }
        .sr .sr-lines dd:first-of-type {
          color: var(--oz-fg-dim);
          font-size: 0.8rem;
        }
        .sr .sr-lines__recent dd:last-of-type {
          color: var(--oz-fg-dim);
        }
        .sr .sr-inputs {
          padding-top: 1.5rem;
          border-bottom: 1px solid var(--oz-rule);
        }
        .sr .sr-inputs .sr-row:last-child {
          border-bottom: none;
        }
        .sr .sr-inputs .sr-row {
          padding: 0.75rem 0;
        }
        .sr .sr-actions--one {
          min-width: 6.5rem;
        }
        .sr .sr-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 0.75rem 1.5rem;
          padding: 1.5rem 0;
          border-bottom: 1px solid var(--oz-rule);
        }
        .sr .sr-bar__side {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 0.75rem 1.5rem;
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
          align-items: flex-start;
          gap: 0.2rem;
          min-width: 0;
        }
        .sr .sr-title {
          max-width: 100%;
          font-size: 0.9375rem;
          line-height: 1.4;
          overflow-wrap: anywhere;
        }
        .sr .sr-title--link {
          color: inherit;
          text-decoration: none;
          border-bottom: 1px solid transparent;
          transition: border-color 0.2s ease, color 0.2s ease;
        }
        .sr .sr-title--link:hover {
          border-color: var(--oz-mark);
          color: var(--oz-mark);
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
        .sr .sr-tag {
          margin-left: 0.6rem;
        }
        .sr .sr-failed {
          color: var(--oz-danger);
          font-size: 0.85rem;
          line-height: 1.45;
        }
        .sr .sr-failed .oz-link {
          color: var(--oz-fg);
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
          min-width: 16.5rem;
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
          .sr .sr-used__rule { margin-left: 0; width: 100%; }
        }
      `}</style>
    </div>
  )
}

export default StoredRuns
