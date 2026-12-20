/**
 * A page's stored runs, newest first, ten at a time: each opens on the page by its address
 * (`?run=`), and can be saved (kept until deleted, within the storage limit), renamed,
 * downloaded and deleted. Unsaved runs say when they expire; expired ones stay as records.
 * The run that is open lists its follow-ups under it (a steer of a sweep, an intervention on a
 * graph): each opens in its view, and goes with its run when that is saved or deleted.
 * A run on the user's own dataset, pairs, texts or concept can save that input under a name,
 * for the page's picker to offer again ("Yours").
 */

import { useEffect, useState, type FormEvent } from 'react'
import { MoreHorizontal } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { errorCode, inputsClient, runsClient } from '../../api/client'
import { usePurchaseCredits } from '../../contexts/PurchaseCreditsContext'
import type { RunParam } from '../../hooks/useRunParam'
import { useRuns } from '../../hooks/useRuns'
import { INPUT_NOUNS } from '../../lib/inputs'
import { downloadRun, forgetRun, opensOnPage, runExpiry, runLine, type RunPage } from '../../lib/runs'
import { useAuthStore } from '../../stores/authStore'
import { useRunsStore } from '../../stores/runsStore'
import type { StoredRun } from '../../types/runs'
import { Spinner } from '../common/Spinner'

const SHOWN_AT_A_TIME = 10

type Action = 'save' | 'unsave' | 'rename' | 'download' | 'delete' | 'input'

interface Props {
  page: RunPage
  /** The page's run address: which run is open, and how one is opened */
  param: RunParam
  /** The assistant's name for the list, when it has one */
  assist?: string
}

export function RunList({ page, param, assist }: Props) {
  const { isAuthenticated } = useAuthStore()
  const navigate = useNavigate()
  const { showPurchaseCredits } = usePurchaseCredits()
  const { runs, total, loaded, loading, error, hasMore, loadMore, reload, remove, save, rename } = useRuns({ page, size: SHOWN_AT_A_TIME })
  // The row whose menu is open, the one being renamed, the one whose Delete waits for a second click
  const [menu, setMenu] = useState<string | null>(null)
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null)
  // The run whose input is being saved under a name, and what a row's input was saved as
  const [naming, setNaming] = useState<{ id: string; name: string } | null>(null)
  const [named, setNamed] = useState<{ id: string; name: string; existing: boolean } | null>(null)
  const [confirming, setConfirming] = useState<string | null>(null)
  const [busy, setBusy] = useState<{ id: string; action: Action } | null>(null)
  const [failed, setFailed] = useState<{ id: string; message: string; full: boolean } | null>(null)
  // The open run's follow-ups, newest first
  const [followUps, setFollowUps] = useState<{ of: string; runs: StoredRun[] } | null>(null)
  const changed = useRunsStore((s) => s.changed)
  const openId = param.openId

  useEffect(() => {
    if (!isAuthenticated || !openId) {
      setFollowUps(null)
      return
    }
    let cancelled = false
    runsClient
      .list({ parent: openId, limit: 50 })
      .then((response) => !cancelled && setFollowUps({ of: openId, runs: response.runs }))
      .catch(() => !cancelled && setFollowUps(null))
    return () => {
      cancelled = true
    }
  }, [isAuthenticated, openId, changed])

  // A Delete that isn't confirmed goes back to Delete
  useEffect(() => {
    if (!confirming) return
    const timer = setTimeout(() => setConfirming(null), 4000)
    return () => clearTimeout(timer)
  }, [confirming])

  if (!isAuthenticated) return <div className="oz-runs oz-runs--note">Sign in to keep runs</div>

  const act = async (run: StoredRun, action: Action, title?: string) => {
    setBusy({ id: run.id, action })
    setFailed(null)
    setConfirming(null)
    try {
      if (action === 'save' || action === 'unsave') await save(run, action === 'save')
      else if (action === 'input') {
        const saved = await inputsClient.save(run.id, title)
        setNamed({ id: run.id, name: saved.name, existing: saved.existing })
      } else if (action === 'rename') await rename(run, title ?? run.title)
      else if (action === 'download') await downloadRun(run)
      else if (run.parent) {
        // A follow-up goes alone: the run it follows stays open
        await runsClient.delete(run.id)
        forgetRun(run.id)
        useRunsStore.getState().touch()
      } else {
        await remove(run)
        param.forget(run.id)
      }
      setMenu(null)
      setRenaming(null)
      setNaming(null)
    } catch (err) {
      setFailed({ id: run.id, message: err instanceof Error ? err.message : 'Something went wrong', full: errorCode(err) === 'STORAGE_FULL' })
    } finally {
      setBusy(null)
    }
  }

  const submitName = (event: FormEvent, run: StoredRun) => {
    event.preventDefault()
    const title = renaming?.title.trim()
    if (!title || title === run.title) setRenaming(null)
    else act(run, 'rename', title)
  }

  return (
    <div className="oz-runs" data-assist={assist}>
      {error && (
        <div className="rl-note" role="alert">
          {error}{' '}
          <button type="button" className="oz-link" onClick={reload}>
            Try again
          </button>
        </div>
      )}
      {!loaded && loading && (
        <div className="rl-note">
          <Spinner label="Loading runs" />
        </div>
      )}
      {param.notKept && (
        <div className="rl-note rl-note--warn" role="status">
          {param.notKept === 'too_large' ? 'This run is too large to keep' : 'This run couldn’t be kept'}
        </div>
      )}
      {loaded && runs.length === 0 && !error && !param.notKept && <div className="rl-note">None yet</div>}

      {runs.flatMap((root) => [root, ...(followUps?.of === root.id ? followUps.runs : [])]).map((run) => {
        const stored = run.status === 'stored'
        const child = !!run.parent
        const open = !child && param.openId === run.id
        const working = busy?.id === run.id ? busy.action : null
        // A follow-up is saved, and expires, with the run it follows: only one left unsaved under a saved run says so
        const expiry = run.saved || (child && !runs.find((r) => r.id === run.parent)?.saved) ? null : runExpiry(run)
        const opens = stored ? opensOnPage(run) : !child
        return (
          <div key={run.id} className={`rl-row${open ? ' is-active' : ''}${stored ? '' : ' is-gone'}${child ? ' is-child' : ''}`}>
            {renaming?.id === run.id ? (
              <form className="rl-rename" onSubmit={(e) => submitName(e, run)}>
                <input
                  autoFocus
                  className="rl-input"
                  value={renaming.title}
                  maxLength={200}
                  aria-label="Name"
                  disabled={working === 'rename'}
                  onChange={(e) => setRenaming({ id: run.id, title: e.target.value })}
                  onKeyDown={(e) => e.key === 'Escape' && setRenaming(null)}
                />
                <button type="submit" className="oz-link" disabled={working === 'rename'}>
                  {working === 'rename' ? 'Saving' : 'Rename'}
                </button>
                <button type="button" className="oz-link" onClick={() => setRenaming(null)}>
                  Cancel
                </button>
              </form>
            ) : (
              <button
                type="button"
                className="rl-pick"
                onClick={() => opens && param.open(run.id)}
                disabled={!opens}
                aria-pressed={open}
                title={opens ? run.title : `${run.title} (download to read it)`}
              >
                <span className="rl-title">{run.title}</span>
                <span className="rl-meta">
                  {open && param.opening ? 'Opening…' : runLine(run)}
                </span>
              </button>
            )}

            <div className="rl-foot">
              <span className="rl-state">
                {run.saved && !child && <span className="oz-tag">Saved</span>}
                {run.model_changed && (
                  <span className="oz-tag" title="Its custom model was retrained, replaced or deleted since">
                    Model changed
                  </span>
                )}
                {expiry && <span>{expiry}</span>}
              </span>
              <span className="rl-tools">
                {stored && !run.saved && !child && (
                  <button type="button" className="oz-link" disabled={busy !== null} onClick={() => act(run, 'save')} title="Keep until deleted">
                    {working === 'save' ? 'Saving' : 'Save'}
                  </button>
                )}
                <button
                  type="button"
                  className="rl-more"
                  aria-label={`More for ${run.title}`}
                  aria-expanded={menu === run.id}
                  onClick={() => {
                    setMenu(menu === run.id ? null : run.id)
                    setConfirming(null)
                  }}
                >
                  <MoreHorizontal size={18} strokeWidth={2.25} aria-hidden="true" />
                </button>
              </span>
            </div>

            {menu === run.id && (
              <div className="rl-menu" role="group" aria-label="Run actions">
                {stored && run.saved && !child && (
                  <button type="button" className="oz-link" disabled={busy !== null} onClick={() => act(run, 'unsave')}>
                    {working === 'unsave' ? 'Unsaving' : 'Unsave'}
                  </button>
                )}
                <button
                  type="button"
                  className="oz-link"
                  disabled={busy !== null}
                  onClick={() => {
                    setRenaming({ id: run.id, title: run.title })
                    setMenu(null)
                  }}
                >
                  Rename
                </button>
                {stored && !child && run.input && (
                  <button
                    type="button"
                    className="oz-link"
                    disabled={busy !== null}
                    title="Keep it under a name, to run with again"
                    onClick={() => {
                      setNaming({ id: run.id, name: '' })
                      setNamed(null)
                      setFailed(null)
                      setMenu(null)
                    }}
                  >
                    Save {INPUT_NOUNS[run.input]}
                  </button>
                )}
                {stored && (
                  <button type="button" className="oz-link" disabled={busy !== null} onClick={() => act(run, 'download')}>
                    {working === 'download' ? 'Downloading' : 'Download'}
                  </button>
                )}
                {confirming === run.id ? (
                  <button type="button" className="oz-link rl-danger" disabled={busy !== null} onClick={() => act(run, 'delete')}>
                    Delete for good
                  </button>
                ) : (
                  <button type="button" className="oz-link" disabled={busy !== null} onClick={() => setConfirming(run.id)}>
                    {working === 'delete' ? 'Deleting' : 'Delete'}
                  </button>
                )}
              </div>
            )}

            {naming?.id === run.id && run.input && (
              <form
                className="rl-rename rl-naming"
                onSubmit={(e) => {
                  e.preventDefault()
                  act(run, 'input', naming.name.trim() || undefined)
                }}
              >
                <input
                  autoFocus
                  className="rl-input"
                  value={naming.name}
                  maxLength={100}
                  placeholder="Name"
                  aria-label={`Name for the ${INPUT_NOUNS[run.input]}`}
                  disabled={working === 'input'}
                  onChange={(e) => setNaming({ id: run.id, name: e.target.value })}
                  onKeyDown={(e) => e.key === 'Escape' && setNaming(null)}
                />
                <button type="submit" className="oz-link" disabled={working === 'input'}>
                  {working === 'input' ? 'Saving' : `Save ${INPUT_NOUNS[run.input]}`}
                </button>
                <button type="button" className="oz-link" onClick={() => setNaming(null)}>
                  Cancel
                </button>
              </form>
            )}

            {named?.id === run.id && (
              <div className="rl-named" role="status">
                {named.existing ? 'Already saved as' : 'Saved as'} “{named.name}”
              </div>
            )}

            {failed?.id === run.id && (
              <div className="rl-failed" role="alert">
                <span>{failed.message}</span>
                {failed.full && (
                  <span className="rl-ways">
                    <button type="button" className="oz-link" onClick={() => navigate('/settings?tab=storage')}>
                      Storage
                    </button>
                    <button type="button" className="oz-link" onClick={showPurchaseCredits}>
                      Add credits
                    </button>
                  </span>
                )}
              </div>
            )}
          </div>
        )
      })}

      {hasMore && (
        <div className="rl-more-row">
          <span>
            {runs.length} of {total.toLocaleString()}
          </span>
          <button type="button" className="oz-link" onClick={loadMore} disabled={loading !== null}>
            {loading === 'more' ? 'Loading' : 'Show more'}
          </button>
        </div>
      )}

      <style>{`
        /* A ruled list, the run on screen marked */
        .oz-runs { display: flex; flex-direction: column; }
        .oz-runs--note, .oz-runs .rl-note { color: var(--oz-fg-dim); font-size: 0.85rem; line-height: 1.45; }
        .oz-runs .rl-note--warn { padding-bottom: 0.6rem; color: var(--oz-warn); }
        .oz-runs .rl-row { position: relative; padding: 0.6rem 0 0.65rem; border-top: 1px solid var(--oz-rule); }
        .oz-runs .rl-row:last-of-type { border-bottom: 1px solid var(--oz-rule); }
        .oz-runs .rl-row.is-active::after { content: ''; position: absolute; left: 0; bottom: -1px; width: 100%; height: 1px; background: var(--oz-mark); }
        .oz-runs .rl-pick {
          display: flex; flex-direction: column; gap: 0.15rem; width: 100%; min-width: 0; padding: 0; background: none; border: none;
          color: var(--oz-fg-dim); text-align: left; cursor: pointer; transition: color 0.2s ease;
        }
        .oz-runs .rl-pick:hover, .oz-runs .rl-row.is-active .rl-pick { color: var(--oz-fg); }
        .oz-runs .rl-title { font-size: 0.9rem; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .oz-runs .rl-meta { color: var(--oz-fg-dim); font-size: 0.78rem; font-variant-numeric: tabular-nums; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .oz-runs .rl-row.is-gone .rl-pick, .oz-runs .rl-row.is-gone .rl-pick:hover { color: var(--oz-fg-faint); }
        .oz-runs .rl-pick:disabled { cursor: default; }
        /* A follow-up, under the run it follows */
        .oz-runs .rl-row.is-child {
          display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 0.75rem; align-items: center;
          margin-left: 0.9rem; padding: 0.4rem 0 0.4rem 0.7rem; border-top: none; border-left: 1px solid var(--oz-rule-strong);
        }
        .oz-runs .rl-row.is-child:last-of-type { border-bottom: none; }
        .oz-runs .rl-row.is-child .rl-title { font-size: 0.84rem; }
        .oz-runs .rl-row.is-child .rl-foot { margin-top: 0; min-height: 0; }
        .oz-runs .rl-row.is-child .rl-menu, .oz-runs .rl-row.is-child .rl-failed, .oz-runs .rl-row.is-child .rl-rename { grid-column: 1 / -1; }
        .oz-runs .rl-foot { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; min-height: 1.6rem; margin-top: 0.3rem; }
        .oz-runs .rl-state { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem 0.5rem; min-width: 0; color: var(--oz-fg-dim); font-size: 0.78rem; font-variant-numeric: tabular-nums; }
        .oz-runs .rl-tools { display: flex; align-items: center; gap: 0.75rem; flex: none; font-size: 0.8rem; }
        .oz-runs .rl-more { display: inline-flex; padding: 0.15rem; background: none; border: 1px solid transparent; color: var(--oz-fg); cursor: pointer; }
        .oz-runs .rl-more:hover, .oz-runs .rl-more[aria-expanded='true'] { border-color: var(--oz-rule-strong); }
        .oz-runs .rl-menu { display: flex; flex-wrap: wrap; gap: 0.35rem 1.1rem; margin-top: 0.5rem; font-size: 0.8rem; }
        /* Over the link's own hover colour: the pointer is on it when it appears */
        .oz-runs .oz-link.rl-danger, .oz-runs .oz-link.rl-danger:hover:not(:disabled) { border-color: var(--oz-danger); color: var(--oz-danger); }
        .oz-runs .rl-rename { display: flex; align-items: center; gap: 0.75rem; font-size: 0.8rem; }
        .oz-runs .rl-naming { margin-top: 0.5rem; }
        .oz-runs .rl-named { margin-top: 0.5rem; color: var(--oz-fg-dim); font-size: 0.8rem; line-height: 1.45; }
        .oz-runs .rl-input {
          flex: 1; min-width: 0; padding: 0.3rem 0.45rem; background: transparent; border: 1px solid var(--oz-rule-strong);
          color: var(--oz-fg); font: inherit; font-size: 0.875rem;
        }
        .oz-runs .rl-input:focus { outline: none; border-color: var(--oz-fg); }
        .oz-runs .rl-failed { display: flex; flex-direction: column; gap: 0.4rem; margin-top: 0.5rem; color: var(--oz-danger); font-size: 0.8rem; line-height: 1.45; }
        .oz-runs .rl-ways { display: flex; gap: 1.1rem; color: var(--oz-fg); }
        .oz-runs .rl-more-row { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding-top: 0.7rem; color: var(--oz-fg-dim); font-size: 0.8rem; font-variant-numeric: tabular-nums; }
      `}</style>
    </div>
  )
}

export default RunList
