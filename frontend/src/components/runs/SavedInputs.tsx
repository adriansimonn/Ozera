/**
 * A picker's "Yours": the inputs of one kind the user saved from their runs (datasets, pair
 * sets, text sets or concepts), newest first. Picking one runs with it without sending it
 * again. Each can be renamed and deleted; the runs that used one keep their copy.
 */

import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { MoreHorizontal } from 'lucide-react'
import type { SavedInputs as SavedInputList } from '../../hooks/useSavedInputs'
import { inputLine } from '../../lib/inputs'
import { useAuthStore } from '../../stores/authStore'
import type { SavedInput } from '../../types/inputs'

interface Props {
  /** The list (the page's hook holds it, so its run and the assistant read the same one) */
  list: SavedInputList
  /** The one the page will run with */
  selected: number | null
  onPick: (input: SavedInput) => void
  /** One that was open was deleted */
  onRemoved?: (input: SavedInput) => void
  /** What the page adds under the chosen one */
  detail?: (input: SavedInput) => ReactNode
  disabled?: boolean
  /** The assistant's name for the list, when it has one */
  assist?: string
}

export function SavedInputs({ list, selected, onPick, onRemoved, detail, disabled, assist }: Props) {
  const { isAuthenticated } = useAuthStore()
  // The row whose menu is open, the one being renamed, the one whose Delete waits for a second click
  const [menu, setMenu] = useState<number | null>(null)
  const [renaming, setRenaming] = useState<{ id: number; name: string } | null>(null)
  const [confirming, setConfirming] = useState<number | null>(null)
  const [busy, setBusy] = useState<number | null>(null)
  const [failed, setFailed] = useState<{ id: number; message: string } | null>(null)

  // A Delete that isn't confirmed goes back to Delete
  useEffect(() => {
    if (confirming == null) return
    const timer = setTimeout(() => setConfirming(null), 4000)
    return () => clearTimeout(timer)
  }, [confirming])

  if (!isAuthenticated) return <div className="oz-inputs oz-inputs--note">Sign in to save inputs</div>

  const act = async (input: SavedInput, work: () => Promise<unknown>, removed = false) => {
    setBusy(input.id)
    setFailed(null)
    setConfirming(null)
    try {
      await work()
      setMenu(null)
      setRenaming(null)
      if (removed) onRemoved?.(input)
    } catch (err) {
      setFailed({ id: input.id, message: err instanceof Error ? err.message : 'Something went wrong' })
    } finally {
      setBusy(null)
    }
  }

  const submitName = (event: FormEvent, input: SavedInput) => {
    event.preventDefault()
    const name = renaming?.name.trim()
    if (!name || name === input.name) setRenaming(null)
    else act(input, () => list.rename(input, name))
  }

  return (
    <div className="oz-inputs" data-assist={assist}>
      {list.error && (
        <div className="in-note" role="alert">
          {list.error}{' '}
          <button type="button" className="oz-link" onClick={() => list.reload()}>
            Try again
          </button>
        </div>
      )}
      {list.loaded && list.inputs.length === 0 && !list.error && (
        <div className="in-note" title="Open a run’s menu in Runs, below, to save what it ran on">
          None yet. Save one from a run’s menu.
        </div>
      )}

      {list.inputs.map((input) => {
        const active = input.id === selected
        const working = busy === input.id
        return (
          <div key={input.id} className={`in-row${active ? ' is-active' : ''}`}>
            {renaming?.id === input.id ? (
              <form className="in-rename" onSubmit={(e) => submitName(e, input)}>
                <input
                  autoFocus
                  className="in-input"
                  value={renaming.name}
                  maxLength={100}
                  aria-label="Name"
                  disabled={working}
                  onChange={(e) => setRenaming({ id: input.id, name: e.target.value })}
                  onKeyDown={(e) => e.key === 'Escape' && setRenaming(null)}
                />
                <button type="submit" className="oz-link" disabled={working}>
                  {working ? 'Saving' : 'Rename'}
                </button>
                <button type="button" className="oz-link" onClick={() => setRenaming(null)}>
                  Cancel
                </button>
              </form>
            ) : (
              <div className="in-head">
                <button type="button" className="in-pick" onClick={() => onPick(input)} disabled={disabled} aria-pressed={active} title={input.name}>
                  <span className="in-name">{input.name}</span>
                  <span className="in-meta">{inputLine(input)}</span>
                </button>
                <button
                  type="button"
                  className="in-more"
                  aria-label={`More for ${input.name}`}
                  aria-expanded={menu === input.id}
                  onClick={() => {
                    setMenu(menu === input.id ? null : input.id)
                    setConfirming(null)
                  }}
                >
                  <MoreHorizontal size={18} strokeWidth={2.25} aria-hidden="true" />
                </button>
              </div>
            )}

            {menu === input.id && renaming?.id !== input.id && (
              <div className="in-menu" role="group" aria-label="Saved input actions">
                <button
                  type="button"
                  className="oz-link"
                  disabled={busy !== null}
                  onClick={() => {
                    setRenaming({ id: input.id, name: input.name })
                    setMenu(null)
                  }}
                >
                  Rename
                </button>
                {confirming === input.id ? (
                  <button type="button" className="oz-link in-danger" disabled={busy !== null} onClick={() => act(input, () => list.remove(input), true)}>
                    Delete for good
                  </button>
                ) : (
                  <button type="button" className="oz-link" disabled={busy !== null} onClick={() => setConfirming(input.id)} title="Runs that used it keep their copy">
                    {working ? 'Deleting' : 'Delete'}
                  </button>
                )}
              </div>
            )}

            {active && detail && <div className="in-detail">{detail(input)}</div>}

            {failed?.id === input.id && (
              <div className="in-failed" role="alert">
                {failed.message}
              </div>
            )}
          </div>
        )
      })}

      <style>{`
        /* A ruled list, the chosen one marked (as the built-in lists beside it) */
        .oz-inputs { display: flex; flex-direction: column; margin-top: 0.9rem; }
        .oz-inputs--note, .oz-inputs .in-note { color: var(--oz-fg-dim); font-size: 0.85rem; line-height: 1.45; }
        .oz-inputs .in-row { position: relative; border-top: 1px solid var(--oz-rule); }
        .oz-inputs .in-row:last-of-type { border-bottom: 1px solid var(--oz-rule); }
        .oz-inputs .in-row.is-active::after { content: ''; position: absolute; left: 0; bottom: -1px; width: 100%; height: 1px; background: var(--oz-mark); }
        .oz-inputs .in-head { display: flex; align-items: center; gap: 0.5rem; }
        .oz-inputs .in-pick {
          display: flex; flex: 1; min-width: 0; justify-content: space-between; align-items: baseline; gap: 0.75rem; padding: 0.7rem 0;
          background: none; border: none; color: var(--oz-fg-dim); text-align: left; cursor: pointer; transition: color 0.2s ease;
        }
        .oz-inputs .in-pick:hover:not(:disabled), .oz-inputs .in-row.is-active .in-pick { color: var(--oz-fg); }
        .oz-inputs .in-pick:disabled { cursor: not-allowed; }
        .oz-inputs .in-name { min-width: 0; font-size: 0.9375rem; font-weight: 500; letter-spacing: -0.01em; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .oz-inputs .in-meta { flex: none; font-size: 0.8rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
        .oz-inputs .in-more { display: inline-flex; flex: none; padding: 0.15rem; background: none; border: 1px solid transparent; color: var(--oz-fg); cursor: pointer; }
        .oz-inputs .in-more:hover, .oz-inputs .in-more[aria-expanded='true'] { border-color: var(--oz-rule-strong); }
        .oz-inputs .in-menu { display: flex; flex-wrap: wrap; gap: 0.35rem 1.1rem; padding-bottom: 0.7rem; font-size: 0.8rem; }
        .oz-inputs .in-detail { display: flex; flex-direction: column; align-items: flex-start; gap: 0.6rem; padding-bottom: 1rem; font-size: 0.85rem; }
        /* Over the link's own hover colour: the pointer is on it when it appears */
        .oz-inputs .oz-link.in-danger, .oz-inputs .oz-link.in-danger:hover:not(:disabled) { border-color: var(--oz-danger); color: var(--oz-danger); }
        .oz-inputs .in-rename { display: flex; align-items: center; gap: 0.75rem; padding: 0.55rem 0; font-size: 0.8rem; }
        .oz-inputs .in-input {
          flex: 1; min-width: 0; padding: 0.3rem 0.45rem; background: transparent; border: 1px solid var(--oz-rule-strong);
          color: var(--oz-fg); font: inherit; font-size: 0.875rem;
        }
        .oz-inputs .in-input:focus { outline: none; border-color: var(--oz-fg); }
        .oz-inputs .in-failed { padding-bottom: 0.7rem; color: var(--oz-danger); font-size: 0.8rem; line-height: 1.45; }
      `}</style>
    </div>
  )
}

export default SavedInputs
