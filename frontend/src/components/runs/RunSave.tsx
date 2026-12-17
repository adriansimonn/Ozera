/**
 * Save for the run a page has open, on the page's header: an unsaved run says when it expires
 * and can be saved (kept until deleted, within the storage limit); a saved one can be unsaved.
 * A run that couldn't be stored says so.
 */

import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { errorCode, runsClient } from '../../api/client'
import { usePurchaseCredits } from '../../contexts/PurchaseCreditsContext'
import { runExpiry } from '../../lib/runs'
import type { StoredRun } from '../../types/runs'

interface Props {
  run: StoredRun
  /** The run as it is after a save or an unsave */
  onChange: (run: StoredRun) => void
}

export function RunSave({ run, onChange }: Props) {
  const navigate = useNavigate()
  const { showPurchaseCredits } = usePurchaseCredits()
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState<{ message: string; full: boolean } | null>(null)

  useEffect(() => setFailed(null), [run.id])

  if (run.status === 'unkept') {
    return (
      <div className="oz-run-save">
        <span className="rs-note rs-note--warn" title="It couldn’t be stored. It stays open here for a few hours.">
          Not kept
        </span>
        <style>{STYLE}</style>
      </div>
    )
  }
  if (run.status !== 'stored') return null

  const toggle = async () => {
    setBusy(true)
    setFailed(null)
    try {
      onChange({ ...run, ...(await runsClient.update(run.id, { saved: !run.saved })) })
    } catch (err) {
      setFailed({ message: err instanceof Error ? err.message : 'Something went wrong', full: errorCode(err) === 'STORAGE_FULL' })
    } finally {
      setBusy(false)
    }
  }

  const expiry = run.saved ? null : runExpiry(run)
  return (
    <div className="oz-run-save">
      {run.saved ? <span className="oz-tag">Saved</span> : expiry && <span className="rs-note">{expiry}</span>}
      <button type="button" className="oz-link" disabled={busy} onClick={toggle} title={run.saved ? undefined : 'Keep until deleted'}>
        {run.saved ? (busy ? 'Unsaving' : 'Unsave') : busy ? 'Saving' : 'Save'}
      </button>
      {failed && (
        <span className="rs-failed" role="alert" title={failed.message}>
          {failed.full ? 'Storage full' : failed.message}
          {failed.full && (
            <>
              <button type="button" className="oz-link" onClick={() => navigate('/settings?tab=storage')}>
                Storage
              </button>
              <button type="button" className="oz-link" onClick={showPurchaseCredits}>
                Add credits
              </button>
            </>
          )}
        </span>
      )}
      <style>{STYLE}</style>
    </div>
  )
}

const STYLE = `
  .oz-run-save { display: flex; align-items: center; flex-wrap: wrap; gap: 0.4rem 0.85rem; font-size: 0.85rem; }
  .oz-run-save .rs-note { color: var(--oz-fg-dim); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .oz-run-save .rs-note--warn { color: var(--oz-warn); }
  .oz-run-save .rs-failed { display: flex; align-items: center; gap: 0.85rem; color: var(--oz-danger); }
  .oz-run-save .rs-failed .oz-link { color: var(--oz-fg); }
`

export default RunSave
