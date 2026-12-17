/**
 * What a page shows for a run that can't be opened: expired (with what its record still says),
 * deleted or never the user's, or unreadable right now. In place of an empty page.
 */

import type { ReactNode } from 'react'
import type { RunParam } from '../../hooks/useRunParam'
import { runDate, runDay, runExpiry } from '../../lib/runs'
import type { RunGoneInfo } from '../../types/runs'
import { EmptyState } from '../common/EmptyState'

interface Props {
  gone: RunGoneInfo
  /** Back to what the page shows */
  onDismiss: () => void
  /** Read it again (when the read itself failed) */
  onRetry: () => void
}

export function RunGone({ gone, onDismiss, onRetry }: Props) {
  const run = gone.run
  const made = run ? runDate(run.created_at) : null
  const record = run
    ? [run.title, run.title.startsWith(run.label) ? null : run.label, run.summary?.line, made && !Number.isNaN(made.getTime()) ? `made ${runDay(made)}` : null].filter(Boolean)
    : []
  return (
    <div className="oz-run-gone" role="status">
      {/* An expired run's day as the lists print it (the reader's time zone) */}
      <EmptyState glyph="ledger">{(gone.code === 'expired' && run && runExpiry(run)) || gone.message}</EmptyState>
      {record.length > 0 && <p className="rg-record">{record.join(' · ')}</p>}
      {gone.code === 'expired' && <p className="rg-hint">Runs are kept 30 days unless saved</p>}
      <div className="rg-actions">
        {gone.code === 'error' && (
          <button type="button" className="oz-link" onClick={onRetry}>
            Try again
          </button>
        )}
        <button type="button" className="oz-link" onClick={onDismiss}>
          Dismiss
        </button>
      </div>
      <style>{`
        .oz-run-gone { display: flex; flex-direction: column; align-items: center; gap: 0.5rem; padding: 3rem 1.5rem; text-align: center; }
        .oz-run-gone .oz-empty { padding: 1.5rem 2rem 0.75rem; }
        .oz-run-gone .rg-record { max-width: 40rem; margin: 0; font-size: 0.9rem; overflow-wrap: anywhere; }
        .oz-run-gone .rg-hint { margin: 0; color: var(--oz-fg-dim); font-size: 0.85rem; }
        .oz-run-gone .rg-actions { display: flex; gap: 1.25rem; margin-top: 0.75rem; font-size: 0.875rem; }
      `}</style>
    </div>
  )
}

/**
 * A page's results area: RunGone in place of the views while the address names a run that can't
 * be opened. The views stay mounted (hidden), so results that cost GPU time survive it.
 */
export function RunStage({ param, children }: { param: RunParam; children: ReactNode }) {
  return (
    <>
      {param.gone && <RunGone gone={param.gone} onDismiss={param.dismiss} onRetry={param.retry} />}
      <div style={{ display: param.gone ? 'none' : 'contents' }}>{children}</div>
    </>
  )
}

export default RunGone
