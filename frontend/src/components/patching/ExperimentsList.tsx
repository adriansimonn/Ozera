/**
 * Experiments this browser saved before continuations were kept in the account: read from
 * localStorage, opened and removed here, never added to. A continuation run now is a stored
 * run, listed with the page's runs.
 */

import { useEffect, useState } from 'react'
import type { PatchingExperiment } from '../../types/patching'

const STORAGE_KEY = 'ozera_patching_experiments'

function day(iso: string): string {
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

interface Props {
  onLoad: (experiment: PatchingExperiment) => void
  disabled?: boolean
}

export function LocalExperiments({ onLoad, disabled = false }: Props) {
  const [experiments, setExperiments] = useState<PatchingExperiment[]>([])
  // The row whose Remove waits for a second click
  const [confirming, setConfirming] = useState<string | null>(null)

  useEffect(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      const parsed = stored ? (JSON.parse(stored) as PatchingExperiment[]) : []
      if (Array.isArray(parsed)) {
        setExperiments([...parsed].sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()))
      }
    } catch {
      // Unreadable storage: nothing to show
    }
  }, [])

  const remove = (id: string) => {
    const left = experiments.filter((e) => e.id !== id)
    setExperiments(left)
    setConfirming(null)
    try {
      if (left.length > 0) localStorage.setItem(STORAGE_KEY, JSON.stringify(left))
      else localStorage.removeItem(STORAGE_KEY)
    } catch {
      // The list on screen is still right
    }
  }

  if (experiments.length === 0) return null

  return (
    <div className="oz-local-experiments">
      <h2 className="dp-heading" title="Saved in this browser only, before runs were kept in your account">
        This browser
      </h2>
      {experiments.map((experiment) => (
        <div key={experiment.id} className="le-row">
          <button type="button" className="le-pick" disabled={disabled} onClick={() => onLoad(experiment)} title={experiment.target_prompt}>
            <span className="le-title">{experiment.name}</span>
            <span className="le-meta">{[experiment.model_id, `${experiment.patches.length} patch${experiment.patches.length === 1 ? '' : 'es'}`, day(experiment.created_at)].filter(Boolean).join(' · ')}</span>
          </button>
          {confirming === experiment.id ? (
            <button type="button" className="oz-link le-danger" onClick={() => remove(experiment.id)}>
              Remove for good
            </button>
          ) : (
            <button type="button" className="oz-link" onClick={() => setConfirming(experiment.id)}>
              Remove
            </button>
          )}
        </div>
      ))}

      <style>{`
        .oz-local-experiments { margin-top: 1.75rem; }
        .oz-local-experiments .le-row { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding: 0.55rem 0; border-top: 1px solid var(--oz-rule); font-size: 0.8rem; }
        .oz-local-experiments .le-row:last-of-type { border-bottom: 1px solid var(--oz-rule); }
        .oz-local-experiments .le-pick {
          display: flex; flex-direction: column; gap: 0.15rem; flex: 1; min-width: 0; padding: 0; background: none; border: none;
          color: var(--oz-fg-dim); text-align: left; cursor: pointer; transition: color 0.2s ease;
        }
        .oz-local-experiments .le-pick:hover:not(:disabled) { color: var(--oz-fg); }
        .oz-local-experiments .le-pick:disabled { cursor: not-allowed; }
        .oz-local-experiments .le-title { font-size: 0.9rem; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .oz-local-experiments .le-meta { font-size: 0.78rem; font-variant-numeric: tabular-nums; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .oz-local-experiments .oz-link.le-danger, .oz-local-experiments .oz-link.le-danger:hover:not(:disabled) { border-color: var(--oz-danger); color: var(--oz-danger); }
      `}</style>
    </div>
  )
}

export default LocalExperiments
