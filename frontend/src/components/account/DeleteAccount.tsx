/**
 * Deleting the account (Settings → Account): a button, and a dialog that says what goes, what
 * stays and the balance that is lost, and takes the email typed back. Afterwards this browser is
 * signed out and what it kept of the account is dropped.
 */

import { useCallback, useEffect, useState } from 'react'
import { X } from 'lucide-react'
import { apiClient } from '../../api/axios'
import { supabase } from '../../lib/supabase'
import { Spinner } from '../common/Spinner'

interface DeletionStatus {
  /** Whether this backend can delete an account */
  available: boolean
  /** What of the account is running; deletion is refused while any is */
  running: string[]
  balance_usd: number
}

const GOES = ['Runs, saved or not', 'Saved inputs, chats, saved probes, hypotheses', 'Custom model, dataset, uploaded SAE', 'Your sign-in']
const STAYS = ['Record of payments and charges', 'Shared atlases and explanations, with no author']

export function DeleteAccount({ email }: { email: string }) {
  const [status, setStatus] = useState<DeletionStatus | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [open, setOpen] = useState(false)
  const [typed, setTyped] = useState('')
  const [deleting, setDeleting] = useState(false)
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try {
      const response = await apiClient.get<DeletionStatus>('/account/deletion')
      setStatus(response.data)
    } catch {
      // A backend that doesn't know the route can't delete an account either
      setStatus(null)
    } finally {
      setLoaded(true)
    }
  }, [])

  useEffect(() => {
    load()
  }, [load])

  const close = useCallback(() => {
    if (deleting) return
    setOpen(false)
    setTyped('')
    setError('')
  }, [deleting])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, close])

  const available = status?.available === true
  const running = status?.running ?? []
  const matches = typed.trim().toLowerCase() === email.trim().toLowerCase()

  const confirm = async () => {
    setDeleting(true)
    setError('')
    try {
      await apiClient.delete('/account', { data: { email: typed.trim() } })
    } catch (e: any) {
      const body = e?.response?.data
      if (body?.code === 'ACCOUNT_BUSY' && Array.isArray(body.running)) {
        setStatus((s) => (s ? { ...s, running: body.running } : s))
      } else if (body?.code === 'DELETION_UNAVAILABLE') {
        setStatus((s) => (s ? { ...s, available: false } : s))
        setOpen(false)
      } else {
        setError(typeof body?.detail === 'string' ? body.detail : "Couldn't delete the account")
      }
      setDeleting(false)
      return
    }
    // The account is gone: sign out, drop what this browser kept of it, and leave the app
    try {
      await supabase.auth.signOut()
    } catch {
      // Its session ends with the login either way
    }
    try {
      localStorage.clear()
      sessionStorage.clear()
    } catch {
      // Storage the browser won't let us touch
    }
    window.location.assign('/')
  }

  return (
    <div className="da">
      <button
        type="button"
        className="oz-btn oz-btn--danger"
        disabled={!available}
        onClick={() => {
          setOpen(true)
          load()
        }}
      >
        Delete Account
      </button>
      {loaded && !available && <span className="oz-hint">Not available right now</span>}

      {open && (
        <div className="oz-overlay" onClick={close}>
          <div className="oz-modal da-modal" role="dialog" aria-modal="true" aria-labelledby="da-title" onClick={(e) => e.stopPropagation()}>
            <button onClick={close} className="oz-icon-btn oz-modal__close" aria-label="Close" disabled={deleting}>
              <X />
            </button>
            <h2 className="oz-modal__title" id="da-title">Delete account</h2>

            <div className="da-lists">
              <div>
                <span className="oz-label">Deleted</span>
                <ul>
                  {GOES.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
              <div>
                <span className="oz-label">Kept</span>
                <ul>
                  {STAYS.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="da-balance">
              <span className="oz-label">Balance lost</span>
              <span className="da-amount oz-num">${(status?.balance_usd ?? 0).toFixed(2)}</span>
            </div>

            {running.length > 0 ? (
              <p className="oz-note oz-note--warn" role="alert">
                Running: {running.join(', ')}. Cancel or wait.
              </p>
            ) : (
              <>
                <label className="oz-label" htmlFor="da-email">
                  Type {email} to confirm. This can't be undone.
                </label>
                <input
                  id="da-email"
                  type="email"
                  className="oz-input"
                  value={typed}
                  onChange={(e) => setTyped(e.target.value)}
                  autoComplete="off"
                  autoFocus
                  disabled={deleting}
                />
              </>
            )}
            {error && (
              <p className="oz-note oz-note--error" role="alert">
                {error}
              </p>
            )}

            <div className="oz-modal__actions">
              <button onClick={close} disabled={deleting} className="oz-btn oz-btn--ghost">
                Cancel
              </button>
              <button onClick={confirm} disabled={!matches || deleting || running.length > 0} className="oz-btn oz-btn--danger">
                {deleting && <Spinner />}
                Delete Account
              </button>
            </div>
          </div>
        </div>
      )}

      <style>{`
        .oz-app .da {
          display: flex;
          align-items: center;
          gap: 0.75rem;
        }
        .oz-app .da .da-modal {
          max-width: 30rem;
        }
        .oz-app .da .da-lists {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 1.25rem;
          margin: 0.5rem 0 1.25rem;
        }
        .oz-app .da .da-lists ul {
          margin: 0;
          padding: 0;
          list-style: none;
          font-size: 0.9375rem;
          line-height: 1.45;
        }
        .oz-app .da .da-lists li + li {
          margin-top: 0.3rem;
        }
        .oz-app .da .da-balance {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          margin-bottom: 1.25rem;
          padding: 0.75rem 0;
          border-top: 1px solid var(--oz-rule);
          border-bottom: 1px solid var(--oz-rule);
        }
        .oz-app .da .da-balance .oz-label {
          margin: 0;
        }
        .oz-app .da .da-amount {
          font-size: 1.5rem;
          font-weight: 500;
          letter-spacing: -0.03em;
        }
        .oz-app .da .oz-note {
          margin: 0.75rem 0 0;
        }
        .oz-app .da .oz-modal__actions {
          margin-top: 1.5rem;
        }
        @media (max-width: 480px) {
          .oz-app .da .da-lists { grid-template-columns: minmax(0, 1fr); }
        }
      `}</style>
    </div>
  )
}

export default DeleteAccount
