/**
 * The Settings page's transactions: every one, the credits added, or the usage with what each
 * charge was for, newest first, a page at a time.
 */

import { useState } from 'react'
import { AlertCircle } from 'lucide-react'
import { useTransactions, type Transaction, type TransactionKind } from '../../hooks/useCredits'
import { EmptyState } from '../common/EmptyState'
import { Spinner } from '../common/Spinner'

const KINDS: { value: TransactionKind; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'added', label: 'Added' },
  { value: 'usage', label: 'Usage' },
]

const EMPTY: Record<TransactionKind, string> = {
  all: 'No transactions yet.',
  added: 'No credits added yet.',
  usage: 'No usage yet.',
}

// What a transaction paid for, by the page names the nav uses
const SOURCES: Record<Transaction['transaction_type'], string> = {
  credit_purchase: 'Purchase',
  admin_adjustment: 'Adjustment',
  inference_charge: 'Generate',
  inference_refund: 'Generate',
  patching_charge: 'Attribution',
  analysis_charge: 'Analysis',
  sae_charge: 'SAE Analysis',
  probe_charge: 'Probe Lab',
  geometry_charge: 'Geometry Lab',
  geometry_refund: 'Geometry Lab',
  autointerp_charge: 'Autointerp',
  autointerp_refund: 'Autointerp',
  circuit_charge: 'Circuit Tracing',
  circuit_refund: 'Circuit Tracing',
  training_charge: 'Custom Models',
  training_refund: 'Custom Models',
  assistant: 'Assistant',
  storage_charge: 'Storage',
  storage_refund: 'Storage',
}

function source(t: Transaction): string {
  // Model Diff is charged as patching, and atlases (built from the SAE page too) as geometry
  if (t.transaction_type === 'patching_charge' && t.description?.startsWith('Model diff')) return 'Model Diff'
  if (t.transaction_type.startsWith('geometry') && t.description?.startsWith('Geometry atlas')) return 'Atlas'
  return SOURCES[t.transaction_type] ?? 'Other'
}

/**
 * Dollars to the cent, or (exact) as the ledger keeps them: to a hundredth of a cent when an amount
 * isn't whole cents (holds and settlements often aren't)
 */
function dollars(value: number, exact = false): string {
  const digits = exact && !Math.abs(value).toFixed(4).endsWith('00') ? 4 : 2
  return `$${Math.abs(value).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`
}

function signed(value: number): string {
  if (Math.abs(value) < 0.00005) return dollars(0)
  return `${value > 0 ? '+' : '−'}${dollars(value, true)}`
}

/** The server's times are UTC and come without a zone */
function parseTime(iso: string): Date {
  return new Date(/(Z|[+-]\d\d:?\d\d)$/.test(iso) ? iso : `${iso}Z`)
}

function When({ at }: { at: string }) {
  const date = parseTime(at)
  if (Number.isNaN(date.getTime())) return null
  const sameYear = date.getFullYear() === new Date().getFullYear()
  const day = date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', ...(sameYear ? {} : { year: 'numeric' }) })
  const time = date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
  return (
    <time dateTime={date.toISOString()} title={date.toLocaleString([], { dateStyle: 'full', timeStyle: 'medium' })}>
      {day}, {time}
    </time>
  )
}

interface Props {
  /** Reload the first page when this changes (the balance, after a purchase) */
  refresh?: unknown
}

export function TransactionHistory({ refresh }: Props) {
  const [kind, setKind] = useState<TransactionKind>('all')
  const { transactions, total, addedUsd, usedUsd, loaded, loading, error, hasMore, loadMore, reload } = useTransactions(kind, refresh)

  return (
    <div className="txn">
      <div className="txn-bar">
        <div className="oz-chips" role="radiogroup" aria-label="Transactions shown">
          {KINDS.map((k) => (
            <button key={k.value} type="button" role="radio" aria-checked={kind === k.value} className="oz-chip" onClick={() => setKind(k.value)}>
              {k.label}
            </button>
          ))}
        </div>
        {loaded && (
          <div className="txn-totals">
            {kind !== 'usage' && (
              <span>
                <strong>{dollars(addedUsd)}</strong> added
              </span>
            )}
            {kind !== 'added' && (
              <span>
                <strong>{dollars(usedUsd)}</strong> used
              </span>
            )}
          </div>
        )}
      </div>

      {error && (
        <div className="oz-note oz-note--error txn-error" role="alert">
          <AlertCircle />
          <span>{error}</span>
          <button type="button" className="oz-link" onClick={reload}>
            Try again
          </button>
        </div>
      )}

      {!loaded && loading && (
        <div className="txn-loading">
          <Spinner large label="Loading transactions" />
        </div>
      )}

      {loaded && transactions.length === 0 && loading !== 'first' && !error && <EmptyState glyph="ledger">{EMPTY[kind]}</EmptyState>}

      {transactions.length > 0 && (
        <ol className={`txn-list${loading === 'first' ? ' is-stale' : ''}`} aria-busy={loading === 'first'}>
          {transactions.map((t) => (
            <li key={t.id} className="txn-row">
              <div className="txn-main">
                <span className="txn-reason">{t.description || source(t)}</span>
                <span className="txn-meta">
                  {source(t)} · <When at={t.created_at} />
                </span>
              </div>
              <span className={`txn-amount${t.amount_usd > 0 ? ' txn-amount--in' : ''}`}>{signed(t.amount_usd)}</span>
            </li>
          ))}
        </ol>
      )}

      {transactions.length > 0 && (
        <div className="txn-foot">
          <span className="oz-hint oz-num">
            {hasMore ? `${transactions.length.toLocaleString()} of ${total.toLocaleString()}` : `${total.toLocaleString()} transaction${total === 1 ? '' : 's'}`}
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
        .txn .txn-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 0.75rem 1.5rem;
          padding: 1.5rem 0;
          border-bottom: 1px solid var(--oz-rule);
        }
        .txn .txn-totals {
          display: flex;
          gap: 1.5rem;
          color: var(--oz-fg-dim);
          font-size: 0.875rem;
          font-variant-numeric: tabular-nums;
        }
        .txn .txn-totals strong {
          margin-right: 0.3rem;
          color: var(--oz-fg);
          font-size: 1.0625rem;
          font-weight: 500;
          letter-spacing: -0.02em;
        }
        .txn .txn-error {
          align-items: center;
          margin-top: 1.25rem;
        }
        .txn .txn-error svg {
          margin-top: 0;
        }
        .txn .txn-loading {
          display: flex;
          justify-content: center;
          padding: 3.5rem 0;
          color: var(--oz-fg-dim);
        }
        .txn .txn-list {
          margin: 0;
          padding: 0;
          list-style: none;
          transition: opacity 0.2s ease;
        }
        .txn .txn-list.is-stale {
          opacity: 0.45;
        }
        .txn .txn-row {
          display: grid;
          grid-template-columns: minmax(0, 1fr) auto;
          align-items: baseline;
          gap: 2rem;
          padding: 1rem 0;
          border-bottom: 1px solid var(--oz-rule);
        }
        .txn .txn-main {
          display: flex;
          flex-direction: column;
          gap: 0.2rem;
          min-width: 0;
        }
        .txn .txn-reason {
          font-size: 0.9375rem;
          line-height: 1.4;
          overflow-wrap: anywhere;
        }
        .txn .txn-meta {
          color: var(--oz-fg-dim);
          font-size: 0.85rem;
          font-variant-numeric: tabular-nums;
        }
        .txn .txn-amount {
          font-size: 1rem;
          font-weight: 500;
          letter-spacing: -0.01em;
          font-variant-numeric: tabular-nums;
          white-space: nowrap;
        }
        .txn .txn-amount--in {
          color: var(--oz-ok);
        }
        .txn .txn-foot {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 1rem;
          padding: 1.25rem 0;
        }
        @media (max-width: 800px) {
          .txn .txn-row { gap: 1rem; }
          .txn .txn-totals { gap: 1rem; }
        }
      `}</style>
    </div>
  )
}

export default TransactionHistory
