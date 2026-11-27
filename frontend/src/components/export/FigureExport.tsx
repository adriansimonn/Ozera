/**
 * Export a chart as a figure: the page sends the chart's data and the backend draws it (PNG,
 * PDF, SVG or TIFF, sized and set for a venue). The dialog opens at the app's root, clear of the
 * typography of whatever holds the button.
 */

import { useState } from 'react'
import { createPortal } from 'react-dom'
import { Download, X } from 'lucide-react'
import { apiClient } from '../../api/client'
import type { DataFigureRequest } from '../../types/export'
import { downloadBlob } from '../../utils/svgExport'
import { Spinner } from '../common/Spinner'
import { ExportFields, ExportTitle } from './ExportFields'
import { useExportSettings } from './useExportSettings'

interface Props {
  /** The figure as shown now (its title can be changed in the dialog) */
  figure: () => DataFigureRequest
  filename: string
  label?: string
  disabled?: boolean
}

export function FigureExport({ figure, filename, label = 'Export figure', disabled = false }: Props) {
  const [open, setOpen] = useState(false)
  const [title, setTitle] = useState('')
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const settings = useExportSettings(open)

  const start = () => {
    setTitle(figure().title ?? '')
    setError(null)
    setOpen(true)
  }

  const run = async () => {
    setExporting(true)
    setError(null)
    try {
      const blob = await apiClient.exportDataFigure({ ...figure(), title, config: settings.config })
      downloadBlob(blob, `${filename.replace(/[^\w.-]+/g, '_')}.${settings.format}`)
      setOpen(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed')
    } finally {
      setExporting(false)
    }
  }

  const root = typeof document !== 'undefined' ? (document.querySelector('.oz-app') ?? document.body) : null

  return (
    <>
      <button type="button" className="oz-export-btn" title={label} aria-label={label} onClick={start} disabled={disabled}>
        <Download />
      </button>
      {open &&
        root &&
        createPortal(
          <div className="oz-overlay" onClick={() => setOpen(false)}>
            <div className="oz-modal oz-export" role="dialog" aria-modal="true" aria-label={label} onClick={(e) => e.stopPropagation()}>
              <button type="button" onClick={() => setOpen(false)} className="oz-icon-btn oz-modal__close" aria-label="Close">
                <X />
              </button>
              <h2 className="oz-modal__title">Export figure</h2>
              <div className="oz-export__fields">
                <ExportFields settings={settings} />
                <ExportTitle settings={settings} title={title} onTitle={setTitle} />
                {error && (
                  <div className="oz-note oz-note--error" role="alert">
                    <span>{error}</span>
                  </div>
                )}
              </div>
              <div className="oz-modal__actions">
                <button type="button" onClick={() => setOpen(false)} className="oz-btn oz-btn--ghost">
                  Cancel
                </button>
                <button type="button" onClick={run} disabled={exporting} className={`oz-btn${exporting ? '' : ' oz-btn--arrow'}`}>
                  {exporting && <Spinner />}
                  {exporting ? 'Exporting…' : `Export ${settings.format.toUpperCase()}`}
                </button>
              </div>
            </div>
          </div>,
          root,
        )}
    </>
  )
}
