/**
 * Dialog for exporting a stored generation's views as figures: attention (one head, or all of a
 * layer's), the logit lens, and logit attribution. It opens at the app's root, clear of the
 * typography of whatever holds its button.
 */

import { useState, useEffect } from 'react'
import { createPortal } from 'react-dom'
import { X } from 'lucide-react'
import { Dropdown } from '../common/Dropdown'
import { apiClient } from '../../api/client'
import { downloadBlob } from '../../utils/svgExport'
import type {
  AttentionHeatmapExportRequest,
  LogitAttributionExportRequest,
  LogitLensExportRequest,
  MultiHeadHeatmapExportRequest,
} from '../../types/export'
import { COLORMAP_OPTIONS } from '../../types/export'
import type { ExportType } from './ExportButton'
import { Spinner } from '../common/Spinner'
import { ExportFields, ExportTitle } from './ExportFields'
import { useExportSettings } from './useExportSettings'

interface ExportModalProps {
  isOpen: boolean
  onClose: () => void
  exportType: ExportType
  activationId: string
  layer?: number
  head?: number
  initialTokenLabels?: 'text' | 'number'
  /** Logit lens: what the view's cells are colored by */
  initialColorBy?: 'target' | 'final'
  /** Logit lens and attribution: the selected position, and how many the sequence has */
  position?: number
  positions?: number
}

// A lens figure wider than this many positions doesn't fit its tokens in the cells
const LENS_WINDOW = 24

const TITLES: Record<ExportType, string> = {
  'attention-heatmap': 'Export attention',
  'multi-head-heatmap': 'Export attention',
  'logit-lens': 'Export logit lens',
  'logit-attribution': 'Export logit attribution',
}

export function ExportModal({
  isOpen,
  onClose,
  exportType,
  activationId,
  layer = 0,
  head = 0,
  initialTokenLabels,
  initialColorBy,
  position = 0,
  positions,
}: ExportModalProps) {
  const settings = useExportSettings(isOpen)
  const attention = exportType === 'attention-heatmap' || exportType === 'multi-head-heatmap'

  // Attention: this head, or every head of the layer as a grid
  const [allHeads, setAllHeads] = useState(exportType === 'multi-head-heatmap')
  const [cols, setCols] = useState(4)
  const [colormap, setColormap] = useState('inferno')
  const [showColorbar, setShowColorbar] = useState(true)
  const [tokenLabels, setTokenLabels] = useState<'text' | 'number'>('text')
  const [customTitle, setCustomTitle] = useState('')

  // Logit lens specific: what colors the cells, and the positions shown (first to last)
  const [colorBy, setColorBy] = useState<'target' | 'final'>('target')
  const [showTokens, setShowTokens] = useState(true)
  const [firstPosition, setFirstPosition] = useState('0')
  const [lastPosition, setLastPosition] = useState('0')

  // Logit attribution specific
  const [attributionPosition, setAttributionPosition] = useState('0')

  const [isExporting, setIsExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (isOpen) {
      setError(null)
      if (initialTokenLabels) {
        setTokenLabels(initialTokenLabels)
      }
      if (initialColorBy) setColorBy(initialColorBy)
      // The window of positions ending at the selected one, or the whole sequence if it's short
      const count = positions ?? position + 1
      const end = count <= LENS_WINDOW ? count - 1 : Math.min(count - 1, Math.max(position, LENS_WINDOW - 1))
      setLastPosition(String(end))
      setFirstPosition(String(count <= LENS_WINDOW ? 0 : Math.max(0, end - LENS_WINDOW + 1)))
      setAttributionPosition(String(position))
    }
  }, [isOpen, initialTokenLabels, initialColorBy, position, positions])

  if (!isOpen) return null

  const handleExport = async () => {
    setIsExporting(true)
    setError(null)

    try {
      let blob: Blob
      let filename: string

      const config = settings.config
      const format = settings.format

      if (attention && allHeads) {
        const request: MultiHeadHeatmapExportRequest = {
          activation_id: activationId,
          layer,
          config,
          colormap,
          cols,
          token_labels: tokenLabels,
        }
        if (customTitle) request.title = customTitle

        blob = await apiClient.exportMultiHeadHeatmap(request)
        filename = `attention_L${layer}_heads.${format}`
      } else if (attention) {
        const request: AttentionHeatmapExportRequest = {
          activation_id: activationId,
          layer,
          head,
          config,
          colormap,
          show_colorbar: showColorbar,
          token_labels: tokenLabels,
        }
        if (customTitle) request.title = customTitle

        blob = await apiClient.exportAttentionHeatmap(request)
        filename = `attention_L${layer}_H${head}.${format}`
      } else if (exportType === 'logit-lens') {
        const last = (positions ?? Infinity) - 1
        const start = Math.max(0, Math.min(last, parseInt(firstPosition) || 0))
        const end = Math.max(start, Math.min(last, parseInt(lastPosition) || 0))
        const request: LogitLensExportRequest = {
          activation_id: activationId,
          color_by: colorBy,
          start,
          end: end + 1,
          config,
          colormap,
          show_colorbar: showColorbar,
          show_tokens: showTokens,
          token_labels: tokenLabels,
        }
        if (customTitle) request.title = customTitle

        blob = await apiClient.exportLogitLens(request)
        filename = `logit_lens_${start}-${end}.${format}`
      } else {
        const at = Math.max(0, Math.min((positions ?? Infinity) - 1, parseInt(attributionPosition) || 0))
        const request: LogitAttributionExportRequest = {
          activation_id: activationId,
          position: at,
          config,
        }
        if (customTitle) request.title = customTitle

        blob = await apiClient.exportLogitAttribution(request)
        filename = `logit_attribution_${at}.${format}`
      }

      downloadBlob(blob, filename)
      onClose()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed')
    } finally {
      setIsExporting(false)
    }
  }

  const titlePlaceholder =
    exportType === 'logit-lens'
      ? 'Logit lens'
      : exportType === 'logit-attribution'
        ? 'Logit attribution'
        : allHeads
          ? `Layer ${layer} attention heads`
          : `Layer ${layer}, head ${head}`

  const root = typeof document !== 'undefined' ? (document.querySelector('.oz-app') ?? document.body) : null
  if (!root) return null

  return createPortal(
    <div className="oz-overlay" onClick={onClose}>
      <div className="oz-modal oz-export" role="dialog" aria-modal="true" aria-label={TITLES[exportType]} onClick={(e) => e.stopPropagation()}>
        <button type="button" onClick={onClose} className="oz-icon-btn oz-modal__close" aria-label="Close">
          <X />
        </button>
        <h2 className="oz-modal__title">{TITLES[exportType]}</h2>

        <div className="oz-export__fields">
          {attention && (
            <div>
              <label className="oz-label">Heads</label>
              <div className="oz-chips" role="radiogroup" aria-label="Heads">
                <button type="button" role="radio" aria-checked={!allHeads} onClick={() => setAllHeads(false)} className="oz-chip">
                  Head {head}
                </button>
                <button type="button" role="radio" aria-checked={allHeads} onClick={() => setAllHeads(true)} className="oz-chip">
                  All of layer {layer}
                </button>
              </div>
            </div>
          )}

          <ExportFields settings={settings} />

          {(attention || exportType === 'logit-lens') && (
            <div>
              <label className="oz-label">Colormap</label>
              <Dropdown
                value={colormap}
                onChange={(v) => setColormap(v)}
                options={COLORMAP_OPTIONS.map((opt) => ({ value: opt.value, label: opt.label }))}
              />
            </div>
          )}

          {exportType === 'logit-lens' && (
            <>
              <div>
                <label className="oz-label">Color by</label>
                <Dropdown
                  value={colorBy}
                  onChange={(v) => setColorBy(v as 'target' | 'final')}
                  options={[
                    { value: 'target', label: 'Next token' },
                    { value: 'final', label: 'Final prediction' },
                  ]}
                />
              </div>
              <div className="oz-export-pair">
                <div>
                  <label className="oz-label">First token</label>
                  <input
                    type="number"
                    min={0}
                    max={positions != null ? positions - 1 : undefined}
                    value={firstPosition}
                    onChange={(e) => setFirstPosition(e.target.value)}
                    className="oz-input oz-input--number"
                  />
                </div>
                <div>
                  <label className="oz-label">Last token</label>
                  <input
                    type="number"
                    min={0}
                    max={positions != null ? positions - 1 : undefined}
                    value={lastPosition}
                    onChange={(e) => setLastPosition(e.target.value)}
                    className="oz-input oz-input--number"
                  />
                </div>
              </div>
              <label className="oz-export-check" title="Written when the cells are wide enough for them">
                <input type="checkbox" checked={showTokens} onChange={(e) => setShowTokens(e.target.checked)} />
                Top tokens in cells
              </label>
            </>
          )}

          {(attention || exportType === 'logit-lens') && (
            <div>
              <label className="oz-label">Labels</label>
              <Dropdown
                value={tokenLabels}
                onChange={(v) => setTokenLabels(v as 'text' | 'number')}
                options={[
                  { value: 'text', label: 'Token text' },
                  { value: 'number', label: attention && allHeads ? 'None' : 'Token number' },
                ]}
              />
            </div>
          )}

          {(exportType === 'logit-lens' || (attention && !allHeads)) && (
            <label className="oz-export-check">
              <input type="checkbox" checked={showColorbar} onChange={(e) => setShowColorbar(e.target.checked)} />
              Show colorbar
            </label>
          )}

          {attention && allHeads && (
            <div>
              <label className="oz-label">Columns: {cols}</label>
              <input type="range" min="2" max="8" value={cols} onChange={(e) => setCols(parseInt(e.target.value))} className="w-full" />
            </div>
          )}

          {exportType === 'logit-attribution' && (
            <div>
              <label className="oz-label">Token</label>
              <input
                type="number"
                min={0}
                max={positions != null ? positions - 1 : undefined}
                value={attributionPosition}
                onChange={(e) => setAttributionPosition(e.target.value)}
                className="oz-input oz-input--number"
              />
            </div>
          )}

          <ExportTitle settings={settings} title={customTitle} onTitle={setCustomTitle} placeholder={titlePlaceholder} />

          {error && (
            <div className="oz-note oz-note--error" role="alert">
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="oz-modal__actions">
          <button type="button" onClick={onClose} className="oz-btn oz-btn--ghost">
            Cancel
          </button>
          <button type="button" onClick={handleExport} disabled={isExporting} className={`oz-btn${isExporting ? '' : ' oz-btn--arrow'}`}>
            {isExporting && <Spinner />}
            {isExporting ? 'Exporting…' : `Export ${settings.format.toUpperCase()}`}
          </button>
        </div>
      </div>
    </div>,
    root,
  )
}
