/**
 * Panel for batch exporting multiple figures as a ZIP archive.
 */

import { useState } from 'react'
import { Download,  Plus, Trash2, Package } from 'lucide-react'
import { apiClient } from '../../api/client'
import { downloadBlob } from '../../utils/svgExport'
import type { ExportFormat, BatchExportItem } from '../../types/export'
import { COLORMAP_OPTIONS, EXPORT_FORMATS } from '../../types/export'
import { Spinner } from '../common/Spinner'
import { useExportSettings } from './useExportSettings'

interface BatchExportPanelProps {
  activationId: string
  numLayers: number
  numHeads: number
  className?: string
}

export function BatchExportPanel({
  activationId,
  numLayers,
  numHeads,
  className = '',
}: BatchExportPanelProps) {
  const [items, setItems] = useState<BatchExportItem[]>([])
  const settings = useExportSettings(true)
  const preset = settings.preset.key
  const format = settings.format
  const [isExporting, setIsExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const addHeatmapItem = () => {
    setItems([
      ...items,
      {
        type: 'attention-heatmap',
        activation_id: activationId,
        layer: 0,
        head: 0,
        config: { preset, format },
        colormap: 'inferno',
      },
    ])
  }

  const addAllHeads = (layer: number) => {
    const newItems: BatchExportItem[] = []
    for (let h = 0; h < numHeads; h++) {
      newItems.push({
        type: 'attention-heatmap',
        activation_id: activationId,
        layer,
        head: h,
        config: { preset, format },
        colormap: 'inferno',
      })
    }
    setItems([...items, ...newItems])
  }

  const removeItem = (index: number) => {
    setItems(items.filter((_, i) => i !== index))
  }

  const updateItem = (index: number, updates: Partial<BatchExportItem>) => {
    setItems(items.map((item, i) => (i === index ? { ...item, ...updates } : item)))
  }

  const clearAll = () => {
    setItems([])
    setError(null)
  }

  const handleExport = async () => {
    if (items.length === 0) {
      setError('Add at least one item to export')
      return
    }

    setIsExporting(true)
    setError(null)

    try {
      // Update all items with current preset and format
      const exportItems = items.map((item) => ({
        ...item,
        config: { ...item.config, preset, format },
      }))

      const blob = await apiClient.exportBatch({ exports: exportItems })
      downloadBlob(blob, `figures_export.zip`)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed')
    } finally {
      setIsExporting(false)
    }
  }

  return (
    <div className={`bg-transparent border border-rule ${className}`}>
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-rule">
        <div className="flex items-center gap-2">
          <Package className="w-5 h-5 text-fg" />
          <h3 className="text-sm font-medium text-fg tracking-tight">Batch Export</h3>
          {items.length > 0 && (
            <span className="px-2 py-0.5 bg-fill-strong text-fg text-[0.82rem] border border-rule">
              {items.length} items
            </span>
          )}
        </div>
        {items.length > 0 && (
          <button
            onClick={clearAll}
            className="text-[0.82rem] text-fg hover:text-danger transition-colors"
          >
            Clear all
          </button>
        )}
      </div>

      {/* Global settings */}
      <div className="px-4 py-3 border-b border-rule space-y-3">
        <div className="flex gap-4">
          <div className="flex-1">
            <label className="block text-[0.82rem] text-fg mb-1">Preset</label>
            <select
              value={preset}
              onChange={(e) => settings.setPreset(e.target.value)}
              className="w-full px-3 py-2 bg-transparent border border-rule text-sm text-fg focus:border-fg focus:outline-none transition-colors"
            >
              {settings.presets.map((venue) => (
                <option key={venue.key} value={venue.key}>
                  {venue.name}
                </option>
              ))}
            </select>
          </div>
          <div className="flex-1">
            <label className="block text-[0.82rem] text-fg mb-1">Format</label>
            <select
              value={format}
              onChange={(e) => settings.setFormat(e.target.value as ExportFormat)}
              className="w-full px-3 py-2 bg-transparent border border-rule text-sm text-fg focus:border-fg focus:outline-none transition-colors"
            >
              {EXPORT_FORMATS.map((f) => (
                <option key={f.value} value={f.value}>
                  {f.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Quick add buttons */}
      <div className="px-4 py-3 border-b border-rule">
        <div className="flex flex-wrap gap-2">
          <button
            onClick={addHeatmapItem}
            className="flex items-center gap-1.5 px-2 py-1 text-[0.82rem]
 bg-fill text-fg hover:text-mark hover:bg-fill-strong
 border border-rule hover:border-fg transition-all"
          >
            <Plus className="w-3 h-3" />
            Add Heatmap
          </button>
          <div className="h-6 w-px bg-fill-strong" />
          <select
            onChange={(e) => {
              if (e.target.value) {
                addAllHeads(parseInt(e.target.value))
                e.target.value = ''
              }
            }}
            className="px-2 py-1 text-[0.82rem] bg-transparent text-fg border border-rule focus:outline-none focus:border-fg"
            defaultValue=""
          >
            <option value="" disabled>
              Add all heads for layer...
            </option>
            {Array.from({ length: numLayers }, (_, i) => (
              <option key={i} value={i}>
                Layer {i}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Items list */}
      <div className="max-h-64 overflow-y-auto">
        {items.length === 0 ? (
          <div className="px-4 py-8 text-center text-fg text-sm">
            No items added yet. Use the buttons above to add figures to export.
          </div>
        ) : (
          <div className="divide-y divide-rule">
            {items.map((item, index) => (
              <div key={index} className="px-4 py-2 flex items-center gap-3">
                <span className="text-[0.82rem] text-fg w-6">{index + 1}.</span>

                <span className="text-[0.82rem] text-fg bg-fill-strong px-2 py-0.5 border border-rule">
                  Heatmap
                </span>
                <select
                  value={item.layer}
                  onChange={(e) => updateItem(index, { layer: parseInt(e.target.value) })}
                  className="px-2 py-1 text-[0.82rem] bg-transparent text-fg border border-rule focus:outline-none"
                >
                  {Array.from({ length: numLayers }, (_, i) => (
                    <option key={i} value={i}>
                      L{i}
                    </option>
                  ))}
                </select>
                <select
                  value={item.head}
                  onChange={(e) => updateItem(index, { head: parseInt(e.target.value) })}
                  className="px-2 py-1 text-[0.82rem] bg-transparent text-fg border border-rule focus:outline-none"
                >
                  {Array.from({ length: numHeads }, (_, i) => (
                    <option key={i} value={i}>
                      H{i}
                    </option>
                  ))}
                </select>
                <select
                  value={item.colormap || 'inferno'}
                  onChange={(e) => updateItem(index, { colormap: e.target.value })}
                  className="px-2 py-1 text-[0.82rem] bg-transparent text-fg border border-rule focus:outline-none"
                >
                  {COLORMAP_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>

                <div className="flex-1" />

                <button
                  onClick={() => removeItem(index)}
                  className="p-1 text-fg hover:text-danger transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Error */}
      {error && (
        <div className="px-4 py-2 text-sm text-danger bg-transparent border-t border-danger">
          {error}
        </div>
      )}

      {/* Export button */}
      <div className="px-4 py-3 border-t border-rule">
        <button
          onClick={handleExport}
          disabled={isExporting || items.length === 0}
          className="w-full flex items-center justify-center gap-2 px-4 py-2
 text-sm font-medium bg-fill-strong hover:bg-fill-strong disabled:cursor-not-allowed text-fg border border-rule hover:border-fg transition-all"
        >
          {isExporting ? (
            <>
              <Spinner />
              Exporting {items.length} figures...
            </>
          ) : (
            <>
              <Download className="w-4 h-4" />
              Export as ZIP ({items.length} figures)
            </>
          )}
        </button>
      </div>
    </div>
  )
}
