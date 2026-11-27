/**
 * The fields every figure export dialog shares: format, venue, width, and (folded away) a
 * custom size. Under the width, one line says how the figure will be set.
 */

import { useState } from 'react'
import { Dropdown } from '../common/Dropdown'
import type { ExportPreset } from '../../types/export'
import { EXPORT_FORMATS } from '../../types/export'
import type { ExportSettings } from './useExportSettings'

/** A width as a person reads it: inches, or millimeters where the venue counts in them (journals). */
function widthText(inches: number, metric = false): string {
  if (metric) return `${Math.round(inches * 25.4)} mm`
  return `${inches.toFixed(2).replace(/\.?0+$/, '')} in`
}

function groups(presets: ExportPreset[]): { label: string; options: { value: string; label: string }[] }[] {
  const out: { label: string; options: { value: string; label: string }[] }[] = []
  for (const preset of presets) {
    const group = out.find((g) => g.label === preset.group)
    const option = { value: preset.key, label: preset.name }
    if (group) group.options.push(option)
    else out.push({ label: preset.group, options: [option] })
  }
  return out
}

export function ExportFields({ settings }: { settings: ExportSettings }) {
  const [advanced, setAdvanced] = useState(false)
  const { preset, span, format } = settings
  const dpi = settings.config.dpi ?? preset.dpi
  const metric = preset.group === 'Journals'
  const facts = [`${preset.font} ${preset.label_size} pt`, `${widthText(settings.inches, metric)} wide`]
  // A vector file has no resolution of its own; a raster one is drawn at the venue's
  if (format === 'png' || format === 'tiff') facts.push(`${dpi} DPI`)
  if (!preset.titled) facts.push('caption carries the title')

  return (
    <>
      <div>
        <label className="oz-label">Output format</label>
        <div className="oz-chips" role="radiogroup" aria-label="Output format">
          {EXPORT_FORMATS.map((f) => (
            <button
              key={f.value}
              type="button"
              role="radio"
              aria-checked={format === f.value}
              title={f.title}
              onClick={() => settings.setFormat(f.value)}
              className="oz-chip"
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      <div>
        <label className="oz-label">Venue</label>
        <Dropdown value={preset.key} onChange={settings.setPreset} groups={groups(settings.presets)} />
      </div>

      <div>
        <label className="oz-label">Width</label>
        <div className="oz-chips" role="radiogroup" aria-label="Figure width">
          {preset.spans.map((s) => (
            <button
              key={s.key}
              type="button"
              role="radio"
              aria-checked={span.key === s.key}
              onClick={() => settings.setSpan(s.key)}
              className="oz-chip"
            >
              {s.label} · {widthText(s.inches, metric)}
            </button>
          ))}
        </div>
        <p className="oz-hint oz-export-facts" title={`From ${preset.source}`}>
          {facts.join(' · ')}
        </p>
        {preset.note && <p className="oz-hint oz-export-facts">{preset.note}</p>}
      </div>

      <button type="button" onClick={() => setAdvanced(!advanced)} className="oz-link oz-export-more" aria-expanded={advanced}>
        {advanced ? 'Hide' : 'Show'} custom size
      </button>
      {advanced && (
        <div className="oz-export-custom">
          <div className="oz-export-custom__sizes">
            <div>
              <label className="oz-label">Width (in)</label>
              <input
                type="number"
                min={1}
                max={48}
                step="0.25"
                value={settings.width}
                onChange={(e) => settings.setWidth(e.target.value)}
                placeholder={widthText(span.inches).replace(' in', '')}
                className="oz-input oz-input--number"
              />
            </div>
            <div>
              <label className="oz-label">Height (in)</label>
              <input
                type="number"
                min={1}
                max={48}
                step="0.25"
                value={settings.height}
                onChange={(e) => settings.setHeight(e.target.value)}
                placeholder="Auto"
                className="oz-input oz-input--number"
              />
            </div>
            <div>
              <label className="oz-label">DPI</label>
              <input
                type="number"
                min={72}
                max={1200}
                step="50"
                value={settings.dpi}
                onChange={(e) => settings.setDpi(e.target.value)}
                placeholder={String(preset.dpi)}
                className="oz-input oz-input--number"
              />
            </div>
          </div>
          <label className="oz-export-check">
            <input
              type="checkbox"
              checked={settings.transparent && format !== 'tiff'}
              disabled={format === 'tiff'}
              onChange={(e) => settings.setTransparent(e.target.checked)}
            />
            Transparent background
          </label>
        </div>
      )}
    </>
  )
}

/** The title field: what the figure is called, and whether it's drawn in the figure. */
export function ExportTitle({
  settings,
  title,
  onTitle,
  placeholder,
}: {
  settings: ExportSettings
  title: string
  onTitle: (title: string) => void
  placeholder?: string
}) {
  return (
    <div>
      <div className="oz-export-title">
        <label className="oz-label">Title</label>
        <label className="oz-export-check" title="Papers leave the title to the caption">
          <input type="checkbox" checked={settings.titled} onChange={(e) => settings.setTitled(e.target.checked)} />
          In the figure
        </label>
      </div>
      <input
        type="text"
        value={title}
        onChange={(e) => onTitle(e.target.value)}
        placeholder={placeholder}
        disabled={!settings.titled}
        className="oz-input"
        maxLength={200}
      />
    </div>
  )
}
