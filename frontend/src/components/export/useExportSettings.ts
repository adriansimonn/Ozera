/**
 * What every figure export dialog asks: the venue, which of its widths, the format, whether the
 * figure carries its title, and a custom size. The venue, width and format are remembered in
 * the browser, since a paper's figures all go to the same place.
 */

import { useCallback, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { apiClient } from '../../api/client'
import type { ExportConfig, ExportFormat, ExportPreset, PresetSpan } from '../../types/export'
import { DEFAULT_PRESET, EXPORT_FORMATS } from '../../types/export'

const STORAGE_KEY = 'ozera-figure-export'

interface Remembered {
  format?: ExportFormat
  preset?: string
  span?: string
}

function remembered(): Remembered {
  try {
    const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}') as Remembered
    return {
      format: EXPORT_FORMATS.some((f) => f.value === stored.format) ? stored.format : undefined,
      preset: typeof stored.preset === 'string' ? stored.preset : undefined,
      span: typeof stored.span === 'string' ? stored.span : undefined,
    }
  } catch {
    return {}
  }
}

function remember(next: Remembered): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...remembered(), ...next }))
  } catch {
    // Storage is blocked or full: the choice lasts as long as the dialog
  }
}

/** A custom size's field as a number, when it holds one. */
function custom(text: string): number | undefined {
  const value = Number(text)
  return text.trim() !== '' && Number.isFinite(value) && value > 0 ? value : undefined
}

export interface ExportSettings {
  presets: ExportPreset[]
  preset: ExportPreset
  setPreset: (key: string) => void
  span: PresetSpan
  setSpan: (key: string) => void
  format: ExportFormat
  setFormat: (format: ExportFormat) => void
  /** Whether the figure carries its title: the venue's habit until the user says otherwise */
  titled: boolean
  setTitled: (titled: boolean) => void
  width: string
  setWidth: (text: string) => void
  height: string
  setHeight: (text: string) => void
  dpi: string
  setDpi: (text: string) => void
  transparent: boolean
  setTransparent: (transparent: boolean) => void
  /** The figure's width in inches as it will be drawn */
  inches: number
  /** What the export request carries */
  config: ExportConfig
}

/**
 * The export settings of one dialog. The preset list is fetched once the dialog is open.
 */
export function useExportSettings(open: boolean): ExportSettings {
  const { data } = useQuery({
    queryKey: ['export-presets'],
    queryFn: () => apiClient.getExportPresets(),
    staleTime: Infinity,
    enabled: open,
  })
  const presets = data && data.length > 0 ? data : [DEFAULT_PRESET]

  const [format, setFormatState] = useState<ExportFormat>(() => remembered().format ?? 'png')
  const [presetKey, setPresetKey] = useState<string>(() => remembered().preset ?? DEFAULT_PRESET.key)
  const [spanKey, setSpanKey] = useState<string | undefined>(() => remembered().span)
  const [titledChoice, setTitledChoice] = useState<boolean | null>(null)
  const [width, setWidth] = useState('')
  const [height, setHeight] = useState('')
  const [dpi, setDpi] = useState('')
  const [transparent, setTransparent] = useState(false)

  const preset = presets.find((p) => p.key === presetKey) ?? presets[0]
  const span = preset.spans.find((s) => s.key === spanKey) ?? preset.spans[0]
  const titled = titledChoice ?? preset.titled

  const setFormat = useCallback((next: ExportFormat) => {
    setFormatState(next)
    remember({ format: next })
  }, [])
  const setPreset = useCallback((key: string) => {
    setPresetKey(key)
    setTitledChoice(null)
    remember({ preset: key })
  }, [])
  const setSpan = useCallback((key: string) => {
    setSpanKey(key)
    remember({ span: key })
  }, [])

  const config: ExportConfig = { preset: preset.key, span: span.key, format, show_title: titled }
  const customWidth = custom(width)
  const customHeight = custom(height)
  const customDpi = custom(dpi)
  if (customWidth != null) config.width = customWidth
  if (customHeight != null) config.height = customHeight
  if (customDpi != null) config.dpi = Math.round(customDpi)
  // TIFF is flattened: the journals that take it don't take an alpha channel
  if (transparent && format !== 'tiff') config.transparent = true

  return {
    presets,
    preset,
    setPreset,
    span,
    setSpan,
    format,
    setFormat,
    titled,
    setTitled: setTitledChoice,
    width,
    setWidth,
    height,
    setHeight,
    dpi,
    setDpi,
    transparent,
    setTransparent,
    inches: customWidth ?? span.inches,
    config,
  }
}
