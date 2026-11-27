/**
 * Type definitions for paper-ready figure export.
 */

export type ExportFormat = 'png' | 'pdf' | 'svg' | 'tiff'

export const EXPORT_FORMATS: { value: ExportFormat; label: string; title: string }[] = [
  { value: 'png', label: 'PNG', title: 'Raster, for slides and the web' },
  { value: 'pdf', label: 'PDF', title: 'Vector with embedded fonts, for LaTeX' },
  { value: 'svg', label: 'SVG', title: 'Vector with editable text, for a vector editor' },
  { value: 'tiff', label: 'TIFF', title: 'Flattened RGB with LZW, for journals that ask for it' },
]

/** A venue preset's key (GET /export/presets lists them). */
export type PresetName = string

/** One of a preset's figure widths. */
export interface PresetSpan {
  key: string
  label: string
  inches: number
}

/** A venue preset: the widths a figure takes there and how its type is set. */
export interface ExportPreset {
  key: PresetName
  name: string
  group: string
  spans: PresetSpan[]
  max_height: number
  font: string
  label_size: number
  tick_size: number
  dpi: number
  /** Whether a figure carries its title there (a paper's caption does that) */
  titled: boolean
  /** The style file or guide the numbers were read from */
  source: string
  /** A rule of the venue's worth a line */
  note: string
}

/** What the dialog offers until the list arrives (and if it can't). */
export const DEFAULT_PRESET: ExportPreset = {
  key: 'default',
  name: 'Default',
  group: 'General',
  spans: [
    { key: 'full', label: 'Full', inches: 6.5 },
    { key: 'half', label: 'Half', inches: 3.2 },
  ],
  max_height: 8,
  font: 'DejaVu Sans',
  label_size: 10,
  tick_size: 9,
  dpi: 200,
  titled: true,
  source: 'Ozera',
  note: '',
}

/**
 * Common export configuration.
 */
export interface ExportConfig {
  preset?: PresetName
  /** Which of the preset's widths (its first unless given) */
  span?: string
  format?: ExportFormat
  /** Custom size in inches, and resolution */
  width?: number
  height?: number
  dpi?: number
  transparent?: boolean
  /** Draw the title in the figure (the preset's habit unless given) */
  show_title?: boolean
}

/**
 * Request to export attention heatmap.
 */
export interface AttentionHeatmapExportRequest {
  activation_id: string
  layer: number
  head: number
  config?: ExportConfig
  colormap?: string
  title?: string
  show_colorbar?: boolean
  token_labels?: 'text' | 'number'
}

/**
 * Request to export multi-head attention heatmap.
 */
export interface MultiHeadHeatmapExportRequest {
  activation_id: string
  layer: number
  heads?: number[]
  config?: ExportConfig
  colormap?: string
  title?: string
  cols?: number
  token_labels?: 'text' | 'number'
}

/**
 * Request to export a generation's logit lens.
 */
export interface LogitLensExportRequest {
  activation_id: string
  /** Color by the next token's probability (target) or the final prediction's */
  color_by?: 'target' | 'final'
  /** First position shown, and one past the last */
  start?: number
  end?: number
  config?: ExportConfig
  colormap?: string
  title?: string
  show_colorbar?: boolean
  show_tokens?: boolean
  token_labels?: 'text' | 'number'
}

/**
 * Request to export one position's logit attribution.
 */
export interface LogitAttributionExportRequest {
  activation_id: string
  position: number
  config?: ExportConfig
  title?: string
}

/** A value drawn as a line across a chart: at that y, or with axis 'x' at that x. */
export interface FigureReference {
  label?: string
  value: number
  axis?: 'x' | 'y'
}

/** A line of a line chart. */
export interface FigureSeries {
  label: string
  /** null leaves a gap */
  values: (number | null)[]
  /** solid: a series of its own; faint: a part of the last solid one, in its color; dashed: a gray reference */
  style?: 'solid' | 'faint' | 'dashed'
  /** Which color and marker, 0 to 7 (the next unless given, so two lines can share one) */
  slot?: number
  /** The same thing measured another way: dashed or dotted, with open markers */
  dash?: 'dashed' | 'dotted'
  /** A band around the line: its edges, or how far it reaches either side */
  lower?: (number | null)[]
  upper?: (number | null)[]
  errors?: (number | null)[]
}

/** A scatter's points of one kind. */
export interface FigureGroup {
  label?: string
  x: number[]
  y: number[]
  /** A third coordinate: the figure is drawn in space */
  z?: number[]
  /** Each y's standard error */
  errors?: number[]
  /** A name written by each point (drawn for up to 60 points) */
  labels?: string[]
  /** A number per point, shown as its color */
  values?: number[]
  /** Which color and marker, 0 to 7 (the next unless given, so two groups can share one) */
  slot?: number
  /** Rings rather than dots */
  hollow?: boolean
  /** Small and pale: the examples behind their means */
  faint?: boolean
  /** Gray: a control or a background set */
  muted?: boolean
  /** false draws no markers: a curve */
  points?: boolean
  /** Join the points in order, and back to the first when closed */
  connect?: boolean
  closed?: boolean
  dash?: 'dashed' | 'dotted'
}

/** A bar of a bar chart. */
export interface FigureBar {
  label: string
  value: number
  error?: number | null
  /** Values drawn as ticks over the bar (each random set's, say) */
  marks?: number[]
  /** Bars sharing a label stand side by side, one per series, each series a color */
  series?: string
  /** Gray: a control */
  muted?: boolean
}

/** A text's tokens and the value each is colored by. */
export interface FigureText {
  label?: string
  tokens: string[]
  /** null leaves a token bare */
  values: (number | null)[]
  /** Indices of tokens drawn with an outline */
  marked?: number[]
}

/** A chart's data, for a figure drawn by the backend (POST /export/figure). */
export interface DataFigureRequest {
  kind: 'heatmap' | 'scatter' | 'bars' | 'graph' | 'lines' | 'histogram' | 'tokens'
  config?: ExportConfig
  title?: string
  x_label?: string
  y_label?: string
  /** What a color means: the colorbar's title */
  value_label?: string

  /** heatmap: rows of cells (null leaves one gray), with a label per row and column */
  values?: (number | null)[][]
  row_labels?: string[]
  /** heatmap: a label per column; lines: a label per point along x ('' leaves one out) */
  column_labels?: string[]
  /** heatmap, tokens: color around the center (the default for a heatmap) rather than from low to high */
  diverging?: boolean
  /** heatmap, tokens, scatter values: a Matplotlib colormap (RdBu_r when diverging, else viridis; Oranges for tokens) */
  colormap?: string
  /** heatmap, tokens, scatter values: the color scale's ends (the data's unless given) */
  vmin?: number
  vmax?: number
  /** scatter: draw the scale of the points' values (on unless given; off when the points are named instead) */
  show_colorbar?: boolean
  /** heatmap: what a diverging scale turns about (0; or chance for a score) */
  center?: number
  /** heatmap: a line written in each cell when the cells are large enough, or each cell's value */
  annotations?: string[][]
  /** heatmap, bars: write each value */
  show_values?: boolean
  /** heatmap: square cells (a matrix over the same things both ways) */
  square?: boolean
  /** heatmap: [row, column] cells drawn with an outline */
  outlined?: number[][]
  /** heatmap: columns marked above the grid */
  marked_columns?: number[]

  /** scatter: one unnamed set of points against the line where x equals y (estimates against exact effects) */
  x?: number[]
  y?: number[]
  errors?: number[]
  /** scatter: a line written in the corner */
  note?: string
  /** scatter: points in groups, each a color and a marker */
  groups?: FigureGroup[]
  /** scatter: draw the line where x equals y (on only for the unnamed set, unless given) */
  identity?: boolean
  /** scatter: draw the axes through zero */
  zero_lines?: boolean
  /** scatter: a unit is as long along x as along y (a projection) */
  equal?: boolean
  /** scatter: [x1, y1, x2, y2] gray lines between points */
  segments?: number[][]
  /** scatter in space: the third axis's title, and the view in degrees */
  z_label?: string
  elev?: number
  azim?: number

  /** bars */
  bars?: FigureBar[]
  baseline?: number
  baseline_label?: string
  /** bars: run left to right, the first at the top (x_label then titles the values, y_label the bars) */
  horizontal?: boolean

  /** lines: each line over the same points */
  series?: FigureSeries[]
  /** lines: the points' positions along x (0, 1, 2… unless given) */
  x_values?: number[]
  /** lines, histogram: lines at a y or an x; heatmap: lines before a row or a column */
  references?: FigureReference[]
  log_x?: boolean
  log_y?: boolean
  /** lines, bars: the value axis's ends (the data's unless given) */
  y_min?: number
  y_max?: number

  /** histogram: the bins' edges (one more than there are bins) and each set's counts */
  edges?: number[]
  histograms?: { label?: string; counts: number[] }[]

  /** tokens: texts set as running tokens, each on a ground colored by its value */
  texts?: FigureText[]

  /** graph: an attribution graph's nodes by layer and position, and its edges as [source, target, weight, share] */
  graph?: {
    tokens: string[]
    num_layers: number
    target: string
    nodes: { kind: string; layer: number | null; position: number; influence: number; support?: number; pinned?: boolean }[]
    edges: number[][]
  }
}

/**
 * Single export item for batch export.
 */
export interface BatchExportItem {
  type: 'attention-heatmap'
  activation_id: string
  layer?: number
  head?: number
  config?: ExportConfig
  colormap?: string
  title?: string
}

/**
 * Request for batch export.
 */
export interface BatchExportRequest {
  exports: BatchExportItem[]
}

/**
 * Colormap options for heatmaps.
 */
export const COLORMAP_OPTIONS = [
  { value: 'inferno', label: 'Inferno' },
  { value: 'viridis', label: 'Viridis' },
  { value: 'plasma', label: 'Plasma' },
  { value: 'magma', label: 'Magma' },
  { value: 'cividis', label: 'Cividis' },
  { value: 'Blues', label: 'Blues' },
  { value: 'Reds', label: 'Reds' },
  { value: 'Greys', label: 'Grays' },
] as const
