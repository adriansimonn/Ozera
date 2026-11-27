/**
 * The Geometry Lab's charts as figures: each builder turns what a chart shows now into a
 * DataFigureRequest (plain values and labels) for the backend to draw at a venue's sizes. They
 * read the data the charts draw, and a missing part leaves an empty figure rather than throwing.
 */

import type { DataFigureRequest, FigureGroup, FigureReference, FigureSeries } from '../../types/export'
import type { AtlasCommunity, AtlasContext, AtlasSummary, CompareResult, GeometryRun, PerPosition, RunConcept, SaeShapeFit, SteerResult } from '../../types/geometry'
import { closedPath, layerName, planeExtent, positionLabel, type SceneView } from './geometryUtils'

// Values named on a plane (every nth beyond this many), and the most points the backend names in a group
const NAMED_VALUES = 24
const NAMED_PER_GROUP = 60
// The backend's color slots
const SLOTS = 8
const MAX_TEXTS = 24
const MAX_TOKENS = 4000

/** A filename's parts in kebab case. */
export function figureName(...parts: (string | number | null | undefined)[]): string {
  return parts
    .map((part) => String(part ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, ''))
    .filter(Boolean)
    .join('-')
}

function finite(v: number | null | undefined): v is number {
  return v != null && Number.isFinite(v)
}

function cell(v: number | null | undefined): number | null {
  return finite(v) ? v : null
}

function percent(v: number | null | undefined): string {
  return finite(v) ? `${Math.round(v * 100)}%` : '–'
}

/** "at layer 5", "at the embeddings" */
export function atLayer(position: number): string {
  return position === 0 ? 'at the embeddings' : `at ${layerName(position).toLowerCase()}`
}

/** A component's axis title with its share of the variance: PC1 (23.4%). */
export function pcLabel(explained: number[] | null | undefined, i: number): string {
  const share = explained?.[i]
  return finite(share) ? `PC${i + 1} (${(share * 100).toFixed(1)}%)` : `PC${i + 1}`
}

// Points

interface Mark {
  at: (number | null | undefined)[]
  value?: number
  label?: string
}

/** Marks as a scatter group on the given components (missing ones 0, as the charts pad them); null when none can be drawn. */
function marksGroup(marks: Mark[], axes: number[], extra: Omit<FigureGroup, 'x' | 'y'> = {}): FigureGroup | null {
  const kept = marks.map((m) => ({ m, at: axes.map((a) => m.at[a] ?? 0) })).filter(({ at }) => at.every((v) => Number.isFinite(v)))
  if (kept.length === 0) return null
  const group: FigureGroup = { ...extra, x: kept.map(({ at }) => at[0]), y: kept.map(({ at }) => at[1]) }
  if (axes.length > 2) group.z = kept.map(({ at }) => at[2])
  if (kept.some(({ m }) => m.value != null)) group.values = kept.map(({ m }) => m.value ?? 0)
  if (kept.some(({ m }) => m.label)) group.labels = kept.map(({ m }) => m.label ?? '')
  return group
}

/** Named marks: the backend names up to 60 points a group, so beyond that the named ones get a group of their own, drawn alike. */
function namedGroups(marks: Mark[], axes: number[], extra: Omit<FigureGroup, 'x' | 'y'> = {}): (FigureGroup | null)[] {
  if (marks.length <= NAMED_PER_GROUP) return [marksGroup(marks, axes, extra)]
  return [
    marksGroup(marks.map(({ at, value }) => ({ at, value })), axes, extra),
    marksGroup(marks.filter((m) => m.label), axes, { ...extra, label: undefined }),
  ]
}

function present(groups: (FigureGroup | null)[]): FigureGroup[] {
  return groups.filter((g): g is FigureGroup => g != null)
}

/** Every nth value's name (as the charts label them), and always the last and any listed. */
function shownNames(names: string[], also: number[] = []): string[] {
  const every = Math.max(1, Math.ceil(names.length / NAMED_VALUES))
  return names.map((name, v) => (v % every === 0 || v === names.length - 1 || also.includes(v) ? name : ''))
}

type Coloring = { kind: 'values'; colormap: string } | { kind: 'categories'; of: number[]; names: string[]; legend: boolean }

/**
 * How a concept's values are told apart, as on screen: cyclic and ordinal values by a colormap of
 * their index; categorical ones by a slot per group (or per value), one slot when there are more
 * than the palette holds, named in the legend only when the values have groups.
 */
function coloring(concept: Pick<RunConcept, 'structure' | 'values' | 'groups'>): Coloring {
  if (concept.structure === 'cyclic') return { kind: 'values', colormap: 'twilight' }
  if (concept.structure === 'ordinal') return { kind: 'values', colormap: 'viridis' }
  const keys = concept.groups ?? concept.values
  const names = Array.from(new Set(keys))
  if (names.length > SLOTS) return { kind: 'categories', of: keys.map(() => 0), names: [''], legend: false }
  return { kind: 'categories', of: keys.map((key) => names.indexOf(key)), names, legend: concept.groups != null }
}

function colorFields(
  concept: RunConcept,
  color: Coloring,
): Pick<DataFigureRequest, 'colormap' | 'value_label' | 'vmin' | 'vmax' | 'show_colorbar'> {
  if (color.kind !== 'values') return {}
  const count = concept.values.length
  return {
    colormap: color.colormap,
    value_label: concept.name,
    vmin: 0,
    // A cycle of k values runs from 0 to k, so the last doesn't take the first's color
    vmax: concept.structure === 'cyclic' ? count : Math.max(count - 1, 1),
    // The means carry their values' names (up to 60 are written), which a scale of indices can't
    show_colorbar: count > 60,
  }
}

/**
 * A concept's examples (faint), the path through its class means in value order (closed for a
 * cyclic concept) and the means themselves, named; on the given components.
 */
function classGroups(concept: RunConcept, means: number[][], points: number[][], axes: number[], keep?: (p: number[]) => boolean): FigureGroup[] {
  const k = concept.values.length
  const color = coloring(concept)
  const names = shownNames(concept.values)
  const examples = points.map((at, i) => ({ at, v: i % k })).filter(({ at }) => !keep || keep(at))
  const path = marksGroup(
    means.map((at) => ({ at })),
    axes,
    { points: false, connect: true, closed: closedPath(concept.structure) && k > 2, muted: true },
  )
  if (color.kind === 'values') {
    return present([
      marksGroup(examples.map(({ at, v }) => ({ at, value: v })), axes, { faint: true }),
      path,
      ...namedGroups(means.map((at, v) => ({ at, value: v, label: names[v] })), axes, { slot: 0 }),
    ])
  }
  return present([
    ...color.names.map((_, c) => marksGroup(examples.filter(({ v }) => color.of[v] === c), axes, { faint: true, slot: c })),
    path,
    ...color.names.flatMap((name, c) =>
      namedGroups(
        means.flatMap((at, v) => (color.of[v] === c ? [{ at, label: names[v] }] : [])),
        axes,
        { slot: c, label: color.legend ? name : undefined },
      ),
    ),
  ])
}

// Shape view

/** The 3D scene: examples and class means on the top three components, seen as the camera sees them. */
export function shapeSceneFigure(run: GeometryRun, position: number, showPoints: boolean, view: SceneView, model: string): DataFigureRequest {
  const means = run.means.values[position] ?? []
  const points = showPoints ? run.points.values[position] ?? [] : []
  const explained = run.explained.values[position] ?? []
  return {
    kind: 'scatter',
    title: `PC1–3 ${atLayer(position)}: ${run.concept.name} · ${model}`,
    groups: classGroups(run.concept, means, points, [0, 1, 2]),
    ...colorFields(run.concept, coloring(run.concept)),
    x_label: pcLabel(explained, 0),
    y_label: pcLabel(explained, 1),
    z_label: pcLabel(explained, 2),
    equal: true,
    elev: view.elev,
    azim: view.azim,
  }
}

/** The plane of two components, with the examples the chart shows (a few far ones fall outside it). */
export function shapePlaneFigure(run: GeometryRun, position: number, pair: [number, number], showPoints: boolean, model: string): DataFigureRequest {
  const [a, b] = pair
  const means = run.means.values[position] ?? []
  const points = showPoints ? run.points.values[position] ?? [] : []
  const explained = run.explained.values[position] ?? []
  const extent = planeExtent(means, points, a, b)
  return {
    kind: 'scatter',
    title: `PC${a + 1} × PC${b + 1} ${atLayer(position)}: ${run.concept.name} · ${model}`,
    groups: classGroups(run.concept, means, points, pair, (p) => Math.abs(p[a]) <= extent && Math.abs(p[b]) <= extent),
    ...colorFields(run.concept, coloring(run.concept)),
    x_label: pcLabel(explained, a),
    y_label: pcLabel(explained, b),
    equal: true,
  }
}

// Layers view

export type LayerMetric = 'shape' | 'neighbors' | 'dimension' | 'between'

interface LayerChartData {
  series: { key: string; label: string; values: PerPosition; dashed?: boolean }[]
  band: { lo: PerPosition; hi: PerPosition } | null
  domain: [number, number]
}

const LAYER_TITLES: Record<LayerMetric, string> = {
  shape: 'Held-out R²',
  neighbors: 'Neighbor order',
  dimension: 'Class-mean dimension',
  between: 'Variance between values',
}
const LAYER_AXES: Record<LayerMetric, string> = {
  shape: 'Held-out R²',
  neighbors: 'Values with an adjacent nearest mean',
  dimension: 'Dimensions',
  between: 'Share of variance between values',
}

/**
 * A layer chart: each hypothesis in its own slot; the shuffled baseline as a dashed line in the
 * slot of the hypothesis it belongs to, its band reaching the best shuffle; the chart's
 * references; the selected layer.
 */
export function layerFigure(run: GeometryRun, metric: LayerMetric, data: LayerChartData, focusId: string, dimsIndex: number, position: number, model: string): DataFigureRequest {
  const k = run.concept.values.length
  const hypotheses = metric === 'shape' ? run.shapes?.hypotheses ?? [] : []
  const focus = Math.max(hypotheses.findIndex((h) => h.id === focusId), 0)
  const series: FigureSeries[] = data.series.map((s, i): FigureSeries => {
    if (s.dashed && data.band) return { label: `${s.label.replace(/ \(mean\)$/, '')} (mean–max)`, values: s.values, slot: focus, dash: 'dashed', lower: data.band.lo, upper: data.band.hi }
    if (s.dashed) return { label: s.label, values: s.values, style: 'dashed' }
    return { label: s.label, values: s.values, slot: i }
  })
  const references: FigureReference[] = []
  if (metric === 'shape') {
    const embedding = hypotheses[focus]?.r2[dimsIndex]?.[0]
    if (finite(embedding)) references.push({ label: `Embeddings (${embedding.toFixed(2)})`, value: embedding })
  } else if (metric === 'neighbors' && finite(run.neighbor_chance)) {
    references.push({ label: `Chance (${percent(run.neighbor_chance)})`, value: run.neighbor_chance })
  } else if (metric === 'dimension') {
    references.push({ label: `k − 1 = ${k - 1}`, value: k - 1 })
  }
  references.push({ label: layerName(position), value: position, axis: 'x' })
  const dims = run.shapes?.dims[dimsIndex]
  return {
    kind: 'lines',
    title: `${LAYER_TITLES[metric]}${metric === 'shape' && dims != null ? `, ${dims} PCs` : ''}: ${run.concept.name} · ${model}`,
    x_label: 'Layer',
    y_label: LAYER_AXES[metric],
    column_labels: Array.from({ length: run.num_layers + 1 }, (_, i) => positionLabel(i)),
    series: series.map((s) => ({ ...s, values: s.values.map(cell), lower: s.lower?.map(cell), upper: s.upper?.map(cell) })),
    references,
    y_min: data.domain[0],
    y_max: data.domain[1],
  }
}

// Similarity view

export function cosineFigure(cos: number[][], run: GeometryRun, position: number, model: string): DataFigureRequest {
  return {
    kind: 'heatmap',
    title: `Cosine ${atLayer(position)}: ${run.concept.name} · ${model}`,
    values: cos.map((row) => row.map(cell)),
    row_labels: run.concept.values,
    column_labels: run.concept.values,
    x_label: 'Value',
    y_label: 'Value',
    value_label: 'Cosine',
    square: true,
    vmin: -1,
    vmax: 1,
  }
}

export function cosineProfileFigure(profile: { offset: number; value: number }[], run: GeometryRun, position: number, model: string): DataFigureRequest {
  return {
    kind: 'lines',
    title: `Cosine by distance ${atLayer(position)}: ${run.concept.name} · ${model}`,
    x_label: 'Distance in order',
    y_label: 'Mean cosine',
    column_labels: profile.map((p) => String(p.offset)),
    // Unnamed: the axis names the one line
    series: [{ label: '', values: profile.map((p) => cell(p.value)) }],
    references: [{ value: 0 }],
    y_min: -1,
    y_max: 1,
  }
}

// Compare view

export function compareFigure(result: CompareResult, title: string, otherLabel: string): DataFigureRequest {
  const { mean, max } = result.shuffled_r2
  return {
    kind: 'lines',
    title,
    x_label: `Layer of ${otherLabel}`,
    y_label: 'Alignment',
    column_labels: result.r2.map((_, i) => positionLabel(i)),
    series: [
      { label: 'Aligned R²', values: result.r2.map(cell), slot: 0 },
      { label: 'CKA', values: result.cka.map(cell), slot: 1 },
      { label: 'Shuffled R² (mean–max)', values: mean.map(cell), slot: 0, dash: 'dashed', lower: mean.map(cell), upper: max.map(cell) },
    ],
    references: [{ label: `${layerName(result.position)} (overlay)`, value: result.position, axis: 'x' }],
    y_min: 0,
    y_max: 1,
  }
}

/** This run's class means aligned onto the other's (rings, dashed path), the other's (named), each pair joined. */
export function overlayFigure(result: CompareResult, concept: RunConcept, title: string, labelA: string, labelB: string): DataFigureRequest {
  const { a, b } = result.overlay
  const k = b.length
  const color = coloring(concept)
  const names = shownNames(concept.values.slice(0, k))
  const closed = closedPath(concept.structure) && k > 2
  const axes = [0, 1]
  const others: (FigureGroup | null)[] =
    color.kind === 'values'
      ? namedGroups(b.map((at, v) => ({ at, value: v, label: names[v] })), axes, { label: labelB, slot: 0 })
      : color.names.flatMap((name, c) =>
          namedGroups(
            b.flatMap((at, v) => (color.of[v] === c ? [{ at, label: names[v] }] : [])),
            axes,
            { slot: c, label: color.legend ? name : undefined },
          ),
        )
  return {
    kind: 'scatter',
    title,
    groups: present([
      marksGroup(b.map((at) => ({ at })), axes, { points: false, connect: true, closed, muted: true }),
      marksGroup(a.map((at) => ({ at })), axes, { points: false, connect: true, closed, muted: true, dash: 'dashed' }),
      ...others,
      marksGroup(a.map((at) => ({ at })), axes, { label: labelA, hollow: true, muted: true }),
    ]),
    segments: b.flatMap((p, v) => {
      const segment = [a[v]?.[0], a[v]?.[1], p[0], p[1]]
      return segment.every(finite) ? [segment as number[]] : []
    }),
    ...colorFields(concept, color),
    x_label: "Other run's PC1",
    y_label: "Other run's PC2",
    equal: true,
  }
}

// Steer view

/** A step × value heatmap of probabilities, on the scale the three share, each row's most likely value outlined. */
export function probFigure(title: string, probs: (number | null)[][], rowLabels: string[], columns: string[], largest: number, rowAxis: string): DataFigureRequest {
  const values = probs.map((row) => columns.map((_, j) => cell(row[j])))
  const outlined = values.flatMap((row, i) => {
    let best = -1
    row.forEach((v, j) => {
      if (v != null && (best < 0 || v > (row[best] as number))) best = j
    })
    return best >= 0 ? [[i, best]] : []
  })
  return {
    kind: 'heatmap',
    title,
    values,
    row_labels: values.map((_, i) => rowLabels[i] ?? ''),
    column_labels: columns,
    x_label: 'Value',
    y_label: rowAxis,
    value_label: 'Next-token probability',
    diverging: false,
    vmin: 0,
    vmax: largest,
    outlined,
  }
}

/** A measure at each step of the walk: the source value, quarters of the way, the target. */
export function stepFigure(result: SteerResult, title: string, yLabel: string, series: { label: string; values: PerPosition }[], reference: FigureReference | null, top: number): DataFigureRequest {
  const steps = result.path.length
  const labels = Array.from({ length: steps }, (_, i) => {
    if (i === 0) return result.values[result.source] ?? ''
    if (i === steps - 1) return result.values[result.target] ?? ''
    const t = i / Math.max(steps - 1, 1)
    return Math.abs(t * 4 - Math.round(t * 4)) < 1e-9 ? `t ${t}` : ''
  })
  return {
    kind: 'lines',
    title,
    x_label: 'Step',
    y_label: yLabel,
    column_labels: labels,
    series: series.map((s, i) => ({ label: s.label, values: Array.from({ length: steps }, (_, j) => cell(s.values[j])), slot: i })),
    references: reference ? [reference] : [],
    y_min: 0,
    y_max: top,
  }
}

/** The walk on the class means' plane: the spline, the eval prompts (rings), the means, and each method's path. */
export function pathFigure(
  result: SteerResult,
  concept: RunConcept,
  plot: { means: number[][]; eval: number[][]; curve: number[][]; manifold: number[][]; linear: number[][] },
  title: string,
): DataFigureRequest {
  const axes = [0, 1]
  const names = shownNames(result.values, [result.source, result.target])
  const color = coloring(concept)
  return {
    kind: 'scatter',
    title,
    groups: present([
      marksGroup(plot.curve.map((at) => ({ at })), axes, { points: false, connect: true, muted: true }),
      marksGroup(plot.eval.map((at) => ({ at })), axes, { label: 'Eval prompt', hollow: true, muted: true }),
      ...namedGroups(
        plot.means.map((at, v) => ({ at, value: color.kind === 'values' ? v : undefined, label: names[v] })),
        axes,
        { label: 'Class means', slot: 0 },
      ),
      marksGroup(plot.manifold.map((at) => ({ at })), axes, { label: 'Manifold', connect: true, slot: 0 }),
      marksGroup(plot.linear.map((at) => ({ at })), axes, { label: 'Linear', connect: true, dash: 'dashed', slot: 1 }),
    ]),
    ...colorFields(concept, color),
    x_label: 'PC1',
    y_label: 'PC2',
    equal: true,
  }
}

// SAE view

/**
 * Restricted-support R² against the number of features (log x): greedy, by decoder cosine and
 * random orders of one result share its slot, told apart by dash; a second result takes the next.
 */
export function supportFigure(fit: SaeShapeFit, other: { fit: SaeShapeFit } | null, title: string, yMin: number): DataFigureRequest {
  const lines: { label: string; values: PerPosition; slot: number; dash?: 'dashed' | 'dotted' }[] = [
    { label: other ? 'Greedy · A' : 'Greedy', values: fit.r2, slot: 0 },
    { label: 'By cosine', values: fit.cosine_r2, slot: 0, dash: 'dashed' },
    { label: other ? 'Random · A' : 'Random', values: fit.random.mean, slot: 0, dash: 'dotted' },
    ...(other
      ? [
          { label: 'Greedy · B', values: other.fit.r2, slot: 1 },
          { label: 'Random · B', values: other.fit.random.mean, slot: 1, dash: 'dotted' as const },
        ]
      : []),
  ]
  const n = Math.max(1, ...lines.map((s) => s.values.length))
  const references: FigureReference[] = [{ label: '90%', value: 0.9 }]
  if (finite(fit.ceiling)) references.push({ label: `All features (${percent(fit.ceiling)})`, value: fit.ceiling })
  if (fit.n90 != null) references.push({ label: `90% at ${fit.n90}`, value: fit.n90, axis: 'x' })
  return {
    kind: 'lines',
    title,
    x_label: 'Features',
    y_label: 'R² of the shape',
    x_values: Array.from({ length: n }, (_, i) => i + 1),
    log_x: true,
    series: lines.map((s) => ({ ...s, values: Array.from({ length: n }, (_, i) => cell(s.values[i])) })),
    references,
    y_min: yMin,
    y_max: 1,
  }
}

/** Features × values, each row scaled to its own peak, with a line before the row where the greedy features reach 90%. */
export function tuningFigure(features: number[], tuning: (f: number) => number[], values: string[], n90Row: number | null, title: string): DataFigureRequest {
  return {
    kind: 'heatmap',
    title,
    values: features.map((f) => {
      const t = tuning(f)
      const peak = Math.max(...t.filter(finite), 1e-12)
      return values.map((_, j) => (finite(t[j]) ? Math.max(0, t[j]) / peak : null))
    }),
    row_labels: features.map((f) => `#${f}`),
    column_labels: values,
    x_label: 'Value',
    y_label: 'Feature',
    value_label: 'Activation (share of its peak)',
    diverging: false,
    vmin: 0,
    vmax: 1,
    references: n90Row != null ? [{ label: '90%', value: n90Row, axis: 'y' }] : [],
  }
}

// Atlas view

/** The decoder-row map: the best-ranked communities a slot each, other communities gray, features in none faint. */
export function atlasMapFigure(summary: AtlasSummary, communityOf: Map<number, number>, colored: { id: number; label: string }[], title: string): DataFigureRequest {
  const slotOf = new Map(colored.map((c, s) => [c.id, s]))
  const none: Mark[] = []
  const other: Mark[] = []
  const ranked: Mark[][] = colored.map(() => [])
  summary.map.features.forEach((f, i) => {
    const at = summary.map.xy[i]
    if (!at) return
    const c = communityOf.get(f)
    if (c == null) none.push({ at })
    else if (slotOf.has(c)) ranked[slotOf.get(c) as number].push({ at })
    else other.push({ at })
  })
  const axes = [0, 1]
  const pca = summary.map.method === 'pca'
  return {
    kind: 'scatter',
    title,
    groups: present([
      marksGroup(none, axes, { label: 'No community', muted: true, faint: true }),
      marksGroup(other, axes, { label: 'Other communities', muted: true }),
      ...ranked.map((marks, s) => marksGroup(marks, axes, { label: colored[s].label, slot: s })),
    ]),
    x_label: pca ? 'PC1' : 'UMAP 1',
    y_label: pca ? 'PC2' : 'UMAP 2',
    equal: true,
  }
}

type CommunityGeometry = NonNullable<AtlasCommunity['geometry']>

/** Each of a community's features (by index) with the centroid of the tokens it's most active at, in index order. */
export function featureCentroids(geometry: CommunityGeometry): { feature: number; at: number[] }[] {
  const sums = new Map<number, [number, number, number, number]>()
  geometry.points.forEach(([x, y, z], i) => {
    const f = geometry.point_feature[i]
    const s = sums.get(f) ?? [0, 0, 0, 0]
    sums.set(f, [s[0] + x, s[1] + y, s[2] + (z ?? 0), s[3] + 1])
  })
  return [...sums.keys()]
    .sort((a, b) => a - b)
    .map((feature) => {
      const [x, y, z, n] = sums.get(feature) as [number, number, number, number]
      return { feature, at: [x / n, y / n, z / n] }
    })
}

/**
 * A community's tokens, a slot per feature as on screen (features eight apart share one): in
 * space with each feature's centroid named by its top token, or on PC1 × PC2 with the features in
 * the legend.
 */
export function communityFigure(
  geometry: CommunityGeometry,
  featureName: (index: number) => string,
  title: string,
  view: SceneView | null,
): DataFigureRequest {
  const spatial = view != null
  const axes = spatial ? [0, 1, 2] : [0, 1]
  const slots = Array.from({ length: SLOTS }, (_, s) => s)
  const features = new Set(geometry.point_feature)
  const centroids = spatial ? featureCentroids(geometry) : []
  const groups = slots.flatMap((s) => {
    const points = geometry.points.flatMap((at, i) => (geometry.point_feature[i] % SLOTS === s ? [{ at }] : []))
    if (spatial) {
      return [
        marksGroup(points, axes, { faint: true, slot: s }),
        ...namedGroups(
          centroids.filter((c) => c.feature % SLOTS === s).map((c) => ({ at: c.at, label: featureName(c.feature) })),
          axes,
          { slot: s },
        ),
      ]
    }
    const names = [...features].filter((f) => f % SLOTS === s).sort((a, b) => a - b).map(featureName)
    return [marksGroup(points, axes, { slot: s, label: names.join(', ') || undefined })]
  })
  return {
    kind: 'scatter',
    title,
    groups: present(groups),
    x_label: pcLabel(geometry.explained, 0),
    y_label: pcLabel(geometry.explained, 1),
    ...(spatial ? { z_label: pcLabel(geometry.explained, 2), elev: view.elev, azim: view.azim } : {}),
    equal: true,
  }
}

/** Each component's explained variance ratio beside frequency-matched random groups'. */
export function explainedFigure(geometry: { explained: number[]; baseline: number[] | null }, title: string): DataFigureRequest {
  const random = geometry.baseline
  return {
    kind: 'bars',
    title,
    x_label: 'Principal component',
    y_label: 'Explained variance ratio',
    bars: geometry.explained.flatMap((v, i) => [
      { label: `PC${i + 1}`, value: finite(v) ? v : 0, ...(random ? { series: 'Community' } : {}) },
      ...(random && finite(random[i]) ? [{ label: `PC${i + 1}`, value: random[i], series: 'Random groups' }] : []),
    ]),
  }
}

/** Contexts as running tokens shaded by the feature's activation (share of its corpus maximum), the token it fired on outlined. */
export function contextsFigure<C extends AtlasContext>(contexts: C[], labelOf: (c: C) => string, title: string): DataFigureRequest {
  const texts: NonNullable<DataFigureRequest['texts']> = []
  let tokens = 0
  for (const c of contexts) {
    if (texts.length >= MAX_TEXTS || tokens + c.tokens.length > MAX_TOKENS || c.tokens.length === 0) break
    tokens += c.tokens.length
    texts.push({
      label: labelOf(c),
      tokens: c.tokens,
      values: c.tokens.map((_, j) => (finite(c.levels[j]) && c.levels[j] > 0 ? c.levels[j] : null)),
      marked: [c.at],
    })
  }
  return {
    kind: 'tokens',
    title,
    texts,
    value_label: 'Activation (% of its max)',
    diverging: false,
    vmin: 0,
    vmax: 100,
  }
}
