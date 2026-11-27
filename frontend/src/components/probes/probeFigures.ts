/**
 * The sweep view's score charts and PCA as figure requests (the backend draws them), with the
 * binning and operating point the charts themselves use.
 */

import type { DataFigureRequest, FigureGroup } from '../../types/export'
import type { Pooling, ProbeExample, ProbeMethod, ProbeRunResult } from '../../types/probes'
import { METHOD_LABELS, POOLING_LABELS, classHistogram, fit, formatPercent, positionName, rocCurve } from './probeUtils'

/** The score histogram's bins: about 2.5√n of them, from 10 to 36. */
export function scoreBins(scores: number[], labels: number[]) {
  return classHistogram(scores, labels, Math.max(10, Math.min(36, Math.round(Math.sqrt(scores.length) * 2.5))))
}

/** Where the probe operates: positive when its score is above 0. */
export function operatingPoint(scores: number[], labels: number[]): { tpr: number; fpr: number } {
  const positives = labels.filter((l) => l === 1).length
  const negatives = labels.length - positives
  return {
    tpr: scores.filter((s, i) => s > 0 && labels[i] === 1).length / positives,
    fpr: scores.filter((s, i) => s > 0 && labels[i] === 0).length / negatives,
  }
}

/** Whether both classes have scores (what the ROC curve needs). */
export function hasBothClasses(scores: number[], labels: number[]): boolean {
  return scores.length > 0 && labels.some((l) => l === 1) && labels.some((l) => l !== 1)
}

/** The score histogram: the classes' counts in the bins shown, class 0 first (it takes the blue, as on screen). */
export function scoreHistogramFigure(scores: number[], labels: number[], labelNames: [string, string], title: string): DataFigureRequest {
  const bins = scoreBins(scores, labels)
  return {
    kind: 'histogram',
    title,
    x_label: 'Probe score',
    y_label: 'Examples',
    edges: bins.length ? [...bins.map((b) => b.x0), bins[bins.length - 1].x1] : [],
    histograms: bins.length ? ([0, 1] as const).map((c) => ({ label: fit(labelNames[c]), counts: bins.map((b) => b.counts[c]) })) : [],
    references: [{ label: 'Threshold', value: 0, axis: 'x' }],
  }
}

/** The ROC curve, with the probe's operating point at threshold 0. */
export function rocFigure(scores: number[], labels: number[], method: ProbeMethod, title: string): DataFigureRequest {
  const points = rocCurve(scores, labels)
  const at = points.length ? operatingPoint(scores, labels) : null
  return {
    kind: 'scatter',
    title,
    x_label: 'False positive rate',
    y_label: 'True positive rate',
    identity: true,
    groups: at
      ? [
          { label: METHOD_LABELS[method], x: points.map((p) => p.fpr), y: points.map((p) => p.tpr), connect: true, points: false, slot: 0 },
          { label: `At threshold 0: TPR ${formatPercent(at.tpr)} · FPR ${formatPercent(at.fpr)}`, x: [at.fpr], y: [at.tpr], slot: 0 },
        ]
      : [],
  }
}

/**
 * The PCA scatter: a group per class (class 0 takes the blue and class 1 the red, as on
 * screen), the OOD examples as rings in their class's color.
 */
export function pcaFigure(run: ProbeRunResult, pooling: Pooling, position: number, showOod: boolean): DataFigureRequest {
  const result = run.poolings[pooling]
  const names = run.dataset.label_names
  const variance = result.pca_variance.values[position] ?? [0, 0]
  const share = (v: number | undefined) => ((v ?? 0) * 100).toFixed(1)
  const groups: FigureGroup[] = []
  const add = (coords: number[][], examples: ProbeExample[], ood: boolean) => {
    for (const label of [1, 0]) {
      const kept = coords.filter(([x, y], i) => examples[i]?.label === label && Number.isFinite(x) && Number.isFinite(y))
      if (kept.length === 0) continue
      groups.push({
        label: fit(ood ? `${names[label]}, OOD` : names[label]),
        x: kept.map(([x]) => x),
        y: kept.map(([, y]) => y),
        slot: label,
        hollow: ood,
      })
    }
  }
  add(result.pca.values[position] ?? [], run.pca_examples, false)
  if (showOod && result.pca_ood) add(result.pca_ood.values[position] ?? [], run.pca_ood_examples, true)
  return {
    kind: 'scatter',
    title: fit(`PCA at ${positionName(position)} (${POOLING_LABELS[pooling].toLowerCase()} pooling): ${run.dataset.name} · ${run.model}`, 200),
    x_label: `PC1 (${share(variance[0])}% of variance)`,
    y_label: `PC2 (${share(variance[1])}%)`,
    groups,
    equal: true,
    zero_lines: true,
  }
}
