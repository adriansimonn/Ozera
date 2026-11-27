/**
 * Sparsity dashboard for SAE training diagnostics.
 * Shows reconstruction quality, sparsity metrics, and feature health.
 */

import { useEffect, useRef } from 'react'
import * as d3 from 'd3'
import { AlertTriangle } from 'lucide-react'
import { useThemeColors } from '../../hooks/useTheme'
import { FigureExport } from '../export/FigureExport'
import type { SaeFigureName } from './saeFigureName'

// The frequency histogram's bins, of equal width over 0 to 1
const FREQUENCY_BINS = 50

/** How many features fall in each bin of activation frequency (the last bin takes 1). */
function frequencyCounts(frequencies: number[]): number[] {
  const bins = Array(FREQUENCY_BINS).fill(0)
  const binSize = 1 / FREQUENCY_BINS
  frequencies.forEach(f => {
    const binIdx = Math.min(Math.floor(f / binSize), FREQUENCY_BINS - 1)
    if (binIdx >= 0) bins[binIdx]++
  })
  return bins
}

interface SparsityMetrics {
  avg_l0: number
  l0_std: number
  sparsity_fraction: number
  avg_l1: number
  max_activation: number
}

interface FeatureHealthMetrics {
  num_features: number
  dead_features: number
  dead_feature_fraction: number
  low_frequency_features: number
  high_frequency_features: number
  feature_frequency_distribution: number[]
  feature_magnitude_distribution: number[]
}

interface ReconstructionMetrics {
  mse: number
  rmse: number
  normalized_mse: number
  explained_variance: number
  cosine_similarity: number
  relative_reconstruction_error: number
}

interface SAEQualityMetrics {
  sparsity: SparsityMetrics
  feature_health: FeatureHealthMetrics
  reconstruction: ReconstructionMetrics
}

interface TrainingProgress {
  step: number
  total_steps: number
  loss: number
  reconstruction_loss: number
  sparsity_loss: number
  avg_l0: number
  dead_features: number
}

interface SparsityDashboardProps {
  metrics: SAEQualityMetrics
  trainingProgress?: TrainingProgress[]
  className?: string
  /** The SAE, for an exported figure of the frequency histogram (no export without it) */
  figureName?: SaeFigureName | null
}

export function SparsityDashboard({
  metrics,
  trainingProgress = [],
  className = '',
  figureName,
}: SparsityDashboardProps) {
  const tc = useThemeColors()
  const frequencyChartRef = useRef<SVGSVGElement>(null)
  const lossChartRef = useRef<SVGSVGElement>(null)

  // Render feature frequency distribution
  useEffect(() => {
    if (!frequencyChartRef.current) return

    d3.select(frequencyChartRef.current).selectAll('*').remove()

    const svg = d3.select(frequencyChartRef.current)
    const width = 400
    const height = 200
    const margin = { top: 30, right: 20, bottom: 40, left: 50 }
    const innerWidth = width - margin.left - margin.right
    const innerHeight = height - margin.top - margin.bottom

    const frequencies = metrics.feature_health.feature_frequency_distribution
    const numBins = FREQUENCY_BINS
    const binSize = 1 / numBins

    // Create histogram
    const bins = frequencyCounts(frequencies)

    const xScale = d3.scaleLinear()
      .domain([0, 1])
      .range([0, innerWidth])

    const yScale = d3.scaleLinear()
      .domain([0, d3.max(bins) || 1])
      .range([innerHeight, 0])

    const g = svg.append('g')
      .attr('transform', `translate(${margin.left},${margin.top})`)

    // Title
    svg.append('text')
      .attr('x', width / 2)
      .attr('y', 15)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.text)
      .attr('font-size', '12px')
      .text('Feature activation frequency')

    // Bars
    g.selectAll('rect')
      .data(bins)
      .enter()
      .append('rect')
      .attr('x', (_, i) => xScale(i * binSize))
      .attr('y', d => yScale(d))
      .attr('width', Math.max(1, innerWidth / numBins - 1))
      .attr('height', d => innerHeight - yScale(d))
      .attr('fill', tc.text)
      .attr('opacity', 0.7)

    // Axes
    g.append('g')
      .attr('transform', `translate(0,${innerHeight})`)
      .call(d3.axisBottom(xScale).ticks(5).tickFormat(d => `${(d as number * 100).toFixed(0)}%`))
      .selectAll('text')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')

    g.append('g')
      .call(d3.axisLeft(yScale).ticks(5))
      .selectAll('text')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')

    // Axis labels
    svg.append('text')
      .attr('x', width / 2)
      .attr('y', height - 5)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')
      .text('Activation frequency')

    svg.append('text')
      .attr('transform', 'rotate(-90)')
      .attr('x', -height / 2)
      .attr('y', 15)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')
      .text('Feature count')

  }, [metrics.feature_health.feature_frequency_distribution, tc.text, tc.textMuted])

  // Render training loss chart
  useEffect(() => {
    if (!lossChartRef.current || trainingProgress.length === 0) return

    d3.select(lossChartRef.current).selectAll('*').remove()

    const svg = d3.select(lossChartRef.current)
    const width = 400
    const height = 200
    const margin = { top: 30, right: 20, bottom: 40, left: 50 }
    const innerWidth = width - margin.left - margin.right
    const innerHeight = height - margin.top - margin.bottom

    const xScale = d3.scaleLinear()
      .domain([0, d3.max(trainingProgress, d => d.step) || 1])
      .range([0, innerWidth])

    const yScale = d3.scaleLinear()
      .domain([0, d3.max(trainingProgress, d => d.loss) || 1])
      .range([innerHeight, 0])

    const g = svg.append('g')
      .attr('transform', `translate(${margin.left},${margin.top})`)

    // Title
    svg.append('text')
      .attr('x', width / 2)
      .attr('y', 15)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.text)
      .attr('font-size', '12px')
      .text('Training loss')

    // Total loss line
    const lossLine = d3.line<TrainingProgress>()
      .x(d => xScale(d.step))
      .y(d => yScale(d.loss))

    g.append('path')
      .datum(trainingProgress)
      .attr('fill', 'none')
      .attr('stroke', tc.text)
      .attr('stroke-width', 2)
      .attr('d', lossLine)

    // Reconstruction loss line
    const reconLine = d3.line<TrainingProgress>()
      .x(d => xScale(d.step))
      .y(d => yScale(d.reconstruction_loss))

    g.append('path')
      .datum(trainingProgress)
      .attr('fill', 'none')
      .attr('stroke', tc.textMuted)
      .attr('stroke-width', 1.5)
      .attr('stroke-dasharray', '4,4')
      .attr('d', reconLine)

    // Axes
    g.append('g')
      .attr('transform', `translate(0,${innerHeight})`)
      .call(d3.axisBottom(xScale).ticks(5))
      .selectAll('text')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')

    g.append('g')
      .call(d3.axisLeft(yScale).ticks(5))
      .selectAll('text')
      .attr('fill', tc.text)
      .attr('font-size', '11.5px')

    // Legend
    const legend = svg.append('g')
      .attr('transform', `translate(${width - 120}, 25)`)

    legend.append('line')
      .attr('x1', 0).attr('x2', 20)
      .attr('y1', 0).attr('y2', 0)
      .attr('stroke', tc.text).attr('stroke-width', 2)

    legend.append('text')
      .attr('x', 25).attr('y', 4)
      .attr('fill', tc.text).attr('font-size', '11.5px')
      .text('Total loss')

    legend.append('line')
      .attr('x1', 0).attr('x2', 20)
      .attr('y1', 15).attr('y2', 15)
      .attr('stroke', tc.textMuted).attr('stroke-width', 1.5)
      .attr('stroke-dasharray', '4,4')

    legend.append('text')
      .attr('x', 25).attr('y', 19)
      .attr('fill', tc.text).attr('font-size', '11.5px')
      .text('Reconstruction loss')

  }, [trainingProgress, tc.text, tc.textMuted])

  const { sparsity, feature_health, reconstruction } = metrics

  // Quality indicators
  const getQualityStatus = () => {
    const issues = []
    if (reconstruction.explained_variance < 0.9) issues.push('Low reconstruction quality')
    if (feature_health.dead_feature_fraction > 0.1) issues.push('Many dead features')
    if (sparsity.avg_l0 > 100) issues.push('Low sparsity')
    if (sparsity.avg_l0 < 5) issues.push('Excessive sparsity')
    return issues
  }

  const qualityIssues = getQualityStatus()
  const isHealthy = qualityIssues.length === 0

  return (
    <div className={className} style={{ background: tc.surface, border: `1px solid ${tc.border}` }}>
      {/* Header */}
      <div style={{ padding: '1rem', borderBottom: `1px solid ${tc.border}`, display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <h3 style={{ fontSize: '1.125rem', fontWeight: 500, color: tc.textStrong, letterSpacing: '-0.01em', margin: 0 }}>
          SAE quality metrics
        </h3>
        {isHealthy ? (
          <div style={{ fontSize: '0.875rem', color: tc.ok }}>
            Healthy
          </div>
        ) : (
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.25rem', fontSize: '0.875rem', color: tc.warn }}>
            <AlertTriangle className="w-4 h-4" />
            {qualityIssues.length} issue{qualityIssues.length > 1 ? 's' : ''}
          </div>
        )}
      </div>

      {/* Quality issues */}
      {qualityIssues.length > 0 && (
        <div style={{ padding: '0.75rem 1rem', background: 'transparent', borderBottom: `1px solid ${tc.border}` }}>
          <div style={{ fontSize: '0.85rem', color: tc.warn, marginBottom: '0.5rem' }}>Potential issues</div>
          <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
            {qualityIssues.map((issue, idx) => (
              <li key={idx} style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.875rem', color: tc.warn }}>
                <AlertTriangle className="w-3 h-3" />
                {issue}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Main metrics */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '1px', background: tc.border }}>
        {/* Sparsity section */}
        <div style={{ background: tc.bg, padding: '1rem' }}>
          <div style={{ marginBottom: '0.75rem' }}>
            <span style={{ fontSize: '0.85rem', color: tc.textSub }}>Sparsity</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <MetricRow label="Avg L0" value={sparsity.avg_l0.toFixed(1)} sublabel="features/input" />
            <MetricRow label="L0 Std" value={sparsity.l0_std.toFixed(1)} />
            <MetricRow label="Sparsity" value={`${(sparsity.sparsity_fraction * 100).toFixed(2)}%`} />
            <MetricRow label="Avg L1" value={sparsity.avg_l1.toFixed(2)} />
            <MetricRow label="Max Act" value={sparsity.max_activation.toFixed(3)} />
          </div>
        </div>

        {/* Reconstruction section */}
        <div style={{ background: tc.bg, padding: '1rem' }}>
          <div style={{ marginBottom: '0.75rem' }}>
            <span style={{ fontSize: '0.85rem', color: tc.textSub }}>Reconstruction</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <MetricRow label="MSE" value={reconstruction.mse.toExponential(2)} />
            <MetricRow label="RMSE" value={reconstruction.rmse.toFixed(4)} />
            <MetricRow
              label="Explained Var"
              value={`${(reconstruction.explained_variance * 100).toFixed(1)}%`}
              highlight={reconstruction.explained_variance > 0.9}
            />
            <MetricRow label="Cosine Sim" value={reconstruction.cosine_similarity.toFixed(4)} />
            <MetricRow label="Rel Error" value={reconstruction.relative_reconstruction_error.toFixed(4)} />
          </div>
        </div>

        {/* Feature health section */}
        <div style={{ background: tc.bg, padding: '1rem' }}>
          <div style={{ marginBottom: '0.75rem' }}>
            <span style={{ fontSize: '0.85rem', color: tc.textSub }}>Feature health</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <MetricRow label="Total" value={feature_health.num_features.toLocaleString()} />
            <MetricRow
              label="Dead"
              value={feature_health.dead_features.toLocaleString()}
              sublabel={`${(feature_health.dead_feature_fraction * 100).toFixed(1)}%`}
              warning={feature_health.dead_feature_fraction > 0.1}
            />
            <MetricRow label="Low Freq" value={feature_health.low_frequency_features.toLocaleString()} />
            <MetricRow
              label="High Freq"
              value={feature_health.high_frequency_features.toLocaleString()}
              warning={feature_health.high_frequency_features > 10}
            />
          </div>
        </div>
      </div>

      {/* Charts */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '1px', background: tc.border, borderTop: `1px solid ${tc.border}` }}>
        <div style={{ background: tc.bg, padding: '1rem', position: 'relative' }}>
          <svg ref={frequencyChartRef} width="100%" height={200} />
          {figureName && feature_health.feature_frequency_distribution.length > 0 && (
            <div style={{ position: 'absolute', top: '0.6rem', right: '0.75rem' }}>
              <FigureExport
                filename={`sae-frequency-${figureName.file}`}
                figure={() => ({
                  kind: 'histogram',
                  title: `Feature activation frequency: ${figureName.title}`,
                  edges: Array.from({ length: FREQUENCY_BINS + 1 }, (_, i) => (i * 100) / FREQUENCY_BINS),
                  histograms: [{ label: 'Features', counts: frequencyCounts(feature_health.feature_frequency_distribution) }],
                  x_label: 'Activation frequency (%)',
                  y_label: 'Feature count',
                })}
              />
            </div>
          )}
        </div>
        <div style={{ background: tc.bg, padding: '1rem' }}>
          {trainingProgress.length > 0 ? (
            <svg ref={lossChartRef} width="100%" height={200} />
          ) : (
            <div style={{ height: 200, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '0.875rem', color: tc.textFaint }}>
              No training history available
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

interface MetricRowProps {
  label: string
  value: string
  sublabel?: string
  highlight?: boolean
  warning?: boolean
}

function MetricRow({ label, value, sublabel, highlight, warning }: MetricRowProps) {
  const tc = useThemeColors()
  const valueColor = warning
    ? tc.warn
    : highlight
      ? tc.ok
      : tc.text

  return (
    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
      <span style={{ fontSize: '0.85rem', color: tc.textMuted }}>{label}</span>
      <div style={{ textAlign: 'right' }}>
        <span style={{ fontFamily: 'var(--oz-mono)', fontSize: '0.875rem', color: valueColor }}>
          {value}
        </span>
        {sublabel && (
          <span style={{ fontSize: '0.85rem', color: tc.textFaint, marginLeft: '0.25rem' }}>{sublabel}</span>
        )}
      </div>
    </div>
  )
}
