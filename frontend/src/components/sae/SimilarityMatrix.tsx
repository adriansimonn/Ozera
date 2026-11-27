/**
 * Layer-by-layer CKA similarity matrix visualization.
 * Renders an interactive D3 heatmap showing representation similarity
 * across all layer pairs between two models (or the same model).
 */

import { useEffect, useRef, useState } from 'react'
import * as d3 from 'd3'
import { Grid3x3, Info } from 'lucide-react'
import { useThemeColors } from '../../hooks/useTheme'
import { inkOnSequential, sequentialScale } from '../../styles/appTheme'
import { MONO } from '../home/homeKit'
import { FigureExport } from '../export/FigureExport'
import type { DataFigureRequest } from '../../types/export'

interface SimilarityMatrixProps {
  ckaMatrix: number[][]
  layersA: number[]
  layersB: number[]
  modelA: string
  modelB: string
  activationTypeA: string
  activationTypeB: string
  title?: string
  subtitle?: string
  labelPrefix?: string
  className?: string
  /** What the rows and columns are: layers (CKA between them) or two SAEs' features */
  compares?: 'layers' | 'features'
}

/** The matrix as an exported figure: on the screen's scale (0 to 1), with values in cells as on screen. */
function similarityFigure(p: Required<Pick<SimilarityMatrixProps, 'ckaMatrix' | 'layersA' | 'layersB' | 'modelA' | 'modelB' | 'activationTypeA' | 'activationTypeB' | 'labelPrefix' | 'compares'>>): DataFigureRequest {
  const values = p.ckaMatrix.map((row) => row.map((v) => (Number.isFinite(v) ? v : null)))
  const columns = values[0]?.length ?? 0
  const label = (ids: number[], i: number) => (ids[i] != null ? `${p.labelPrefix}${ids[i]}` : '')
  const same = p.modelA === p.modelB && p.activationTypeA === p.activationTypeB
  const pair = same ? `${p.modelA} (${p.activationTypeA})` : `${p.modelA} vs ${p.modelB}`
  return {
    kind: 'heatmap',
    title: p.compares === 'features' ? `Feature similarity: ${pair}` : `Layer similarity (CKA): ${pair}`,
    values,
    row_labels: values.map((_, i) => label(p.layersA, i)),
    column_labels: Array.from({ length: columns }, (_, j) => label(p.layersB, j)),
    y_label: `${p.modelA} (${p.activationTypeA})`,
    x_label: `${p.modelB} (${p.activationTypeB})`,
    // The screen's legend says CKA for both; a feature matrix holds cosines or correlations
    value_label: p.compares === 'features' ? 'Similarity' : 'CKA similarity',
    // CKA runs from 0 to 1; a feature matrix can hold negative values, which a scale from 0 would paint as 0
    ...(values.some((row) => row.some((v) => v != null && v < 0))
      ? { diverging: true, vmin: -1, vmax: 1 }
      : { diverging: false, vmin: 0, vmax: 1 }),
    // Written where the screen writes them (cells of 30 px: 16 rows and columns at most)
    show_values: Math.min(40, 500 / Math.max(values.length, columns, 1)) >= 30,
    square: values.length === columns,
  }
}

export function SimilarityMatrix({
  ckaMatrix,
  layersA,
  layersB,
  modelA,
  modelB,
  activationTypeA,
  activationTypeB,
  title,
  subtitle,
  labelPrefix = 'L',
  className = '',
  compares = 'layers',
}: SimilarityMatrixProps) {
  const tc = useThemeColors()
  const svgRef = useRef<SVGSVGElement>(null)
  const [hoveredCell, setHoveredCell] = useState<{
    layerA: number
    layerB: number
    value: number
  } | null>(null)

  useEffect(() => {
    if (!svgRef.current || !ckaMatrix.length) return

    const svg = d3.select(svgRef.current)
    svg.selectAll('*').remove()

    const nRows = ckaMatrix.length
    const nCols = ckaMatrix[0]?.length || 0
    if (nRows === 0 || nCols === 0) return

    const cellSize = Math.min(40, 500 / Math.max(nRows, nCols))
    const maxLabelLen = Math.max(...layersB.map(l => `${labelPrefix}${l}`.length))
    const topMargin = Math.max(60, maxLabelLen * 7 + 30)
    const margin = { top: topMargin, right: 30, bottom: 30, left: 70 }
    const width = margin.left + nCols * cellSize + margin.right
    const height = margin.top + nRows * cellSize + margin.bottom

    svg.attr('width', width).attr('height', height)

    const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`)

    // Color scale for similarity
    // The app's sequential scale: the theme's ramp on ink, grays on white
    const colorScale = sequentialScale(tc.isLight)

    // Draw cells
    for (let i = 0; i < nRows; i++) {
      for (let j = 0; j < nCols; j++) {
        const value = ckaMatrix[i][j]

        g.append('rect')
          .attr('x', j * cellSize)
          .attr('y', i * cellSize)
          .attr('width', cellSize - 1)
          .attr('height', cellSize - 1)
          .attr('fill', colorScale(value))
          .attr('stroke', tc.border)
          .attr('stroke-width', 0.5)
          .style('cursor', 'pointer')
          .on('mouseenter', function () {
            d3.select(this).attr('stroke', tc.text).attr('stroke-width', 1.5)
            setHoveredCell({ layerA: layersA[i], layerB: layersB[j], value })
          })
          .on('mouseleave', function () {
            d3.select(this)
              .attr('stroke', tc.border)
              .attr('stroke-width', 0.5)
            setHoveredCell(null)
          })

        // Show value text for larger cells
        if (cellSize >= 30) {
          g.append('text')
            .attr('x', j * cellSize + cellSize / 2)
            .attr('y', i * cellSize + cellSize / 2)
            .attr('text-anchor', 'middle')
            .attr('dominant-baseline', 'middle')
            .attr('fill', inkOnSequential(tc.isLight, value))
            .attr('font-size', '10.5px')
            .attr('font-family', MONO)
            .attr('pointer-events', 'none')
            .text(value.toFixed(2))
        }
      }
    }

    // Y-axis labels (Model A layers)
    layersA.forEach((layer, i) => {
      g.append('text')
        .attr('x', -8)
        .attr('y', i * cellSize + cellSize / 2)
        .attr('text-anchor', 'end')
        .attr('dominant-baseline', 'middle')
        .attr('fill', tc.text)
        .attr('font-size', '10px')
        .attr('font-family', 'monospace')
        .text(`${labelPrefix}${layer}`)
    })

    // X-axis labels (Model B layers) - rotated vertical to avoid overlap
    layersB.forEach((layer, j) => {
      g.append('text')
        .attr('x', j * cellSize + cellSize / 2)
        .attr('y', -8)
        .attr('text-anchor', 'start')
        .attr('dominant-baseline', 'middle')
        .attr('fill', tc.text)
        .attr('font-size', '10px')
        .attr('font-family', 'monospace')
        .attr('transform', `rotate(-90, ${j * cellSize + cellSize / 2}, -8)`)
        .text(`${labelPrefix}${layer}`)
    })

    // Y-axis title
    svg
      .append('text')
      .attr('x', 14)
      .attr('y', margin.top + (nRows * cellSize) / 2)
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'middle')
      .attr('fill', tc.textMid)
      .attr('font-size', '11px')
      .attr('font-weight', 'bold')
      .attr('transform', `rotate(-90, 14, ${margin.top + (nRows * cellSize) / 2})`)
      .text(`${modelA} (${activationTypeA})`)

    // X-axis title
    svg
      .append('text')
      .attr('x', margin.left + (nCols * cellSize) / 2)
      .attr('y', 16)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.textMid)
      .attr('font-size', '11px')
      .attr('font-weight', 'bold')
      .text(`${modelB} (${activationTypeB})`)

    // Color legend
    const legendWidth = 120
    const legendHeight = 10
    const legendX = margin.left + nCols * cellSize - legendWidth
    const legendY = margin.top + nRows * cellSize + 16

    const defs = svg.append('defs')
    const gradient = defs
      .append('linearGradient')
      .attr('id', 'cka-gradient')
      .attr('x1', '0%')
      .attr('x2', '100%')

    gradient
      .selectAll('stop')
      .data(d3.range(0, 1.01, 0.1))
      .enter()
      .append('stop')
      .attr('offset', (d) => `${d * 100}%`)
      .attr('stop-color', (d) => colorScale(d))

    svg
      .append('rect')
      .attr('x', legendX)
      .attr('y', legendY)
      .attr('width', legendWidth)
      .attr('height', legendHeight)
      .style('fill', 'url(#cka-gradient)')

    svg
      .append('text')
      .attr('x', legendX)
      .attr('y', legendY + legendHeight + 12)
      .attr('fill', tc.text)
      .attr('font-size', '8px')
      .text('0.0')

    svg
      .append('text')
      .attr('x', legendX + legendWidth)
      .attr('y', legendY + legendHeight + 12)
      .attr('text-anchor', 'end')
      .attr('fill', tc.text)
      .attr('font-size', '8px')
      .text('1.0')

    svg
      .append('text')
      .attr('x', legendX + legendWidth / 2)
      .attr('y', legendY - 4)
      .attr('text-anchor', 'middle')
      .attr('fill', tc.text)
      .attr('font-size', '8px')
      .text('CKA Similarity')
  }, [ckaMatrix, layersA, layersB, modelA, modelB, activationTypeA, activationTypeB, labelPrefix, tc])

  const isSameModel = modelA === modelB && activationTypeA === activationTypeB

  return (
    <div className={`bg-transparent border border-rule ${className}`}>
      {/* Header */}
      <div className="p-4 border-b border-rule">
        <div className="flex items-center gap-2 mb-1">
          <Grid3x3 className="w-5 h-5" style={{ color: tc.textMid }} />
          <h3 className="text-lg font-medium text-fg tracking-tight">
            {title || 'Layer Similarity Matrix'}
          </h3>
          {ckaMatrix.length > 0 && (ckaMatrix[0]?.length ?? 0) > 0 && (
            <span style={{ display: 'inline-flex', margin: '-0.4rem 0 -0.4rem auto' }}>
              <FigureExport
                filename={`sae-${compares === 'features' ? 'feature' : 'layer'}-similarity-${modelA}-${modelB}`}
                figure={() =>
                  similarityFigure({ ckaMatrix, layersA, layersB, modelA, modelB, activationTypeA, activationTypeB, labelPrefix, compares })
                }
              />
            </span>
          )}
        </div>
        <p className="text-[0.82rem] text-fg">
          {subtitle || (isSameModel
            ? `CKA similarity across layers of ${modelA}`
            : `CKA similarity: ${modelA} vs ${modelB}`)}
        </p>
      </div>

      {/* Matrix */}
      <div className="p-4 overflow-x-auto">
        <svg ref={svgRef} />
      </div>

      {/* Hover info */}
      {hoveredCell && (
        <div className="px-4 pb-3 flex items-center gap-2 text-sm">
          <Info className="w-3.5 h-3.5 text-fg" />
          <span className="text-fg">
            <span style={{ color: tc.textStrong }}>{modelA} {labelPrefix}{hoveredCell.layerA}</span>
            {' vs '}
            <span style={{ color: tc.textStrong }}>{modelB} {labelPrefix}{hoveredCell.layerB}</span>
            {': '}
            <span className="text-fg font-mono">{hoveredCell.value.toFixed(4)}</span>
          </span>
        </div>
      )}

      {/* Interpretation guide */}
      <div className="px-4 pb-4">
        <div className="text-[0.82rem] text-fg space-y-1">
          <p>
            {isSameModel
              ? 'Diagonal values show self-similarity (always 1.0). Off-diagonal shows how similar representations are across layers.'
              : 'Higher values indicate more similar feature representations between the two models at those layers.'}
          </p>
          <p>
            Strong diagonal pattern suggests layer-aligned representations.
            Off-diagonal matches indicate shared concepts at different depths.
          </p>
        </div>
      </div>
    </div>
  )
}
