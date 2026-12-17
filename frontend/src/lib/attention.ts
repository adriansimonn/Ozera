/**
 * A stored generation's attention, one part per layer (backend core/runs/codec.py), as the
 * browser gets it from the part's signed URL (the gzip already inflated): a 20-byte header,
 * then the low byte of every float16 value, then the high byte of every value. A causal
 * model's part holds each head's lower triangle only; everything above the diagonal is zero.
 */

import type { TensorData, TensorStats } from '../types/model'

const HEADER_BYTES = 20
// "OZAT", read as a little-endian uint32
const MAGIC = 0x54415a4f
const LAYOUT_TRIANGLE = 0
const DTYPE_FLOAT16 = 1

// 2^(exponent - 15) / 1024 for each float16 exponent: a value is sign × SCALE[e] × (1024 + fraction)
const SCALE = Array.from({ length: 32 }, (_, exponent) => 2 ** (exponent - 25))

function half(bits: number): number {
  const exponent = (bits >> 10) & 0x1f
  const fraction = bits & 0x3ff
  const sign = bits & 0x8000 ? -1 : 1
  if (exponent === 0) return sign * SCALE[1] * fraction
  if (exponent === 31) return fraction ? NaN : sign * Infinity
  return sign * SCALE[exponent] * (1024 + fraction)
}

/** A layer's attention weights as the views read them: [1, heads, tokens, tokens]. */
export function decodeAttention(buffer: ArrayBuffer, stats?: Partial<TensorStats>): TensorData {
  const view = new DataView(buffer)
  if (buffer.byteLength < HEADER_BYTES || view.getUint32(0, true) !== MAGIC || view.getUint8(4) !== 1 || view.getUint8(6) !== DTYPE_FLOAT16) {
    throw new Error('Unreadable attention data')
  }
  const triangle = view.getUint8(5) === LAYOUT_TRIANGLE
  const heads = view.getUint32(8, true)
  const rows = view.getUint32(12, true)
  const cols = view.getUint32(16, true)
  const count = heads * (triangle ? (rows * (rows + 1)) / 2 : rows * cols)
  if (buffer.byteLength !== HEADER_BYTES + 2 * count) throw new Error('Unreadable attention data')
  const low = new Uint8Array(buffer, HEADER_BYTES, count)
  const high = new Uint8Array(buffer, HEADER_BYTES + count, count)

  let at = 0
  const values: number[][][] = []
  for (let h = 0; h < heads; h++) {
    const matrix: number[][] = []
    for (let i = 0; i < rows; i++) {
      const row = new Array<number>(cols).fill(0)
      const filled = triangle ? i + 1 : cols
      for (let j = 0; j < filled; j++, at++) row[j] = half(low[at] | (high[at] << 8))
      matrix.push(row)
    }
    values.push(matrix)
  }
  return {
    values: [values],
    shape: [1, heads, rows, cols],
    dtype: 'float32',
    mean: stats?.mean ?? 0,
    std: stats?.std ?? 0,
    min: stats?.min ?? 0,
    max: stats?.max ?? 1,
  }
}
