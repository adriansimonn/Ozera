/**
 * Saved inputs as lists name and describe them (types/inputs.ts).
 */

import type { InputKind, SavedInput } from '../types/inputs'

/** What each kind is called on a button ("Save dataset") and in a list's heading */
export const INPUT_NOUNS: Record<InputKind, string> = { dataset: 'dataset', pairs: 'pairs', texts: 'texts', concept: 'concept' }

export const INPUT_LABELS: Record<InputKind, string> = { dataset: 'Dataset', pairs: 'Pairs', texts: 'Texts', concept: 'Concept' }

const count = (value: unknown): number => (typeof value === 'number' && Number.isFinite(value) ? value : 0)

/** The line a list prints beside a saved input's name: what it holds. */
export function inputLine(input: SavedInput): string {
  const meta = input.meta
  if (input.kind === 'dataset') return `${count(meta.rows).toLocaleString()} examples`
  if (input.kind === 'pairs') return `${count(meta.pairs).toLocaleString()} pairs`
  if (input.kind === 'texts') return `${count(meta.texts).toLocaleString()} texts`
  return `${count(meta.values)} × ${count(meta.templates)}`
}

/** A saved dataset's two label names, label 0's first. */
export function datasetLabels(input: SavedInput): [string, string] {
  const names = input.meta.label_names
  return Array.isArray(names) && names.length === 2 ? [String(names[0]), String(names[1])] : ['0', '1']
}

/** A saved input by its name, whatever its case (the assistant names one this way). */
export function findInput(inputs: SavedInput[], name: string): SavedInput | null {
  const wanted = name.trim().toLowerCase()
  return inputs.find((input) => input.name.toLowerCase() === wanted) ?? null
}
