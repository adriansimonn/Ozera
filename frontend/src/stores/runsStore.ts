/**
 * Stored runs across pages, in memory only: which run each page had open (so coming back to a
 * page in the same session shows it again; a fresh visit opens nothing), and a counter that
 * moves whenever the account's runs change, which the pages' Runs lists reload on (another does
 * the same for saved inputs and the pickers that list them).
 */

import { create } from 'zustand'
import type { RunPage } from '../lib/runs'

interface RunsState {
  /** The run open on each page, by its ID */
  open: Partial<Record<RunPage, string>>
  setOpen: (page: RunPage, id: string | null) => void
  /** Moves when a run was made, saved, renamed or deleted */
  changed: number
  touch: () => void
  /** Moves when a saved input was saved, renamed or deleted: the pickers' lists reload on it */
  inputsChanged: number
  touchInputs: () => void
}

export const useRunsStore = create<RunsState>()((set) => ({
  open: {},
  setOpen: (page, id) =>
    set((s) => {
      if ((s.open[page] ?? null) === id) return s
      const open = { ...s.open }
      if (id) open[page] = id
      else delete open[page]
      return { open }
    }),
  changed: 0,
  touch: () => set((s) => ({ changed: s.changed + 1 })),
  inputsChanged: 0,
  touchInputs: () => set((s) => ({ inputsChanged: s.inputsChanged + 1 })),
}))
