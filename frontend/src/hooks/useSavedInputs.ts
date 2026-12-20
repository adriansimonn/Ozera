/**
 * The user's saved inputs of one kind (or of every kind), newest first. The list reloads when
 * one is saved, renamed or deleted anywhere in the app.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { inputsClient } from '../api/client'
import { useAuthStore } from '../stores/authStore'
import { useRunsStore } from '../stores/runsStore'
import type { InputKind, SavedInput } from '../types/inputs'

export function useSavedInputs(kind?: InputKind) {
  const { isAuthenticated } = useAuthStore()
  const changed = useRunsStore((s) => s.inputsChanged)
  const [inputs, setInputs] = useState<SavedInput[]>([])
  const [loaded, setLoaded] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Only the latest request's answer is shown
  const latest = useRef(0)

  const load = useCallback(async (): Promise<SavedInput[]> => {
    const request = ++latest.current
    try {
      const list = await inputsClient.list(kind)
      if (request === latest.current) {
        setInputs(list)
        setLoaded(true)
        setError(null)
      }
      return list
    } catch (err) {
      if (request === latest.current) setError(err instanceof Error ? err.message : 'Couldn’t load your saved inputs')
      return []
    }
  }, [kind])

  useEffect(() => {
    if (isAuthenticated) {
      load()
    } else {
      latest.current++
      setInputs([])
      setLoaded(false)
    }
  }, [isAuthenticated, load, changed])

  return {
    inputs,
    loaded,
    error,
    /** Reads the list again and returns it */
    reload: load,
    rename: (input: SavedInput, name: string) => inputsClient.rename(input.id, name),
    remove: (input: SavedInput) => inputsClient.delete(input.id),
  }
}

export type SavedInputs = ReturnType<typeof useSavedInputs>
