// Chords of one job: read what is saved, ask for them, and poll while the worker is busy with them.
import { useCallback, useEffect, useState } from 'react'
import { getChords, requestChords, type ApiError, type ChordsInfo } from '../api'

const POLL_MS = 1000

export function useChords(id: string) {
  const [info, setInfo] = useState<ChordsInfo | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(
    async (call: (id: string) => Promise<ChordsInfo>) => {
      try {
        setError(null)
        setInfo(await call(id))
      } catch (err) {
        setError((err as ApiError).message)
      }
    },
    [id],
  )

  useEffect(() => {
    setInfo(null)
    void load(getChords)
  }, [load])

  const pending = info?.status === 'queued' || info?.status === 'running'
  useEffect(() => {
    if (!pending) return
    const t = setTimeout(() => void load(getChords), POLL_MS)
    return () => clearTimeout(t)
  }, [pending, info, load])

  return {
    info,
    error,
    find: () => void load(requestChords),
    reload: () => void load(getChords),
  }
}
