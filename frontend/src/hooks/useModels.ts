import { useEffect, useState } from 'react'
import { getModels, type ApiError, type ModelsInfo } from '../api'

export function useModels() {
  const [models, setModels] = useState<ModelsInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    getModels()
      .then(setModels)
      .catch((err) => setError((err as ApiError).message))
  }, [])
  return { models, error }
}
