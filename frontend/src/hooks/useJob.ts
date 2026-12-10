// A job and its live progress: GET /api/jobs/{id}, then Server-Sent Events from /events until it ends.
import { useCallback, useEffect, useState } from 'react'
import { ApiError, getJob, TERMINAL, type Job } from '../api'

export interface JobState {
  job: Job | null
  error: ApiError | null
  setJob: (job: Job) => void
  refresh: () => Promise<void>
}

export function useJob(id: string, EventSourceImpl?: typeof EventSource): JobState {
  const [job, setJob] = useState<Job | null>(null)
  const [error, setError] = useState<ApiError | null>(null)

  const refresh = useCallback(async () => {
    try {
      setJob(await getJob(id))
      setError(null)
    } catch (err) {
      setError(err as ApiError)
    }
  }, [id])

  useEffect(() => {
    setJob(null)
    setError(null)
    void refresh()
  }, [refresh])

  const terminal = job ? TERMINAL.includes(job.status) : true
  useEffect(() => {
    if (terminal) return
    const ES = EventSourceImpl ?? globalThis.EventSource
    const es = new ES(`/api/jobs/${encodeURIComponent(id)}/events`)
    let reconnecting = false
    es.addEventListener('progress', (e) => {
      const d = JSON.parse((e as MessageEvent<string>).data) as Pick<Job, 'status' | 'stage' | 'progress'>
      setJob((j) => (j ? { ...j, status: d.status, stage: d.stage, progress: d.progress } : j))
      if (reconnecting) {
        reconnecting = false
        void refresh() // we may have missed a cancel request while disconnected
      }
    })
    es.addEventListener('done', (e) => {
      setJob(JSON.parse((e as MessageEvent<string>).data) as Job)
      es.close()
    })
    es.addEventListener('cancelled', () => {
      es.close()
      void refresh()
    })
    es.addEventListener('error', (e) => {
      if (e instanceof MessageEvent && e.data) {
        // the job failed (our `event: error`), not the connection
        es.close()
        void refresh()
      } else {
        reconnecting = true // connection dropped: EventSource retries by itself (retry: 2000)
      }
    })
    return () => es.close()
  }, [id, terminal, refresh, EventSourceImpl])

  return { job, error, setJob, refresh }
}
