// Typed client for the backend API (backend/app/api). Errors from the server look like
// {"detail": {"code": "too_long", "message": "..."}} and become ApiError(status, code, message).

export type JobStatus = 'queued' | 'running' | 'done' | 'error' | 'cancelled'
export const TERMINAL: readonly JobStatus[] = ['done', 'error', 'cancelled']

export interface Stem {
  name: string
  peak_abs: number | null
  clipped: boolean
  wav_url: string
  mp3_url: string | null
  peaks_url: string | null
}

export interface Job {
  id: string
  status: JobStatus
  stage: string
  progress: number
  error: string | null
  cancel_requested: boolean
  filename: string
  duration_s: number | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  expires_at: string | null // null: kept until deleted
  events_url: string
  stems: Stem[]
  downloads: { wav?: string; mp3?: string }
  result?: {
    processed_s: number | null
    total_s: number | null
    rtf: number | null
    fake: boolean | null
    partition_error: number | null
  }
}

export interface ModelsInfo {
  fake: boolean
  missing_weights: string[]
  limits: { max_upload_mb: number; max_duration_s: number; ttl_hours: number }
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string

  constructor(status: number, code: string, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

/** Turn an error response body into an ApiError. Accepts our {detail:{code,message}}, FastAPI's
 *  {detail: "..."} and anything else (non-JSON proxy pages, empty bodies). */
export function parseError(status: number, body: string): ApiError {
  let detail: unknown
  try {
    detail = (JSON.parse(body) as { detail?: unknown }).detail
  } catch {
    detail = undefined
  }
  if (detail && typeof detail === 'object' && 'message' in detail) {
    const d = detail as { code?: unknown; message?: unknown }
    return new ApiError(status, String(d.code ?? 'error'), String(d.message))
  }
  if (typeof detail === 'string') return new ApiError(status, 'error', detail)
  if (status === 0) return new ApiError(0, 'network', 'Could not reach Woodshed. Check that it is still running, then try again.')
  if (status === 413) return new ApiError(413, 'too_large', 'The file is too large.')
  return new ApiError(status, 'error', `The server answered HTTP ${status}.`)
}

async function request<T>(method: string, url: string): Promise<T> {
  let resp: Response
  try {
    resp = await fetch(url, { method, headers: { Accept: 'application/json' } })
  } catch {
    throw parseError(0, '')
  }
  if (!resp.ok) throw parseError(resp.status, await resp.text())
  return (resp.status === 204 ? undefined : await resp.json()) as T
}

export const getModels = () => request<ModelsInfo>('GET', '/api/models')
export const listJobs = async () => (await request<{ jobs: Job[] }>('GET', '/api/jobs?limit=200')).jobs
export const getJob = (id: string) => request<Job>('GET', `/api/jobs/${encodeURIComponent(id)}`)
export const cancelJob = (id: string) => request<Job>('POST', `/api/jobs/${encodeURIComponent(id)}/cancel`)
export const retryJob = (id: string) => request<Job>('POST', `/api/jobs/${encodeURIComponent(id)}/retry`)
export const deleteJob = (id: string) => request<void>('DELETE', `/api/jobs/${encodeURIComponent(id)}`)

export interface UploadHandle {
  promise: Promise<Job>
  abort: () => void
}

/** Upload a song, reporting progress (fetch can't). onProgress gets 0..1. */
export function createJob(file: File, onProgress?: (fraction: number) => void): UploadHandle {
  const form = new FormData()
  form.append('file', file)
  const xhr = new XMLHttpRequest()
  const promise = new Promise<Job>((resolve, reject) => {
    xhr.open('POST', '/api/jobs')
    xhr.setRequestHeader('Accept', 'application/json')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as Job)
        } catch {
          reject(new ApiError(xhr.status, 'error', 'The server sent an unreadable answer.'))
        }
      } else {
        reject(parseError(xhr.status, xhr.responseText))
      }
    }
    xhr.onerror = () => reject(parseError(0, ''))
    xhr.onabort = () => reject(new ApiError(0, 'aborted', 'Upload cancelled.'))
    xhr.send(form)
  })
  return { promise, abort: () => xhr.abort() }
}

// --- display helpers ---------------------------------------------------------------------------

const STEM_LABELS: Record<string, string> = {
  guitar: 'Guitar',
  rest: 'Rest of the mix',
}

const STAGE_LABELS: Record<string, string> = {
  '': 'Waiting to start',
  starting: 'Starting',
  decoding: 'Reading the file',
  guitar: 'Separating guitar',
  encoding: 'Writing stems',
  done: 'Done',
  cancelled: 'Cancelled',
}

export const stemLabel = (name: string) => STEM_LABELS[name] ?? name
export const stageLabel = (stage: string) => STAGE_LABELS[stage] ?? stage.replace(/_/g, ' ')

export function formatTime(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '–:––'
  const s = Math.floor(seconds)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

// --- chords of the guitar stem (backend/app/api/chords.py) ---------------------------------------

export interface ChordSegment {
  start: number
  end: number
  kind: 'chord' | 'none' | 'silent' // none: playing, but no chord; silent: no guitar
  chord: string | null // e.g. "A:min7", "G:maj/3"
  score?: number // the model's own probability, uncalibrated; absent for silence
  triad_score?: number
  level?: 'high' | 'medium' | 'low'
  alt?: { chord: string | null; score: number }
}

export interface ChordsInfo {
  status: 'none' | 'queued' | 'running' | 'done' | 'error'
  available: boolean // false: the optional `chords` extra is not installed
  error: string | null
  result: { fake: boolean; duration_s: number; segments: ChordSegment[] } | null
}

const chordsUrl = (id: string) => `/api/jobs/${encodeURIComponent(id)}/chords`
export const getChords = (id: string) => request<ChordsInfo>('GET', chordsUrl(id))
export const requestChords = (id: string) => request<ChordsInfo>('POST', chordsUrl(id))
