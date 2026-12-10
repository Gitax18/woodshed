import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { ApiError, cancelJob, deleteJob, formatTime, stageLabel, stemLabel, type Job } from '../api'
import { Player } from '../components/Player'
import { useJob } from '../hooks/useJob'

function optionSummary(job: Job): string {
  const o = job.options
  const parts = [o.guitar && (o.split ? 'guitar (electric + acoustic)' : 'guitar'), o.ukulele && 'ukulele']
  const extras = [o.hq && 'HQ', o.preclean && 'vocals removed first']
  return [parts.filter(Boolean).join(' + ') || job.stems.map((s) => stemLabel(s.name)).join(', '), ...extras.filter(Boolean)]
    .filter(Boolean)
    .join(' · ')
}

function expiresIn(iso: string): string {
  const hours = (new Date(iso).getTime() - Date.now()) / 3_600_000
  if (hours <= 0) return 'soon'
  return hours < 1 ? `in ${Math.max(1, Math.round(hours * 60))} min` : `in ${Math.round(hours)} h`
}

export function JobPage() {
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const { job, error, setJob } = useJob(id)
  const [actionError, setActionError] = useState<string | null>(null)
  const [waitedLong, setWaitedLong] = useState(false)
  const queued = job?.status === 'queued'
  useEffect(() => {
    setWaitedLong(false)
    if (!queued) return
    const t = setTimeout(() => setWaitedLong(true), 5000)
    return () => clearTimeout(t)
  }, [queued])

  if (error) {
    return (
      <div className="page">
        <div className="card">
          <h1>{error.status === 404 ? 'Song not found' : 'Something went wrong'}</h1>
          <p>{error.status === 404 ? 'It may have expired: songs are kept for a day.' : error.message}</p>
          <Link to="/" className="button">
            Separate a song
          </Link>
        </div>
      </div>
    )
  }
  if (!job) return <p className="page hint">Loading…</p>

  const cancel = async () => {
    try {
      setJob(await cancelJob(job.id))
    } catch (err) {
      setActionError((err as ApiError).message)
    }
  }

  const remove = async () => {
    if (!window.confirm(`Delete "${job.filename}" and its stems?`)) return
    try {
      await deleteJob(job.id)
      navigate('/')
    } catch (err) {
      setActionError((err as ApiError).message)
    }
  }

  const active = job.status === 'queued' || job.status === 'running'

  return (
    <div className="page job-page">
      <div className="job-header">
        <div>
          <h1 className="job-title">{job.filename}</h1>
          <p className="hint">
            {formatTime(job.duration_s)} · {optionSummary(job)}
            {job.source === 'import' && ' · imported'}
            {job.result?.fake && ' · stand-in models'}
            {job.status === 'done' && ` · kept until ${new Date(job.expires_at).toLocaleString()} (${expiresIn(job.expires_at)})`}
          </p>
        </div>
        {!active && (
          <button type="button" className="link-btn danger" onClick={() => void remove()}>
            Delete
          </button>
        )}
      </div>

      {actionError && (
        <p className="error" role="alert">
          {actionError}
        </p>
      )}

      {active && (
        <div className="card progress-card" aria-live="polite">
          <div className="progress-line">
            <span data-testid="stage">
              {job.cancel_requested ? 'Cancelling…' : job.status === 'queued' ? 'Waiting for the worker' : stageLabel(job.stage)}
            </span>
            <span>{Math.round(job.progress * 100)} %</span>
          </div>
          <progress max={1} value={job.progress} aria-label="Separation progress" />
          {job.status === 'queued' && waitedLong && (
            <p className="hint">
              Jobs run one at a time. If nothing happens, check that the worker is running (<code>make dev</code> starts
              it).
            </p>
          )}
          <button type="button" onClick={() => void cancel()} disabled={job.cancel_requested}>
            Cancel
          </button>
        </div>
      )}

      {job.status === 'error' && (
        <div className="card">
          <h2>Separation failed</h2>
          <p className="error">{job.error}</p>
          <p className="hint">
            The full traceback is in <code>data/jobs/{job.id}/worker.log</code>.
          </p>
          <Link to="/" className="button">
            Try another song
          </Link>
        </div>
      )}

      {job.status === 'cancelled' && (
        <div className="card">
          <h2>Cancelled</h2>
          <Link to="/" className="button">
            Separate a song
          </Link>
        </div>
      )}

      {job.status === 'done' && <Player job={job} />}
    </div>
  )
}
