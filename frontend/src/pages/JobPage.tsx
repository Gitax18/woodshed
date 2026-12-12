import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { ApiError, cancelJob, deleteJob, retryJob, formatTime, stageLabel, stemLabel, type Job } from '../api'
import { Player } from '../components/Player'
import { useJob } from '../hooks/useJob'
import { finishFor, finishStyle, forgetFinish, songName } from '../ui/finishes'
import { BackIcon, TrashIcon } from '../ui/icons'

function optionSummary(job: Job): string {
  const o = job.options
  const parts = [o.guitar && (o.split ? 'guitar (electric + acoustic)' : 'guitar'), o.ukulele && 'ukulele']
  const extras = [o.hq && 'HQ', o.preclean && 'vocals removed first']
  return [parts.filter(Boolean).join(' + ') || job.stems.map((s) => stemLabel(s.name)).join(', '), ...extras.filter(Boolean)]
    .filter(Boolean)
    .join(' · ')
}

/** What went wrong and what to do, in place of the raw error the worker stored. */
function explain(error: string): string {
  if (/out of memory|ran out of memory/i.test(error)) return 'Your computer ran out of memory. Close other apps, then try again.'
  if (/checkpoint|weights|\.ckpt|\.yaml/i.test(error)) return 'The separation model is missing. Run the model download step from the setup guide, then try again.'
  if (/ffmpeg|ffprobe|decode|corrupt|no audio/i.test(error)) return 'This file could not be read. Try another copy of the song, or save it as WAV.'
  return 'Something went wrong while separating. Try again; if it keeps happening, the details below say why.'
}

export function JobPage() {
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const { job, error, setJob, refresh } = useJob(id)
  const [actionError, setActionError] = useState<string | null>(null)
  const [waitedLong, setWaitedLong] = useState(false)
  const queued = job?.status === 'queued'
  useEffect(() => {
    setWaitedLong(false)
    if (!queued) return
    const t = setTimeout(() => setWaitedLong(true), 5000)
    return () => clearTimeout(t)
  }, [queued])

  const title = job ? songName(job.filename) : null
  useEffect(() => {
    document.title = title ? `${title} · Woodshed` : 'Woodshed'
    return () => {
      document.title = 'Woodshed'
    }
  }, [title])

  if (error) {
    return (
      <div className="page narrow">
        <div className="panel">
          <h1>{error.status === 404 ? 'Song not found' : 'Something went wrong'}</h1>
          <p>{error.status === 404 ? 'It may have been deleted.' : error.message}</p>
          <div className="card-actions">
            {error.status !== 404 && (
              <button type="button" className="primary" onClick={() => void refresh()}>
                Try again
              </button>
            )}
            <Link to="/" className="button">
              Your songs
            </Link>
          </div>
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

  const retry = async () => {
    try {
      setActionError(null)
      setJob(await retryJob(job.id))
    } catch (err) {
      setActionError((err as ApiError).message)
    }
  }

  const remove = async () => {
    if (!window.confirm(`Delete "${songName(job.filename)}" and its stems?`)) return
    try {
      await deleteJob(job.id)
      localStorage.removeItem(`gi:player:${job.id}`)
      forgetFinish(job.id)
      navigate('/')
    } catch (err) {
      setActionError((err as ApiError).message)
    }
  }

  const active = job.status === 'queued' || job.status === 'running'

  return (
    <div className="page job-page finish" style={finishStyle(finishFor(job.id))}>
      <div className="song-head">
        <Link to="/" className="back">
          <BackIcon />
          Your songs
        </Link>
        <div className="song-title">
          <h1>{songName(job.filename)}</h1>
          {!active && (
            <button type="button" className="on-paint" onClick={() => void remove()}>
              <TrashIcon />
              Delete
            </button>
          )}
        </div>
        <p>
          {formatTime(job.duration_s)} · {optionSummary(job)}
          {job.source === 'import' && ' · imported'}
          {job.result?.fake && ' · stand-in models'}
          {job.status === 'done' && job.expires_at && ` · kept until ${new Date(job.expires_at).toLocaleString()}`}
        </p>
      </div>

      {actionError && (
        <p className="error" role="alert">
          {actionError}
        </p>
      )}

      {active && (
        <div className="panel progress-card" aria-live="polite">
          <div className="progress-line">
            <span data-testid="stage">
              {job.cancel_requested ? 'Cancelling…' : job.status === 'queued' ? 'Waiting to start' : stageLabel(job.stage)}
            </span>
            <span>{Math.round(job.progress * 100)} %</span>
          </div>
          <progress max={1} value={job.progress} aria-label="Separation progress" />
          {job.status === 'queued' && waitedLong && (
            <p className="hint">
              Songs are separated one at a time. If none is running and this does not move, restart Guitar Isolator.
            </p>
          )}
          <button type="button" onClick={() => void cancel()} disabled={job.cancel_requested}>
            Cancel
          </button>
        </div>
      )}

      {job.status === 'error' && (
        <div className="panel">
          <h2>Separation failed</h2>
          <p className="error">{explain(job.error ?? '')}</p>
          <div className="card-actions">
            <button type="button" className="primary" onClick={() => void retry()}>
              Try again
            </button>
            <Link to="/add" className="button">
              Try another song
            </Link>
          </div>
          <details>
            <summary>Technical details</summary>
            <p className="hint">{job.error}</p>
            <p className="hint">
              The full log is in <code>data/jobs/{job.id}/worker.log</code>.
            </p>
          </details>
        </div>
      )}

      {job.status === 'cancelled' && (
        <div className="panel">
          <h2>Cancelled</h2>
          <p className="hint">Your upload is still here.</p>
          <div className="card-actions">
            <button type="button" className="primary" onClick={() => void retry()}>
              Try again
            </button>
            <Link to="/add" className="button">
              Add another song
            </Link>
          </div>
        </div>
      )}

      {job.status === 'done' && <Player job={job} />}
    </div>
  )
}
