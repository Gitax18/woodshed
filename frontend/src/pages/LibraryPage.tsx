// The home screen: every song as a paint chip in its own finish.
import { useCallback, useEffect, useState, type DragEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { ApiError, deleteJob, formatTime, listJobs, stageLabel, TERMINAL, type Job } from '../api'
import { AddSong } from '../components/AddSong'
import { Notices } from '../components/Notices'
import { useModels } from '../hooks/useModels'
import { finishFor, finishStyle, forgetFinish, songName } from '../ui/finishes'
import { PlayIcon, TrashIcon } from '../ui/icons'
import { Thumb } from '../ui/Thumb'

interface Practice {
  opened: boolean
  loop: string | null
}

function practice(id: string): Practice {
  try {
    const raw = localStorage.getItem(`gi:player:${id}`)
    const loop = raw ? (JSON.parse(raw) as { loop?: { a: number; b: number } | null }).loop : null
    return { opened: raw !== null, loop: loop ? `Loop ${formatTime(loop.a)}–${formatTime(loop.b)}` : null }
  } catch {
    return { opened: true, loop: null }
  }
}

const day = (iso: string) => {
  const d = new Date(iso)
  const days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(iso).setHours(0, 0, 0, 0)) / 86_400_000)
  if (days <= 0) return 'Today'
  if (days === 1) return 'Yesterday'
  return d.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
}

function Chip({ job, onDelete }: { job: Job; onDelete: (job: Job) => void }) {
  const finish = finishFor(job.id)
  const name = songName(job.filename)
  const done = job.status === 'done'
  const { opened, loop } = practice(job.id)
  const guitar = job.stems?.find((s) => s.name !== 'rest') ?? job.stems?.[0]
  return (
    <li className="chip-card finish" style={finishStyle(finish)}>
      <div className="paint">
        {done && !opened && <span className="new">New</span>}
        {done && (
          <>
            <Thumb url={guitar?.peaks_url ?? null} />
            <span className="disc" aria-hidden="true">
              <PlayIcon />
            </span>
          </>
        )}
        {!done && (
          <div className="paint-state">
            <strong>
              {job.status === 'running'
                ? `${stageLabel(job.stage)} ${Math.round(job.progress * 100)} %`
                : job.status === 'queued'
                  ? 'Waiting to start'
                  : job.status === 'error'
                    ? 'Could not separate'
                    : 'Cancelled'}
            </strong>
            {job.status === 'running' && <progress max={1} value={job.progress} aria-label={`${name} progress`} />}
          </div>
        )}
      </div>
      <div className="chip-info">
        <h2>
          <Link to={`/jobs/${job.id}`}>{name}</Link>
        </h2>
        <p className="chip-facts">
          <span>{formatTime(job.duration_s)}</span>
          <span>{day(job.created_at)}</span>
        </p>
        <div className="chip-foot">
          <p>
            {finish.name}
            {loop && (
              <>
                {' · '}
                <span>{loop}</span>
              </>
            )}
          </p>
          {job.status !== 'running' && (
            <button type="button" className="icon-only" onClick={() => onDelete(job)} aria-label={`Delete ${name}`} title="Delete">
              <TrashIcon />
            </button>
          )}
        </div>
      </div>
    </li>
  )
}

export function LibraryPage() {
  const navigate = useNavigate()
  const { models } = useModels()
  const [jobs, setJobs] = useState<Job[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [dragging, setDragging] = useState(false)

  const refresh = useCallback(() => {
    listJobs()
      .then((next) => {
        setJobs(next)
        setError(null)
      })
      .catch((err) => setError((err as ApiError).message))
  }, [])

  useEffect(() => refresh(), [refresh])

  const anyActive = jobs?.some((j) => !TERMINAL.includes(j.status)) ?? false
  useEffect(() => {
    if (!anyActive) return
    const id = setInterval(refresh, 3000)
    return () => clearInterval(id)
  }, [anyActive, refresh])

  const remove = async (job: Job) => {
    if (!window.confirm(`Delete "${songName(job.filename)}" and its stems?`)) return
    try {
      await deleteJob(job.id)
      localStorage.removeItem(`gi:player:${job.id}`)
      forgetFinish(job.id)
    } catch (err) {
      window.alert((err as ApiError).message)
    }
    refresh()
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) navigate('/add', { state: { file } })
  }

  const shown = jobs?.filter((j) => songName(j.filename).toLowerCase().includes(query.trim().toLowerCase()))
  const hours = models?.limits.ttl_hours ?? 0
  // paint in the order the songs were added, so neighbours differ
  for (const j of [...(jobs ?? [])].reverse()) finishFor(j.id)
  const count = jobs?.length ?? 0

  return (
    <div
      className={dragging ? 'page library dragging' : 'page library'}
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false)
      }}
      onDrop={onDrop}
    >
      <Notices models={models} />
      <div className="library-head">
        <h1>Your songs</h1>
        {count > 0 && (
          <>
            <p className="hint">
              {count} {count === 1 ? 'song' : 'songs'}, kept {hours > 0 ? `for ${hours} hours` : 'until you delete them'}
            </p>
            <input
              type="search"
              className="search"
              placeholder="Search songs"
              aria-label="Search songs"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </>
        )}
      </div>

      {error && (
        <div className="panel">
          <p className="error" role="alert">
            {error}
          </p>
          <button type="button" className="primary" onClick={refresh}>
            Try again
          </button>
        </div>
      )}

      {jobs === null && !error && (
        <ul className="chips" aria-label="Loading your songs">
          {[0, 1, 2].map((i) => (
            <li key={i} className="chip-card skeleton" aria-hidden="true" />
          ))}
        </ul>
      )}

      {jobs?.length === 0 && (
        <div className="empty">
          <p>No songs yet. Add one and Woodshed lifts the guitar out, so you can hear it on its own or play in its place.</p>
          <AddSong models={models} />
        </div>
      )}

      {shown && shown.length > 0 && (
        <ul className="chips">
          {shown.map((job) => (
            <Chip key={job.id} job={job} onDelete={(j) => void remove(j)} />
          ))}
        </ul>
      )}

      {count > 0 && shown?.length === 0 && (
        <p className="panel">
          No song matches “{query}”.{' '}
          <button type="button" className="link-btn" onClick={() => setQuery('')}>
            Clear search
          </button>
        </p>
      )}

      {count > 0 && <p className="hint">You can also drop an audio file anywhere on this page. Looking for how to practise? <Link to="/help">Help</Link></p>}
    </div>
  )
}
