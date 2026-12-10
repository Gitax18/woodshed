import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import {
  ApiError,
  createJob,
  deleteJob,
  formatTime,
  getModels,
  importZip,
  listJobs,
  stageLabel,
  TERMINAL,
  type Job,
  type ModelsInfo,
  type OptionName,
  type Options,
  type UploadHandle,
} from '../api'

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.mp4']

const OPTION_TEXT: Record<OptionName, { label: string; help: string }> = {
  guitar: { label: 'Guitar', help: 'All guitars in one stem' },
  ukulele: { label: 'Ukulele', help: 'Experimental (SAM Audio)' },
  split: { label: 'Split electric / acoustic', help: 'Two extra guitar stems (SAM Audio)' },
  hq: { label: 'HQ guitar', help: 'Two models averaged: slower, sometimes cleaner' },
  preclean: { label: 'Remove vocals first', help: 'Helps when vocals bleed into the guitar' },
}

export function checkAudioFile(file: File, models: ModelsInfo | null): string | null {
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()
  if (!AUDIO_EXTENSIONS.includes(ext)) return `${file.name}: use MP3, WAV, FLAC or M4A.`
  const max = models?.limits.max_upload_mb ?? 100
  if (file.size > max * 1024 * 1024) return `${file.name} is larger than ${max} MB.`
  return null
}

function errorText(err: unknown): string {
  return err instanceof ApiError ? err.message : String(err)
}

export function UploadPage() {
  const navigate = useNavigate()
  const [models, setModels] = useState<ModelsInfo | null>(null)
  const [modelsError, setModelsError] = useState<string | null>(null)
  const [options, setOptions] = useState<Options>({ guitar: true, ukulele: false, split: false, hq: false, preclean: false })
  const [file, setFile] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState<{ what: 'song' | 'zip'; progress: number; handle: UploadHandle } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [jobs, setJobs] = useState<Job[] | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const zipInput = useRef<HTMLInputElement>(null)

  useEffect(() => {
    getModels()
      .then((m) => {
        setModels(m)
        setOptions((o) => {
          const next = { ...o, ...m.defaults }
          for (const k of Object.keys(next) as OptionName[]) if (!m.options[k]?.available) next[k] = false
          return next
        })
      })
      .catch((err) => setModelsError(errorText(err)))
  }, [])

  const refreshJobs = useCallback(() => {
    listJobs()
      .then(setJobs)
      .catch(() => setJobs((j) => j ?? []))
  }, [])

  useEffect(() => {
    refreshJobs()
  }, [refreshJobs])

  const anyActive = jobs?.some((j) => !TERMINAL.includes(j.status)) ?? false
  useEffect(() => {
    if (!anyActive) return
    const id = setInterval(refreshJobs, 3000)
    return () => clearInterval(id)
  }, [anyActive, refreshJobs])

  const choose = (f: File | undefined | null) => {
    if (!f) return
    setError(null)
    setFile(f)
  }

  const setOption = (name: OptionName, value: boolean) => {
    setError(null)
    setOptions((o) => {
      const next = { ...o, [name]: value }
      if (name === 'guitar' && !value) next.split = false // the split needs the guitar stem
      return next
    })
  }

  const fileError = file ? checkAudioFile(file, models) : null
  const optionError = !options.guitar && !options.ukulele ? 'Choose at least Guitar or Ukulele.' : null

  const start = async (e: FormEvent) => {
    e.preventDefault()
    if (!file || optionError || fileError) return
    setError(null)
    const handle = createJob(file, options, (p) => setUpload((u) => (u ? { ...u, progress: p } : u)))
    setUpload({ what: 'song', progress: 0, handle })
    try {
      const job = await handle.promise
      navigate(`/jobs/${job.id}`)
    } catch (err) {
      setError(errorText(err))
      setUpload(null)
    }
  }

  const startImport = async (f: File | undefined) => {
    if (!f) return
    setError(null)
    const handle = importZip(f, (p) => setUpload((u) => (u ? { ...u, progress: p } : u)))
    setUpload({ what: 'zip', progress: 0, handle })
    try {
      const job = await handle.promise
      navigate(`/jobs/${job.id}`)
    } catch (err) {
      setError(errorText(err))
      setUpload(null)
    } finally {
      if (zipInput.current) zipInput.current.value = ''
    }
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f?.name.toLowerCase().endsWith('.zip')) void startImport(f)
    else choose(f)
  }

  const remove = async (job: Job) => {
    if (!window.confirm(`Delete "${job.filename}" and its stems?`)) return
    try {
      await deleteJob(job.id)
    } catch (err) {
      window.alert(errorText(err))
    }
    refreshJobs()
  }

  const busy = upload !== null
  const samReason = models && !models.sam.available ? models.sam.reason : null

  return (
    <div className="page upload-page">
      {models?.fake && (
        <p className="notice" role="status">
          Stand-in models are running (<code>make dev-fake</code>): the stems are simple filters, good for trying the app,
          not for practice.
        </p>
      )}
      {models && models.missing_weights.length > 0 && !models.fake && (
        <p className="notice notice-warn" role="status">
          Model weights are missing ({models.missing_weights.join(', ')}): run <code>make fetch-models</code>, or
          separate on Colab and import the zip below.
        </p>
      )}
      {modelsError && (
        <p className="error" role="alert">
          {modelsError}
        </p>
      )}

      <form className="card" onSubmit={start} aria-labelledby="upload-title">
        <h1 id="upload-title">Separate a song</h1>
        <div
          className={dragging ? 'dropzone dropzone-active' : 'dropzone'}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => fileInput.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              fileInput.current?.click()
            }
          }}
          role="button"
          tabIndex={0}
          aria-describedby="dropzone-help"
        >
          {file ? (
            <span className="file-name">{file.name}</span>
          ) : (
            <span>
              <strong>Drop a song here</strong> or click to choose
            </span>
          )}
          <span id="dropzone-help" className="hint">
            MP3, WAV, FLAC or M4A · up to {models?.limits.max_upload_mb ?? 100} MB and{' '}
            {Math.round((models?.limits.max_duration_s ?? 600) / 60)} minutes
          </span>
          <input
            ref={fileInput}
            type="file"
            accept={AUDIO_EXTENSIONS.join(',') + ',audio/*'}
            hidden
            data-testid="song-input"
            onChange={(e) => choose(e.target.files?.[0])}
          />
        </div>

        <fieldset className="options">
          <legend>Stems</legend>
          {(Object.keys(OPTION_TEXT) as OptionName[]).map((name) => {
            const info = models?.options[name]
            const unavailable = info ? !info.available : false
            const needsGuitar = name === 'split' && !options.guitar
            return (
              <label key={name} className={unavailable ? 'option option-off' : 'option'}>
                <input
                  type="checkbox"
                  name={name}
                  checked={options[name]}
                  disabled={busy || unavailable || needsGuitar}
                  onChange={(e) => setOption(name, e.target.checked)}
                />
                <span className="option-text">
                  <span className="option-label">
                    {OPTION_TEXT[name].label}
                    {name === 'ukulele' && <span className="badge">experimental</span>}
                  </span>
                  <span className="hint">
                    {!unavailable
                      ? OPTION_TEXT[name].help
                      : name === 'hq'
                        ? 'Turned off: it did not beat the single model in testing'
                        : 'Not available here'}
                  </span>
                </span>
              </label>
            )
          })}
          {samReason && (
            <p className="hint sam-reason" data-testid="sam-reason">
              Ukulele and the split need SAM Audio. {samReason}
            </p>
          )}
          <p className="hint">You always get a “rest of the mix” backing track too.</p>
        </fieldset>

        {fileError && <p className="error">{fileError}</p>}
        {optionError && <p className="error">{optionError}</p>}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}

        {upload ? (
          <div className="upload-progress">
            <progress max={1} value={upload.progress} aria-label="Upload progress" />
            <span>
              Uploading {upload.what === 'zip' ? 'the zip' : 'the song'}… {Math.round(upload.progress * 100)} %
            </span>
            <button type="button" className="link-btn" onClick={() => upload.handle.abort()}>
              cancel
            </button>
          </div>
        ) : (
          <button type="submit" className="primary" disabled={!file || !!optionError || !!fileError}>
            Separate
          </button>
        )}
      </form>

      <section className="card import-card" aria-labelledby="import-title">
        <h2 id="import-title">Import a Colab result</h2>
        <p className="hint">
          Stems separated on Google Colab (<code>notebooks/colab.ipynb</code>) or with <code>gi separate --zip</code>: pick
          the song's <code>.zip</code> and it opens in the player. Up to {models?.limits.max_import_mb ?? 2048} MB.
        </p>
        <button type="button" disabled={busy} onClick={() => zipInput.current?.click()}>
          Choose a .zip…
        </button>
        <input
          ref={zipInput}
          type="file"
          accept=".zip,application/zip"
          hidden
          data-testid="zip-input"
          onChange={(e) => void startImport(e.target.files?.[0])}
        />
      </section>

      <section className="card" aria-labelledby="jobs-title">
        <h2 id="jobs-title">Recent songs</h2>
        {jobs === null ? (
          <p className="hint">Loading…</p>
        ) : jobs.length === 0 ? (
          <p className="hint">Nothing yet. Songs and their stems are kept for {models?.limits.ttl_hours ?? 24} hours.</p>
        ) : (
          <ul className="job-list">
            {jobs.map((job) => (
              <li key={job.id}>
                <Link to={`/jobs/${job.id}`} className="job-link">
                  <span className="job-name">{job.filename}</span>
                  <span className="hint">
                    {formatTime(job.duration_s)}
                    {job.source === 'import' ? ' · imported' : ''}
                  </span>
                </Link>
                <span className={`status status-${job.status}`}>
                  {job.status === 'running' ? `${stageLabel(job.stage)} ${Math.round(job.progress * 100)} %` : job.status}
                </span>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => void remove(job)}
                  disabled={job.status === 'running'}
                  aria-label={`Delete ${job.filename}`}
                >
                  delete
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  )
}
