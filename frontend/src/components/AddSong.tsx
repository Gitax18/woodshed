// The upload form: on the Add page, and on the library while it is still empty.
import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { ApiError, createJob, type ModelsInfo, type UploadHandle } from '../api'
import { UploadIcon } from '../ui/icons'

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.mp4']

function checkAudioFile(file: File, models: ModelsInfo | null): string | null {
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()
  if (!AUDIO_EXTENSIONS.includes(ext)) return `${file.name}: use MP3, WAV, FLAC or M4A.`
  const max = models?.limits.max_upload_mb ?? 100
  if (file.size > max * 1024 * 1024) return `${file.name} is larger than ${max} MB.`
  return null
}

function errorText(err: unknown): string {
  return err instanceof ApiError ? err.message : String(err)
}

export function AddSong({ models, initialFile = null }: { models: ModelsInfo | null; initialFile?: File | null }) {
  const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(initialFile)
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState<{ progress: number; handle: UploadHandle } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  const fileError = file ? checkAudioFile(file, models) : null

  const choose = (f: File | undefined | null) => {
    if (!f) return
    setError(null)
    setFile(f)
  }

  const start = async (e: FormEvent) => {
    e.preventDefault()
    if (!file || fileError) return
    setError(null)
    const handle = createJob(file, (progress) => setUpload((u) => (u ? { ...u, progress } : u)))
    setUpload({ progress: 0, handle })
    try {
      navigate(`/jobs/${(await handle.promise).id}`)
    } catch (err) {
      setError(errorText(err))
      setUpload(null)
    }
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation() // the library has its own drop target around this one
    setDragging(false)
    choose(e.dataTransfer.files[0])
  }

  return (
    <form className="panel add-form" onSubmit={(e) => void start(e)} aria-label="Add a song">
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
        <UploadIcon />
        {file ? <span className="file-name">{file.name}</span> : <strong>Drop a song here</strong>}
        <span id="dropzone-help" className="hint">
          {file ? 'Click to choose another file' : 'or click to choose'} · MP3, WAV, FLAC or M4A · up to{' '}
          {models?.limits.max_upload_mb ?? 100} MB and {Math.round((models?.limits.max_duration_s ?? 600) / 60)} minutes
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

      <p className="hint">You get two stems: the guitar, and the rest of the mix as a backing track.</p>

      {fileError && <p className="error">{fileError}</p>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {upload ? (
        <div className="upload-progress">
          <progress max={1} value={upload.progress} aria-label="Upload progress" />
          <span>
            Uploading the song… {Math.round(upload.progress * 100)} %
          </span>
          <button type="button" className="link-btn" onClick={() => upload.handle.abort()}>
            cancel
          </button>
        </div>
      ) : (
        <div className="add-actions">
          <button type="submit" className="primary" disabled={!file || !!fileError}>
            Separate
          </button>
          <span className="hint">It runs on your computer and can take a few minutes.</span>
        </div>
      )}
    </form>
  )
}
