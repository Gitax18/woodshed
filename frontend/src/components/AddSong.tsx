// The upload form: on the Add page, and on the library while it is still empty.
import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { ApiError, createJob, importZip, type ModelsInfo, type OptionName, type Options, type UploadHandle } from '../api'
import { UploadIcon } from '../ui/icons'

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.mp4']

const OPTION_TEXT: Record<OptionName, { label: string; help: string }> = {
  guitar: { label: 'Guitar', help: 'All guitars in one stem' },
  ukulele: { label: 'Ukulele', help: 'Experimental (SAM Audio)' },
  split: { label: 'Split electric / acoustic', help: 'Two extra guitar stems (SAM Audio)' },
  hq: { label: 'HQ guitar', help: 'Two models averaged: slower, sometimes cleaner' },
  preclean: { label: 'Remove vocals first', help: 'Helps when vocals bleed into the guitar' },
}
const NAMES = Object.keys(OPTION_TEXT) as OptionName[]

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

export function AddSong({ models, initialFile = null }: { models: ModelsInfo | null; initialFile?: File | null }) {
  const navigate = useNavigate()
  const [chosen, setChosen] = useState<Partial<Options>>({})
  const [file, setFile] = useState<File | null>(initialFile)
  const [dragging, setDragging] = useState(false)
  const [upload, setUpload] = useState<{ what: 'song' | 'zip'; progress: number; handle: UploadHandle } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const zipInput = useRef<HTMLInputElement>(null)

  // the server's defaults, then what the person ticked; never something unavailable here
  const options = { guitar: true, ukulele: false, split: false, hq: false, preclean: false, ...models?.defaults, ...chosen }
  for (const k of NAMES) if (models?.options[k] && !models.options[k].available) options[k] = false

  const busy = upload !== null
  const fileError = file ? checkAudioFile(file, models) : null
  const optionError = !options.guitar && !options.ukulele ? 'Choose at least Guitar or Ukulele.' : null
  const samReason = models && !models.sam.available ? models.sam.reason : null

  const choose = (f: File | undefined | null) => {
    if (!f) return
    setError(null)
    setFile(f)
  }

  const setOption = (name: OptionName, value: boolean) => {
    setError(null)
    setChosen((o) => ({ ...o, [name]: value, ...(name === 'guitar' && !value ? { split: false } : {}) })) // split needs guitar
  }

  const send = async (what: 'song' | 'zip', handle: UploadHandle) => {
    setUpload({ what, progress: 0, handle })
    try {
      const job = await handle.promise
      navigate(`/jobs/${job.id}`)
    } catch (err) {
      setError(errorText(err))
      setUpload(null)
    }
  }
  const onProgress = (p: number) => setUpload((u) => (u ? { ...u, progress: p } : u))

  const start = (e: FormEvent) => {
    e.preventDefault()
    if (!file || optionError || fileError) return
    setError(null)
    void send('song', createJob(file, options, onProgress))
  }

  const startImport = async (f: File | undefined) => {
    if (!f) return
    setError(null)
    await send('zip', importZip(f, onProgress))
    if (zipInput.current) zipInput.current.value = ''
  }

  const onDrop = (e: DragEvent) => {
    e.preventDefault()
    e.stopPropagation() // the library has its own drop target around this one
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f?.name.toLowerCase().endsWith('.zip')) void startImport(f)
    else choose(f)
  }

  return (
    <>
      <form className="panel add-form" onSubmit={start} aria-label="Add a song">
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

        {models?.guitar_only && <p className="hint">You get two stems: the guitar, and the rest of the mix as a backing track.</p>}
        {models && !models.guitar_only && (
          <fieldset className="options">
            <legend>Stems</legend>
            {NAMES.map((name) => {
              const unavailable = models.options[name] ? !models.options[name].available : false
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
        )}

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
          <div className="add-actions">
            <button type="submit" className="primary" disabled={!file || !!optionError || !!fileError}>
              Separate
            </button>
            <span className="hint">It runs on your computer and can take a few minutes.</span>
          </div>
        )}
      </form>

      {models && !models.guitar_only && (
        <section className="panel" aria-labelledby="import-title">
          <h2 id="import-title">Import a Colab result</h2>
          <p className="hint">
            Stems separated on Google Colab (<code>notebooks/colab.ipynb</code>) or with <code>gi separate --zip</code>: pick
            the song's <code>.zip</code> and it opens in the player. Up to {models.limits.max_import_mb} MB.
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
      )}
    </>
  )
}
