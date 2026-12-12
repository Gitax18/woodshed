import { useEffect, useMemo, useRef } from 'react'
import { formatTime, type ChordSegment } from '../api'
import { certainty, segmentAt, shownName } from '../chords'
import { useChords } from '../hooks/useChords'

const PX_PER_S = 18 // a four-beat chord at 120 bpm is 36 px: wide enough for its name

interface Props {
  jobId: string
  time: number
  onSeek: (seconds: number) => void
}

export function Chords({ jobId, time, onSeek }: Props) {
  const { info, error, find, reload } = useChords(jobId)
  const segments = info?.result?.segments ?? []
  const busy = info?.status === 'queued' || info?.status === 'running'

  return (
    <section className="chords" aria-labelledby="chords-title">
      <h2 id="chords-title">Chords</h2>
      {error && (
        <p className="error" role="alert">
          {error}{' '}
          <button type="button" onClick={reload}>
            Try again
          </button>
        </p>
      )}
      {info && !info.result && !info.available && (
        <p className="hint">
          Chord finding is not installed. Run <code>uv sync --extra models --extra chords</code>, then restart the app.
        </p>
      )}
      {info && info.available && !info.result && !busy && (
        <div className="chords-ask">
          {info.status === 'error' && <p className="error">{info.error}</p>}
          <button type="button" className="primary" onClick={find}>
            {info.status === 'error' ? 'Try again' : 'Find chords'}
          </button>
          <p className="hint">Listens to the guitar stem and names its chords. Takes a few seconds.</p>
        </div>
      )}
      {busy && (
        <div role="status">
          <p>{info?.status === 'queued' ? 'Waiting for the current song to finish…' : 'Finding chords…'}</p>
          <progress aria-label="Finding chords" />
        </div>
      )}
      {info?.result && segments.length > 0 && <Timeline segments={segments} time={time} onSeek={onSeek} fake={info.result.fake} />}
      {info?.result && segments.length === 0 && <p className="hint">No chords found in this guitar stem.</p>}
    </section>
  )
}

function Timeline({ segments, time, onSeek, fake }: { segments: ChordSegment[]; time: number; onSeek: (t: number) => void; fake: boolean }) {
  const at = segmentAt(segments, time)
  const current = segments[at]
  const next = useMemo(
    () => segments.slice(at + 1).find((s) => s.kind === 'chord' && shownName(s) !== shownName(current)),
    [segments, at, current],
  )
  const lane = useRef<HTMLDivElement>(null)

  // keep the chord being played a quarter of the way in, so what comes next is visible
  useEffect(() => {
    const el = lane.current
    if (el) el.scrollLeft = Math.max(0, current.start * PX_PER_S - el.clientWidth / 4)
  }, [current.start])

  const step = (by: number) => {
    const to = segments[at + by]
    if (to) onSeek(to.start)
  }

  return (
    <>
      <div className="chord-now">
        <p>
          <span className="chord-label">Now</span>
          <strong data-testid="chord-now">{shownName(current) || '·'}</strong>
        </p>
        <p className="chord-next">
          <span className="chord-label">Next</span>
          <strong>{next ? shownName(next) : '·'}</strong>
        </p>
        <p className="chord-sure">
          {certainty(current)}
          {current.score != null && <span className="hint"> · model score {Math.round(current.score * 100)} %</span>}
        </p>
        <span className="chord-steps">
          <button type="button" onClick={() => step(-1)} disabled={at === 0}>
            Previous chord
          </button>
          <button type="button" onClick={() => step(1)} disabled={at === segments.length - 1}>
            Next chord
          </button>
        </span>
      </div>

      <div className="chord-lane" ref={lane} tabIndex={0} aria-label="Chords over time">
        <ol style={{ width: segments[segments.length - 1].end * PX_PER_S }}>
          {segments.map((s, i) => (
            <li key={s.start} style={{ left: s.start * PX_PER_S, width: (s.end - s.start) * PX_PER_S }}>
              {/* out of the Tab order: a song has dozens. Previous/next chord and ← → do the same by keyboard */}
              <button
                type="button"
                tabIndex={-1}
                className={`chord chord-${s.kind === 'silent' ? 'silent' : s.level}`}
                aria-current={i === at}
                aria-label={`${formatTime(s.start)}: ${shownName(s) || 'no guitar'}. ${certainty(s)}`}
                title={`${formatTime(s.start)}–${formatTime(s.end)} · ${certainty(s)}`}
                onClick={() => onSeek(s.start)}
              >
                {shownName(s)}
              </button>
            </li>
          ))}
        </ol>
      </div>

      <p className="hint chord-key">
        <span>
          <i className="chord-high" aria-hidden="true" />
          Sure
        </span>
        <span>
          <i className="chord-medium" aria-hidden="true" />
          Fairly sure
        </span>
        <span>
          <i className="chord-low" aria-hidden="true">
            ?
          </i>
          Just a guess
        </span>
        <span>Trust your ears.{fake && ' Stand-in chords: no model ran.'}</span>
      </p>
    </>
  )
}
