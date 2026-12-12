import { useCallback, useEffect, useMemo, useState } from 'react'
import type { Job } from '../api'
import {
  effectiveGain,
  GUITAR_MODES,
  guitarMode,
  StemEngine,
  type EngineSnapshot,
  type Loop,
  type StemMix,
} from '../audio/engine'
import { fetchPeaks, mergePeaks, normalizeTogether, type Peaks } from '../audio/peaks'
import { Chords } from './Chords'
import { StemTrack } from './StemTrack'
import { Transport } from './Transport'
import { Waveform } from './Waveform'

declare global {
  interface Window {
    __giEngine?: StemEngine // debug/test handle: stats(), gainOf(), snapshot (a local app, nothing secret)
  }
}

interface Saved {
  rate?: number
  mix?: Record<string, StemMix>
  loop?: Loop | null
  loopOn?: boolean
}

const storageKey = (id: string) => `gi:player:${id}`

function load(id: string): Saved {
  try {
    return JSON.parse(localStorage.getItem(storageKey(id)) ?? '{}') as Saved
  } catch {
    return {}
  }
}

const SPEED_STEP = 0.05

function isTextField(el: HTMLElement): boolean {
  if (el.isContentEditable || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT') return true
  return el instanceof HTMLInputElement && !['range', 'radio', 'checkbox', 'button'].includes(el.type)
}

/** Practice shortcuts for the whole page. A mouse click must not steal them: Space plays or pauses wherever
 *  the pointer last was, and only a button or checkbox reached with Tab keeps Space for itself. */
function installShortcuts(engine: StemEngine): () => void {
  let tabbing = false // focus last moved with Tab, not the pointer
  let swallowSpaceUp = false // Firefox clicks a focused button on keyup
  const onPointer = () => {
    tabbing = false
  }
  const onKeyUp = (e: KeyboardEvent) => {
    if (e.key === ' ' && swallowSpaceUp) e.preventDefault()
    swallowSpaceUp = false
  }
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Tab') tabbing = true
    const el = e.target as HTMLElement
    if (e.metaKey || e.ctrlKey || e.altKey || isTextField(el)) return
    if (e.key === ' ') {
      const activates = el.tagName === 'BUTTON' || (el instanceof HTMLInputElement && el.type === 'checkbox')
      if (tabbing && activates) return
      e.preventDefault()
      swallowSpaceUp = true
      if (!e.repeat) void engine.toggle()
      return
    }
    const s = engine.snapshot
    const key = e.key.toLowerCase()
    if (key.startsWith('arrow')) {
      const control = el.tagName === 'INPUT'
      if (control && tabbing) return // a slider or the switch reached with Tab uses the arrows
      const sideways = key === 'arrowleft' || key === 'arrowright'
      if (sideways || control) e.preventDefault() // a clicked control must not move under a seek
      if (sideways) engine.skip(key === 'arrowleft' ? -5 : 5)
    } else if (key === '-') {
      engine.setRate(Math.round((s.rate - SPEED_STEP) * 100) / 100)
    } else if (key === '+' || key === '=') {
      engine.setRate(Math.round((s.rate + SPEED_STEP) * 100) / 100)
    } else if (e.repeat) {
      return
    } else if (key === 'a') {
      engine.markLoopStart()
    } else if (key === 'b') {
      engine.markLoopEnd()
    } else if (key === 'r') {
      engine.restart()
    } else if (key === 'l') {
      engine.setLoopOn(!s.loopOn)
    } else if (key === 'g') {
      engine.setGuitar(GUITAR_MODES[(GUITAR_MODES.indexOf(guitarMode(s.mix)) + 1) % GUITAR_MODES.length])
    } else if (key === 'u') {
      engine.restoreLoop()
    } else if (key === 'escape') {
      engine.clearLoop()
    }
  }
  window.addEventListener('keydown', onKey)
  window.addEventListener('keyup', onKeyUp)
  window.addEventListener('pointerdown', onPointer, true)
  return () => {
    window.removeEventListener('keydown', onKey)
    window.removeEventListener('keyup', onKeyUp)
    window.removeEventListener('pointerdown', onPointer, true)
  }
}

export function Player({ job }: { job: Job }) {
  const sources = useMemo(
    () => job.stems.map((s) => ({ name: s.name, url: s.mp3_url ?? s.wav_url })),
    [job.stems],
  )
  const [engine, setEngine] = useState<StemEngine | null>(null)
  const [state, setState] = useState<EngineSnapshot | null>(null)
  const [peaks, setPeaks] = useState<Record<string, Peaks>>({})

  // one engine per job; restore the saved speed/mix/loop
  useEffect(() => {
    const e = new StemEngine(sources)
    const saved = load(job.id)
    if (saved.rate) e.setRate(saved.rate)
    for (const [name, m] of Object.entries(saved.mix ?? {})) e.setMix(name, m)
    e.setGuitar(guitarMode(e.snapshot.mix)) // older saves could mix solo and mute in ways the switch can't show
    if (saved.loop) e.setLoop(saved.loop.a, saved.loop.b, saved.loopOn ?? false)
    const off = e.subscribe(setState)
    setEngine(e)
    window.__giEngine = e
    return () => {
      off()
      e.destroy()
      if (window.__giEngine === e) delete window.__giEngine
    }
  }, [job.id, sources])

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.all(
      job.stems.map(async (s) => [s.name, s.peaks_url ? await fetchPeaks(s.peaks_url, ctrl.signal).catch(() => null) : null] as const),
    ).then((entries) => {
      if (!ctrl.signal.aborted)
        setPeaks(normalizeTogether(Object.fromEntries(entries.filter((e): e is [string, Peaks] => e[1] !== null))))
    })
    return () => ctrl.abort()
  }, [job.stems])

  // persist the practice settings per job
  useEffect(() => {
    if (!state) return
    const saved: Saved = { rate: state.rate, mix: state.mix, loop: state.loop, loopOn: state.loopOn }
    try {
      localStorage.setItem(storageKey(job.id), JSON.stringify(saved))
    } catch {
      /* storage full or disabled: not important */
    }
  }, [job.id, state?.rate, state?.mix, state?.loop, state?.loopOn])

  const seek = useCallback((t: number) => engine?.seek(t), [engine])
  const setLoop = useCallback((l: Loop) => engine?.setLoop(l.a, l.b, true), [engine])

  useEffect(() => (engine ? installShortcuts(engine) : undefined), [engine])

  const overview = useMemo(() => {
    const all = Object.values(peaks)
    return all.length ? mergePeaks(all) : null
  }, [peaks])

  if (!engine || !state) return null
  const duration = overview?.duration || state.duration || job.duration_s || 0

  return (
    <section className="player" aria-label="Stem player">
      <Transport
        state={state}
        onToggle={() => void engine.toggle()}
        onSkip={(d) => engine.skip(d)}
        onRate={(r) => engine.setRate(r)}
        onLoopOn={(on) => engine.setLoopOn(on)}
        onClearLoop={() => engine.clearLoop()}
        onRestoreLoop={() => engine.restoreLoop()}
        onMarkStart={() => engine.markLoopStart()}
        onMarkEnd={() => engine.markLoopEnd()}
        guitar={guitarMode(state.mix)}
        onGuitar={(mode) => engine.setGuitar(mode)}
      />
      {state.error && (
        <p className="error" role="alert">
          {state.error}{' '}
          <button type="button" onClick={() => window.location.reload()}>
            Reload the player
          </button>
        </p>
      )}
      {!state.ready && !state.error && <p className="hint">Loading the stems…</p>}

      <Chords jobId={job.id} time={state.time} onSeek={seek} />

      <div className="overview">
        <p className="overview-label">
          <strong>Whole song</strong> <span className="hint">drag across any waveform to loop that part</span>
        </p>
        {overview ? (
          <Waveform
            peaks={overview.data}
            duration={duration}
            media={engine.master}
            height={80}
            label="Whole song"
            onSeek={seek}
            loop={state.loop}
            loopOn={state.loopOn}
            onLoopChange={setLoop}
            mark={state.mark}
          />
        ) : (
          <div className="waveform waveform-placeholder overview-placeholder" aria-hidden="true" />
        )}
      </div>

      <div className="stems">
        {job.stems.map((stem) => (
          <StemTrack
            key={stem.name}
            stem={stem}
            peaks={peaks[stem.name]?.data ?? null}
            duration={duration}
            media={engine.mediaFor(stem.name) ?? engine.master}
            mix={state.mix[stem.name]}
            audible={effectiveGain(state.mix, stem.name) > 0}
            onMix={(change) => engine.setMix(stem.name, change)}
            onSeek={seek}
            loop={state.loop}
            loopOn={state.loopOn}
            onLoopChange={setLoop}
            mark={state.mark}
          />
        ))}
      </div>

      <div className="download-all">
        <span>Download all stems:</span>
        {job.downloads.wav && (
          <a className="button" href={job.downloads.wav} download>
            WAV zip
          </a>
        )}
        {job.downloads.mp3 && (
          <a className="button" href={job.downloads.mp3} download>
            MP3 zip
          </a>
        )}
        <span className="hint shortcuts">
          <kbd>Space</kbd> play · <kbd>←</kbd>
          <kbd>→</kbd> 5 s · <kbd>-</kbd>
          <kbd>+</kbd> speed · <kbd>G</kbd> guitar · <kbd>A</kbd>
          <kbd>B</kbd> set loop · <kbd>R</kbd> restart · <kbd>L</kbd> loop on/off · <kbd>Esc</kbd> clear · <kbd>U</kbd> undo
        </span>
      </div>
    </section>
  )
}
