import { useCallback, useEffect, useMemo, useState } from 'react'
import type { Job } from '../api'
import { effectiveGain, StemEngine, type EngineSnapshot, type Loop, type StemMix } from '../audio/engine'
import { fetchPeaks, mergePeaks, normalizeTogether, type Peaks } from '../audio/peaks'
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

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null
  if (!el) return false
  return el.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON', 'A'].includes(el.tagName)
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
  const toggleSolo = useCallback(
    (name: string) => {
      if (!engine || !state) return
      engine.soloOnly(state.mix[name]?.solo ? null : name)
    },
    [engine, state],
  )

  useEffect(() => {
    if (!engine) return
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === ' ' && !isTyping(e.target)) {
        e.preventDefault()
        void engine.toggle()
      } else if (isTyping(e.target) && (e.target as HTMLElement).tagName === 'INPUT') {
        return // arrows belong to sliders
      } else if (e.key === 'ArrowLeft') {
        engine.skip(-5)
      } else if (e.key === 'ArrowRight') {
        engine.skip(5)
      } else if (e.key === 'l' || e.key === 'L') {
        engine.setLoopOn(!engine.snapshot.loopOn)
      } else if (e.key === 'Escape') {
        engine.clearLoop()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [engine])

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
      />
      {state.error && (
        <p className="error" role="alert">
          {state.error}
        </p>
      )}
      {!state.ready && !state.error && <p className="hint">Loading the stems…</p>}

      <div className="overview">
        {overview ? (
          <Waveform
            peaks={overview.data}
            duration={duration}
            media={engine.master}
            height={72}
            label="Whole song"
            onSeek={seek}
            loop={state.loop}
            loopOn={state.loopOn}
            onLoopChange={(l) => engine.setLoop(l.a, l.b, true)}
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
            onSolo={() => toggleSolo(stem.name)}
            onSeek={seek}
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
        <span className="hint">Space play/pause · ←/→ 5 s · L loop on/off · Esc clear loop</span>
      </div>
    </section>
  )
}
