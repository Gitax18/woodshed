// Multi-stem playback engine (PLAN.md "Playback engine", DECISIONS D29).
//
// One HTMLAudioElement per stem plays the stem's MP3 with preservesPitch, so slow-down keeps the pitch.
// Each element is routed MediaElementAudioSourceNode -> GainNode -> destination; the AudioContext is made
// on the first play() (browsers only allow audio after a user gesture). The first stem is the master
// clock. Every TICK_MS the others are compared with it: small drift is pulled back by nudging that
// element's playbackRate (inaudible with pitch preserved), large drift by a seek. wavesurfer only draws
// (components/Waveform.tsx); it never plays anything itself.

export interface StemSource {
  name: string
  url: string
}

export interface StemMix {
  volume: number // 0..1
  muted: boolean
  solo: boolean
}

export interface Loop {
  a: number
  b: number
}

export interface EngineSnapshot {
  ready: boolean
  error: string | null
  playing: boolean
  time: number
  duration: number
  rate: number
  loop: Loop | null
  loopOn: boolean
  mix: Record<string, StemMix>
}

export interface DriftStats {
  maxMs: number
  meanMs: number
  samples: number
  nudges: number
  hardSeeks: number
}

/** The slice of HTMLAudioElement the engine uses (so tests can pass fakes). */
export type MediaLike = Pick<
  HTMLAudioElement,
  | 'currentTime'
  | 'duration'
  | 'paused'
  | 'playbackRate'
  | 'preservesPitch'
  | 'volume'
  | 'readyState'
  | 'src'
  | 'preload'
  | 'play'
  | 'pause'
  | 'load'
  | 'addEventListener'
  | 'removeEventListener'
  | 'removeAttribute'
>

export interface EngineDeps {
  createMedia?: () => MediaLike
  createContext?: () => AudioContext | null
  now?: () => number
  schedule?: (fn: () => void, ms: number) => () => void
}

export const MIN_RATE = 0.5
export const MAX_RATE = 1.0
export const TICK_MS = 100
export const NUDGE_FROM_S = 0.015 // below this, leave the element alone
export const SEEK_FROM_S = 0.06 // above this, seek instead of nudging
export const MAX_NUDGE = 0.03 // at most ±3 % of the base rate
const SETTLE_MS = 400 // after a seek/play, give the elements this long before measuring drift
const MIN_LOOP_S = 0.2
const DEFAULT_MIX: StemMix = { volume: 1, muted: false, solo: false }

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x))

function defaultContext(): AudioContext | null {
  const Ctor = globalThis.AudioContext ?? (globalThis as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  return Ctor ? new Ctor() : null
}

function defaultSchedule(fn: () => void, ms: number): () => void {
  const id = setInterval(fn, ms)
  return () => clearInterval(id)
}

/** Effective gain of one stem: muted, or another stem soloed -> 0; otherwise its volume. */
export function effectiveGain(mix: Record<string, StemMix>, name: string): number {
  const m = mix[name] ?? DEFAULT_MIX
  const anySolo = Object.values(mix).some((s) => s.solo)
  if (m.muted || (anySolo && !m.solo)) return 0
  return clamp(m.volume, 0, 1)
}

export function setPreservesPitch(el: MediaLike): void {
  const e = el as MediaLike & { webkitPreservesPitch?: boolean; mozPreservesPitch?: boolean }
  e.preservesPitch = true
  e.webkitPreservesPitch = true // Safari < 17
  e.mozPreservesPitch = true // old Firefox
}

interface Track {
  name: string
  el: MediaLike
  node: MediaElementAudioSourceNode | null
  gain: GainNode | null
  canPlay: boolean
  off: () => void
}

export class StemEngine {
  private tracks: Track[] = []
  private ctx: AudioContext | null = null
  private ctxTried = false
  private listeners = new Set<(s: EngineSnapshot) => void>()
  private stopTick: (() => void) | null = null
  private raf = 0
  private settleUntil = 0
  private drift: DriftStats = { maxMs: 0, meanMs: 0, samples: 0, nudges: 0, hardSeeks: 0 }
  private driftSum = 0
  private destroyed = false
  private state: EngineSnapshot = {
    ready: false,
    error: null,
    playing: false,
    time: 0,
    duration: 0,
    rate: 1,
    loop: null,
    loopOn: false,
    mix: {},
  }
  private readonly deps: Required<EngineDeps>

  constructor(stems: StemSource[], deps: EngineDeps = {}) {
    this.deps = {
      createMedia: deps.createMedia ?? (() => new Audio()),
      createContext: deps.createContext ?? defaultContext,
      now: deps.now ?? (() => performance.now()),
      schedule: deps.schedule ?? defaultSchedule,
    }
    if (stems.length === 0) throw new Error('StemEngine needs at least one stem')
    for (const stem of stems) this.tracks.push(this.makeTrack(stem))
    this.state.mix = Object.fromEntries(stems.map((s) => [s.name, { ...DEFAULT_MIX }]))
    this.stopTick = this.deps.schedule(() => this.tick(), TICK_MS)
  }

  // --- public API ----------------------------------------------------------------------------

  get snapshot(): EngineSnapshot {
    return this.state
  }

  subscribe(fn: (s: EngineSnapshot) => void): () => void {
    this.listeners.add(fn)
    fn(this.state)
    return () => this.listeners.delete(fn)
  }

  /** The master element (first stem): waveforms follow it for their cursor. */
  mediaFor(name: string): MediaLike | undefined {
    return this.tracks.find((t) => t.name === name)?.el
  }

  get master(): MediaLike {
    return this.tracks[0].el
  }

  async play(): Promise<void> {
    if (!this.state.ready || this.destroyed) return
    this.ensureGraph()
    if (this.ctx && this.ctx.state === 'suspended') await this.ctx.resume()
    let t = this.master.currentTime
    if (t >= this.state.duration - 0.05) t = this.state.loopOn && this.state.loop ? this.state.loop.a : 0
    if (this.state.loopOn && this.state.loop && (t < this.state.loop.a || t >= this.state.loop.b)) t = this.state.loop.a
    this.alignAll(t)
    this.settle()
    try {
      await Promise.all(this.tracks.map((tr) => tr.el.play()))
    } catch (err) {
      for (const tr of this.tracks) tr.el.pause()
      this.update({ playing: false, error: `Playback failed: ${(err as Error).message}` })
      return
    }
    this.update({ playing: true, error: null })
    this.startFrameLoop()
  }

  pause(): void {
    for (const tr of this.tracks) tr.el.pause()
    this.stopFrameLoop()
    this.alignAll(this.master.currentTime)
    this.update({ playing: false, time: this.master.currentTime })
  }

  toggle(): Promise<void> {
    if (this.state.playing) {
      this.pause()
      return Promise.resolve()
    }
    return this.play()
  }

  seek(seconds: number): void {
    const t = clamp(seconds, 0, Math.max(0, this.state.duration - 0.01))
    this.alignAll(t)
    this.settle()
    this.update({ time: t })
  }

  skip(delta: number): void {
    this.seek(this.master.currentTime + delta)
  }

  setRate(rate: number): void {
    const r = clamp(rate, MIN_RATE, MAX_RATE)
    for (const tr of this.tracks) {
      tr.el.playbackRate = r
      setPreservesPitch(tr.el)
    }
    this.settle()
    this.update({ rate: r })
  }

  setMix(name: string, change: Partial<StemMix>): void {
    if (!(name in this.state.mix)) return
    const mix = { ...this.state.mix, [name]: { ...this.state.mix[name], ...change } }
    this.update({ mix })
    this.applyGains()
  }

  /** Solo exactly one stem, or clear all solos when `name` is null. */
  soloOnly(name: string | null): void {
    const mix = Object.fromEntries(Object.entries(this.state.mix).map(([k, m]) => [k, { ...m, solo: k === name }]))
    this.update({ mix })
    this.applyGains()
  }

  gainOf(name: string): number {
    const tr = this.tracks.find((t) => t.name === name)
    if (tr?.gain) return tr.gain.gain.value
    return effectiveGain(this.state.mix, name)
  }

  setLoop(a: number, b: number, on = true): void {
    const lo = clamp(Math.min(a, b), 0, this.state.duration || Infinity)
    const hi = clamp(Math.max(a, b), 0, this.state.duration || Infinity)
    if (hi - lo < MIN_LOOP_S) return
    this.update({ loop: { a: lo, b: hi }, loopOn: on })
    if (on && this.state.playing) {
      const t = this.master.currentTime
      if (t < lo || t >= hi) this.seek(lo)
    }
  }

  setLoopOn(on: boolean): void {
    if (!this.state.loop) return
    this.update({ loopOn: on })
    if (on) this.setLoop(this.state.loop.a, this.state.loop.b, true)
  }

  clearLoop(): void {
    this.update({ loop: null, loopOn: false })
  }

  stats(): DriftStats & { gains: Record<string, number>; rates: number[]; preservesPitch: boolean[] } {
    return {
      ...this.drift,
      gains: Object.fromEntries(this.tracks.map((t) => [t.name, this.gainOf(t.name)])),
      rates: this.tracks.map((t) => t.el.playbackRate),
      preservesPitch: this.tracks.map((t) => t.el.preservesPitch),
    }
  }

  resetStats(): void {
    this.drift = { maxMs: 0, meanMs: 0, samples: 0, nudges: 0, hardSeeks: 0 }
    this.driftSum = 0
  }

  destroy(): void {
    if (this.destroyed) return
    this.destroyed = true
    this.stopTick?.()
    this.stopFrameLoop()
    for (const tr of this.tracks) {
      tr.off()
      tr.el.pause()
      tr.node?.disconnect()
      tr.gain?.disconnect()
      tr.el.removeAttribute('src')
      tr.el.load() // releases the network connection and decoder
    }
    void this.ctx?.close().catch(() => undefined)
    this.listeners.clear()
  }

  // --- internals -----------------------------------------------------------------------------

  private makeTrack(stem: StemSource): Track {
    const el = this.deps.createMedia()
    el.preload = 'auto'
    setPreservesPitch(el)
    const track: Track = { name: stem.name, el, node: null, gain: null, canPlay: false, off: () => undefined }
    const onCanPlay = () => {
      track.canPlay = true
      this.checkReady()
    }
    const onMeta = () => this.checkReady()
    const onError = () => this.update({ error: `Could not load the ${stem.name} stem.` })
    const onEnded = () => {
      if (track === this.tracks[0]) this.handleEnd()
    }
    el.addEventListener('canplay', onCanPlay)
    el.addEventListener('canplaythrough', onCanPlay)
    el.addEventListener('loadedmetadata', onMeta)
    el.addEventListener('error', onError)
    el.addEventListener('ended', onEnded)
    track.off = () => {
      el.removeEventListener('canplay', onCanPlay)
      el.removeEventListener('canplaythrough', onCanPlay)
      el.removeEventListener('loadedmetadata', onMeta)
      el.removeEventListener('error', onError)
      el.removeEventListener('ended', onEnded)
    }
    // absolute URL: wavesurfer compares it with media.src and must not reload the element
    el.src = new URL(stem.url, globalThis.location?.href ?? 'http://localhost/').href
    return track
  }

  private checkReady(): void {
    const durations = this.tracks.map((t) => t.el.duration).filter((d) => Number.isFinite(d) && d > 0)
    const duration = durations.length === this.tracks.length ? Math.min(...durations) : this.state.duration
    const ready = this.tracks.every((t) => t.canPlay || t.el.readyState >= 3) && duration > 0
    if (ready !== this.state.ready || duration !== this.state.duration) this.update({ ready, duration })
  }

  private ensureGraph(): void {
    if (this.ctxTried) return
    this.ctxTried = true
    try {
      this.ctx = this.deps.createContext()
    } catch {
      this.ctx = null
    }
    if (!this.ctx) return
    for (const tr of this.tracks) {
      try {
        tr.node = this.ctx.createMediaElementSource(tr.el as HTMLMediaElement)
        tr.gain = this.ctx.createGain()
        tr.node.connect(tr.gain).connect(this.ctx.destination)
        tr.el.volume = 1
      } catch {
        tr.node = null
        tr.gain = null
      }
    }
    this.applyGains(true)
  }

  private applyGains(immediate = false): void {
    for (const tr of this.tracks) {
      const g = effectiveGain(this.state.mix, tr.name)
      if (tr.gain && this.ctx) {
        if (immediate) tr.gain.gain.value = g
        else tr.gain.gain.setTargetAtTime(g, this.ctx.currentTime, 0.015) // short ramp: no clicks
      } else {
        tr.el.volume = g
      }
    }
  }

  private alignAll(t: number): void {
    for (const tr of this.tracks) {
      if (Math.abs(tr.el.currentTime - t) > 0.001) tr.el.currentTime = t
      tr.el.playbackRate = this.state.rate
    }
  }

  private settle(): void {
    this.settleUntil = this.deps.now() + SETTLE_MS
  }

  private handleEnd(): void {
    if (this.state.loopOn && this.state.loop) {
      this.seek(this.state.loop.a)
      void this.play()
      return
    }
    for (const tr of this.tracks) tr.el.pause()
    this.stopFrameLoop()
    this.update({ playing: false, time: this.state.duration })
  }

  private checkLoop(): boolean {
    const { loop, loopOn, playing } = this.state
    if (!playing || !loopOn || !loop) return false
    if (this.master.currentTime >= loop.b - 0.005) {
      this.alignAll(loop.a)
      this.settle()
      return true
    }
    return false
  }

  /** Runs every TICK_MS: loop wrap, drift correction, time updates for the UI. */
  tick(): void {
    if (this.destroyed || !this.state.playing) return
    if (this.checkLoop()) {
      this.update({ time: this.master.currentTime })
      return
    }
    const master = this.master
    const t0 = master.currentTime
    // right after a seek or play the elements report stale times: neither measure nor correct then
    const settled = this.deps.now() >= this.settleUntil
    for (const tr of settled ? this.tracks.slice(1) : []) {
      const d = tr.el.currentTime - t0 // > 0: this stem is ahead of the master
      const ad = Math.abs(d)
      this.drift.samples += 1
      this.driftSum += ad * 1000
      this.drift.maxMs = Math.max(this.drift.maxMs, ad * 1000)
      this.drift.meanMs = this.driftSum / this.drift.samples
      if (ad > SEEK_FROM_S) {
        tr.el.currentTime = t0
        tr.el.playbackRate = this.state.rate
        this.drift.hardSeeks += 1
        this.settle()
      } else if (ad > NUDGE_FROM_S) {
        // ahead -> slow down a little, behind -> speed up; 60 ms of drift -> 3 %
        const nudge = clamp(d * (MAX_NUDGE / SEEK_FROM_S), -MAX_NUDGE, MAX_NUDGE)
        tr.el.playbackRate = this.state.rate * (1 - nudge)
        this.drift.nudges += 1
      } else if (tr.el.playbackRate !== this.state.rate) {
        tr.el.playbackRate = this.state.rate
      }
    }
    if (master.playbackRate !== this.state.rate) master.playbackRate = this.state.rate
    this.update({ time: t0 })
  }

  private startFrameLoop(): void {
    if (typeof requestAnimationFrame !== 'function' || this.raf) return
    const frame = () => {
      this.raf = 0
      if (!this.state.playing || this.destroyed) return
      this.checkLoop() // finer than the 100 ms tick, so the wrap lands close to B
      this.raf = requestAnimationFrame(frame)
    }
    this.raf = requestAnimationFrame(frame)
  }

  private stopFrameLoop(): void {
    if (this.raf && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(this.raf)
    this.raf = 0
  }

  private update(change: Partial<EngineSnapshot>): void {
    if (this.destroyed) return
    this.state = { ...this.state, ...change }
    for (const fn of this.listeners) fn(this.state)
  }
}
