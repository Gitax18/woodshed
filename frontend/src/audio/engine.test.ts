import { describe, expect, it } from 'vitest'
import { effectiveGain, guitarMode, NUDGE_FROM_S, SEEK_FROM_S, StemEngine, type MediaLike } from './engine'

class FakeMedia {
  currentTime = 0
  duration = 10
  paused = true
  playbackRate = 1
  preservesPitch = false
  volume = 1
  readyState = 0
  src = ''
  preload: '' | 'none' | 'metadata' | 'auto' = ''
  removed: string[] = []
  loads = 0
  listeners = new Map<string, Set<() => void>>()
  play() {
    this.paused = false
    return Promise.resolve()
  }
  pause() {
    this.paused = true
  }
  load() {
    this.loads += 1
  }
  removeAttribute(name: string) {
    this.removed.push(name)
  }
  addEventListener(type: string, fn: () => void) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set())
    this.listeners.get(type)!.add(fn)
  }
  removeEventListener(type: string, fn: () => void) {
    this.listeners.get(type)?.delete(fn)
  }
  fire(type: string) {
    for (const fn of this.listeners.get(type) ?? []) fn()
  }
  get listenerCount() {
    return [...this.listeners.values()].reduce((n, s) => n + s.size, 0)
  }
}

function setup(names = ['guitar', 'rest', 'ukulele'], durations?: number[]) {
  const media: FakeMedia[] = []
  let clock = 0
  let tick: () => void = () => undefined
  const engine = new StemEngine(
    names.map((n) => ({ name: n, url: `/api/jobs/x/stems/${n}.mp3` })),
    {
      createMedia: () => {
        const m = new FakeMedia()
        if (durations) m.duration = durations[media.length]
        media.push(m)
        return m as unknown as MediaLike
      },
      createContext: () => null,
      now: () => clock,
      schedule: (fn) => {
        tick = fn
        return () => {
          tick = () => undefined
        }
      },
    },
  )
  const makeReady = () => {
    for (const m of media) {
      m.readyState = 4
      m.fire('loadedmetadata')
      m.fire('canplay')
    }
  }
  const advance = (ms: number) => {
    clock += ms
  }
  return { engine, media, makeReady, advance, tick: () => tick() }
}

describe('effectiveGain', () => {
  it('applies mute, solo and volume', () => {
    const mix = {
      a: { volume: 0.5, muted: false, solo: false },
      b: { volume: 1, muted: true, solo: false },
      c: { volume: 2, muted: false, solo: false },
    }
    expect(effectiveGain(mix, 'a')).toBe(0.5)
    expect(effectiveGain(mix, 'b')).toBe(0)
    expect(effectiveGain(mix, 'c')).toBe(1) // clamped
    const solo = { ...mix, a: { ...mix.a, solo: true } }
    expect(effectiveGain(solo, 'a')).toBe(0.5)
    expect(effectiveGain(solo, 'c')).toBe(0)
  })
})

describe('StemEngine', () => {
  it('loads every stem with pitch preserved and becomes ready', () => {
    const { engine, media, makeReady } = setup(['guitar', 'rest'], [12.5, 12.4])
    expect(media.map((m) => m.src)).toEqual([
      'http://localhost:3000/api/jobs/x/stems/guitar.mp3',
      'http://localhost:3000/api/jobs/x/stems/rest.mp3',
    ])
    expect(media.every((m) => m.preservesPitch && m.preload === 'auto')).toBe(true)
    expect(engine.snapshot.ready).toBe(false)
    makeReady()
    expect(engine.snapshot.ready).toBe(true)
    expect(engine.snapshot.duration).toBe(12.4) // the shortest stem
  })

  it('does not play before ready, then plays all stems together', async () => {
    const { engine, media, makeReady } = setup()
    await engine.play()
    expect(media.every((m) => m.paused)).toBe(true)
    makeReady()
    await engine.play()
    expect(engine.snapshot.playing).toBe(true)
    expect(media.every((m) => !m.paused)).toBe(true)
    engine.pause()
    expect(media.every((m) => m.paused)).toBe(true)
    expect(engine.snapshot.playing).toBe(false)
  })

  it('reports playback errors instead of throwing', async () => {
    const { engine, media, makeReady } = setup()
    makeReady()
    media[1].play = () => Promise.reject(new Error('NotAllowedError'))
    await engine.play()
    expect(engine.snapshot.playing).toBe(false)
    expect(engine.snapshot.error).toMatch(/NotAllowedError/)
    expect(media.every((m) => m.paused)).toBe(true)
  })

  it('the switch, mute and volume set the element volume when there is no AudioContext', () => {
    const { engine, media } = setup()
    engine.setMix('rest', { volume: 0.4 })
    expect(media[1].volume).toBe(0.4)
    engine.setGuitar('only')
    expect(media.map((m) => m.volume)).toEqual([1, 0, 1])
    expect(engine.stats().gains).toEqual({ guitar: 1, rest: 0, ukulele: 1 })
    engine.setGuitar('on')
    engine.setMix('ukulele', { muted: true })
    expect(media.map((m) => m.volume)).toEqual([1, 0.4, 0])
    engine.setMix('nope', { muted: true }) // unknown stems are ignored
  })

  it('routes through gain nodes once an AudioContext exists', async () => {
    const gains: { value: number; targets: number[] }[] = []
    const ctx = {
      state: 'running',
      currentTime: 0,
      destination: {},
      resume: () => Promise.resolve(),
      close: () => Promise.resolve(),
      createMediaElementSource: () => ({ connect: (g: unknown) => g, disconnect: () => undefined }),
      createGain: () => {
        const g = { value: 1, targets: [] as number[] }
        gains.push(g)
        return {
          gain: { get value() { return g.value }, set value(v: number) { g.value = v }, setTargetAtTime: (v: number) => { g.targets.push(v); g.value = v } },
          connect: (d: unknown) => d,
          disconnect: () => undefined,
        }
      },
    }
    const media: FakeMedia[] = []
    const engine = new StemEngine([{ name: 'a', url: '/a.mp3' }, { name: 'b', url: '/b.mp3' }], {
      createMedia: () => {
        const m = new FakeMedia()
        media.push(m)
        return m as unknown as MediaLike
      },
      createContext: () => ctx as unknown as AudioContext,
      schedule: () => () => undefined,
    })
    for (const m of media) {
      m.readyState = 4
      m.fire('canplay')
    }
    engine.setMix('b', { muted: true })
    await engine.play()
    expect(gains.map((g) => g.value)).toEqual([1, 0])
    engine.setMix('b', { muted: false, volume: 0.3 })
    expect(gains[1].targets.at(-1)).toBe(0.3) // ramped, not jumped
    expect(engine.gainOf('b')).toBe(0.3)
  })

  it('sets the speed on every stem, clamped to 50–100 %', () => {
    const { engine, media } = setup()
    engine.setRate(0.7)
    expect(media.map((m) => m.playbackRate)).toEqual([0.7, 0.7, 0.7])
    expect(media.every((m) => m.preservesPitch)).toBe(true)
    engine.setRate(0.1)
    expect(engine.snapshot.rate).toBe(0.5)
    engine.setRate(3)
    expect(engine.snapshot.rate).toBe(1)
  })

  it('nudges small drift and seeks large drift, after the settle time', async () => {
    const { engine, media, makeReady, advance, tick } = setup()
    makeReady()
    engine.setRate(0.8)
    await engine.play()
    for (const m of media) m.currentTime = 3
    media[1].currentTime = 3 + 0.1 // way ahead, but we are still settling
    tick()
    expect(engine.stats().samples).toBe(0)
    advance(1000)
    media[1].currentTime = 3 + (NUDGE_FROM_S + SEEK_FROM_S) / 2 // ahead: slow it down a little
    media[2].currentTime = 3 - (NUDGE_FROM_S + SEEK_FROM_S) / 2 // behind: speed it up a little
    tick()
    expect(media[1].playbackRate).toBeLessThan(0.8)
    expect(media[1].playbackRate).toBeGreaterThanOrEqual(0.8 * 0.97)
    expect(media[2].playbackRate).toBeGreaterThan(0.8)
    expect(media[0].playbackRate).toBe(0.8) // the master is never nudged
    expect(engine.stats().nudges).toBe(2)
    media[1].currentTime = 3.001 // back in sync: base rate restored
    media[2].currentTime = 3 + SEEK_FROM_S + 0.05 // too far: hard seek
    tick()
    expect(media[1].playbackRate).toBe(0.8)
    expect(media[2].currentTime).toBe(3)
    const stats = engine.stats()
    expect(stats.hardSeeks).toBe(1)
    expect(stats.maxMs).toBeCloseTo((SEEK_FROM_S + 0.05) * 1000, 3)
    engine.resetStats()
    expect(engine.stats().samples).toBe(0)
  })

  it('wraps from B back to A while the loop is on', async () => {
    const { engine, media, makeReady, tick } = setup()
    makeReady()
    engine.setLoop(6, 2) // order doesn't matter
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 6 })
    await engine.play() // starts inside the loop
    expect(media.every((m) => m.currentTime === 2)).toBe(true)
    for (const m of media) m.currentTime = 6.0
    tick()
    expect(media.map((m) => m.currentTime)).toEqual([2, 2, 2])
    engine.setLoopOn(false)
    for (const m of media) m.currentTime = 6.5
    tick()
    expect(media[0].currentTime).toBe(6.5)
    engine.setLoop(1, 1.1) // too short: ignored
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 6 })
    engine.clearLoop()
    expect(engine.snapshot.loop).toBeNull()
  })

  it('seeks every stem and stops at the end', async () => {
    const { engine, media, makeReady } = setup()
    makeReady()
    engine.seek(4.25)
    expect(media.map((m) => m.currentTime)).toEqual([4.25, 4.25, 4.25])
    engine.seek(-3)
    expect(media[0].currentTime).toBe(0)
    await engine.play()
    media[0].fire('ended')
    expect(engine.snapshot.playing).toBe(false)
    expect(media.every((m) => m.paused)).toBe(true)
  })

  it('destroy releases the elements and listeners', () => {
    const { engine, media } = setup()
    let calls = 0
    engine.subscribe(() => calls++)
    engine.destroy()
    expect(media.every((m) => m.removed.includes('src') && m.loads === 1 && m.listenerCount === 0)).toBe(true)
    const before = calls
    engine.setRate(0.5)
    expect(calls).toBe(before) // no updates after destroy
  })
})

describe('guitar switch', () => {
  it('turns the guitar off, solos it, and restores it', () => {
    const { engine } = setup(['guitar', 'rest'])
    expect(guitarMode(engine.snapshot.mix)).toBe('on')
    engine.setGuitar('off')
    expect(effectiveGain(engine.snapshot.mix, 'guitar')).toBe(0)
    expect(effectiveGain(engine.snapshot.mix, 'rest')).toBe(1)
    expect(guitarMode(engine.snapshot.mix)).toBe('off')
    engine.setGuitar('only')
    expect(effectiveGain(engine.snapshot.mix, 'guitar')).toBe(1)
    expect(effectiveGain(engine.snapshot.mix, 'rest')).toBe(0)
    expect(guitarMode(engine.snapshot.mix)).toBe('only')
    engine.setGuitar('on')
    expect(effectiveGain(engine.snapshot.mix, 'rest')).toBe(1)
  })

  it('reads mixes saved with the old solo and mute buttons', () => {
    const m = (muted: boolean, solo: boolean) => ({ volume: 1, muted, solo })
    expect(guitarMode({ guitar: m(true, false), rest: m(false, false) })).toBe('off')
    expect(guitarMode({ guitar: m(false, false), rest: m(false, true) })).toBe('off')
    expect(guitarMode({ guitar: m(false, false), rest: m(true, false) })).toBe('only')
    expect(guitarMode({ guitar: m(false, true), rest: m(false, false) })).toBe('only')
  })
})

describe('loop points from the playhead', () => {
  const ready = () => {
    const s = setup(['guitar', 'rest'])
    s.makeReady()
    return s
  }

  it('marks A, then B makes the loop', () => {
    const { engine } = ready()
    engine.seek(2)
    engine.markLoopStart()
    expect(engine.snapshot.loop).toBeNull()
    expect(engine.snapshot.mark).toBe(2)
    engine.seek(5)
    engine.markLoopEnd()
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 5 })
    expect(engine.snapshot.loopOn).toBe(true)
    expect(engine.snapshot.mark).toBeNull()
  })

  it('B alone loops from the start; A and B move an existing loop', () => {
    const { engine } = ready()
    engine.seek(4)
    engine.markLoopEnd()
    expect(engine.snapshot.loop).toEqual({ a: 0, b: 4 })
    engine.seek(1)
    engine.markLoopStart()
    expect(engine.snapshot.loop).toEqual({ a: 1, b: 4 })
    engine.seek(7)
    engine.markLoopStart() // past B: the old loop stays until B confirms the new one
    expect(engine.snapshot.loop).toEqual({ a: 1, b: 4 })
    expect(engine.snapshot.loopOn).toBe(false)
    expect(engine.snapshot.mark).toBe(7)
    engine.seek(9)
    engine.markLoopEnd()
    expect(engine.snapshot.loop).toEqual({ a: 7, b: 9 })
  })
})

describe('a loop is hard to lose', () => {
  const ready = () => {
    const s = setup(['guitar', 'rest'])
    s.makeReady()
    return s
  }

  it('can be restored after clearing or replacing it', () => {
    const { engine } = ready()
    engine.setLoop(2, 5)
    engine.clearLoop()
    expect(engine.snapshot.previous).toEqual({ a: 2, b: 5 })
    engine.restoreLoop()
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 5 })
    engine.setLoop(6, 8)
    engine.restoreLoop()
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 5 })
  })

  it('switches off when a seek leaves it, and skips stay inside it', () => {
    const { engine } = ready()
    engine.setLoop(2, 5)
    engine.seek(3)
    engine.skip(5)
    expect(engine.snapshot.time).toBe(2)
    engine.skip(-5)
    expect(engine.snapshot.time).toBe(2)
    expect(engine.snapshot.loopOn).toBe(true)
    engine.seek(8)
    expect(engine.snapshot.loopOn).toBe(false)
    expect(engine.snapshot.loop).toEqual({ a: 2, b: 5 })
    expect(engine.snapshot.time).toBe(8)
  })
})
