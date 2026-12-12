// wavesurfer.js renders only (DECISIONS D30): peaks + duration come from <stem>.peaks.json, and `media` is the
// engine's own <audio> element, so the cursor follows real playback and nothing is fetched or decoded twice.
// Clicking seeks the whole engine through onSeek. With `loop` props it also hosts the A–B loop region.
import { useEffect, useRef } from 'react'
import WaveSurfer from 'wavesurfer.js'
import RegionsPlugin, { type Region } from 'wavesurfer.js/plugins/regions'
import type { Loop, MediaLike } from '../audio/engine'

interface Props {
  peaks: number[]
  duration: number
  media: MediaLike
  height?: number
  label: string
  muted?: boolean
  onSeek: (time: number) => void
  loop?: Loop | null
  loopOn?: boolean
  onLoopChange?: (loop: Loop) => void
  mark?: number | null
}

/** Read from the waveform's own element: a song page overrides the colours with its finish. */
function cssVar(el: Element | null, name: string, fallback: string): string {
  const v = getComputedStyle(el ?? document.documentElement).getPropertyValue(name).trim()
  return v || fallback
}

const LOOP_ID = 'ab-loop'
type Regions = ReturnType<typeof RegionsPlugin.create>

function drawLoop(el: Element | null, plugin: Regions | null, loop: Loop | null, loopOn: boolean, drawing: { current: boolean }) {
  if (!plugin) return
  const current = plugin.getRegions()[0]
  if (!loop) {
    plugin.clearRegions()
    return
  }
  const color = loopOn ? cssVar(el, '--loop', 'rgba(31,111,235,0.18)') : cssVar(el, '--loop-off', 'rgba(128,128,128,0.15)')
  if (current && Math.abs(current.start - loop.a) < 0.01 && Math.abs(current.end - loop.b) < 0.01) {
    current.setOptions({ color })
    return
  }
  drawing.current = true
  try {
    plugin.clearRegions()
    plugin.addRegion({ id: LOOP_ID, start: loop.a, end: loop.b, color, drag: true, resize: true })
  } finally {
    drawing.current = false
  }
}

export function Waveform({ peaks, duration, media, height = 56, label, muted, onSeek, loop, loopOn, onLoopChange, mark }: Props) {
  const container = useRef<HTMLDivElement>(null)
  const ws = useRef<WaveSurfer | null>(null)
  const regions = useRef<Regions | null>(null)
  const drawing = useRef(false) // true while we draw the region ourselves: not a user edit
  const onSeekRef = useRef(onSeek)
  const onLoopRef = useRef(onLoopChange)
  onSeekRef.current = onSeek
  onLoopRef.current = onLoopChange
  const loopRef = useRef<Loop | null>(loop ?? null)
  const loopOnRef = useRef(!!loopOn)
  loopRef.current = loop ?? null
  loopOnRef.current = !!loopOn
  const withLoop = onLoopChange !== undefined

  useEffect(() => {
    if (!container.current) return
    const instance = WaveSurfer.create({
      container: container.current,
      media: media as HTMLMediaElement,
      peaks: [peaks],
      duration,
      height,
      waveColor: cssVar(container.current, '--wave', '#8a94a6'),
      progressColor: cssVar(container.current, '--wave-progress', '#1f6feb'),
      cursorColor: cssVar(container.current, '--cursor', '#d1242f'),
      cursorWidth: 3,
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      normalize: false,
      interact: true,
      autoScroll: false,
      autoCenter: false,
    })
    ws.current = instance
    const offInteract = instance.on('interaction', (t: number) => onSeekRef.current(t))
    let offDrag: (() => void) | undefined
    if (withLoop) {
      const plugin = instance.registerPlugin(RegionsPlugin.create())
      regions.current = plugin
      offDrag = plugin.enableDragSelection({ color: cssVar(container.current, '--loop', 'rgba(31,111,235,0.18)'), id: LOOP_ID })
      const report = (r: Region) => {
        if (!drawing.current) onLoopRef.current?.({ a: r.start, b: r.end })
      }
      plugin.on('region-created', (r: Region) => {
        if (drawing.current) return
        for (const other of plugin.getRegions()) if (other !== r) other.remove() // one loop at a time
        report(r)
      })
      plugin.on('region-updated', report)
      drawLoop(container.current, plugin, loopRef.current, loopOnRef.current, drawing)
    }
    return () => {
      offInteract()
      offDrag?.()
      regions.current = null
      ws.current = null
      instance.destroy() // external media: wavesurfer leaves the engine's element alone
    }
  }, [peaks, duration, media, height, withLoop])

  // keep the drawn loop region in step with the engine (loop set from the keyboard, cleared, restored)
  useEffect(() => drawLoop(container.current, regions.current, loop ?? null, !!loopOn, drawing), [loop, loopOn])

  return (
    <div className="wave-wrap">
      <div
        ref={container}
        className={muted ? 'waveform waveform-muted' : 'waveform'}
        role="slider"
        aria-label={`${label} waveform: click to seek`}
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(media.currentTime)}
        tabIndex={-1}
      />
      {mark != null && duration > 0 && (
        <span className="mark" style={{ left: `${(mark / duration) * 100}%` }} aria-hidden="true">
          A
        </span>
      )}
    </div>
  )
}
