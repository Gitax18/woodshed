// The little waveform on a chip: the guitar stem's peaks, reduced to a few bars. Loaded when the chip is near.
import { useEffect, useRef, useState } from 'react'
import { fetchPeaks } from '../audio/peaks'

const BARS = 44
const cache = new Map<string, number[]>()

export function reduce(data: number[], n = BARS): number[] {
  if (data.length === 0) return []
  const out = Array.from({ length: n }, (_, i) => {
    const from = Math.floor((i * data.length) / n)
    const to = Math.max(from + 1, Math.floor(((i + 1) * data.length) / n))
    let sum = 0
    for (let j = from; j < to; j++) sum += data[j] ?? 0
    return sum / (to - from)
  })
  const max = Math.max(...out) || 1
  return out.map((v) => v / max)
}

export function Thumb({ url }: { url: string | null }) {
  const ref = useRef<SVGSVGElement>(null)
  const [bars, setBars] = useState<number[] | null>(() => (url ? (cache.get(url) ?? null) : null))

  useEffect(() => {
    if (!url || bars || !ref.current) return
    const ctrl = new AbortController()
    const load = () =>
      fetchPeaks(url, ctrl.signal)
        .then((p) => {
          const next = reduce(p.data)
          cache.set(url, next)
          setBars(next)
        })
        .catch(() => undefined) // a chip without its waveform still works
    if (typeof IntersectionObserver === 'undefined') {
      void load()
      return () => ctrl.abort()
    }
    const seen = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      seen.disconnect()
      void load()
    }, { rootMargin: '400px' })
    seen.observe(ref.current)
    return () => {
      seen.disconnect()
      ctrl.abort()
    }
  }, [url, bars])

  return (
    <svg ref={ref} className="thumb" viewBox={`0 0 ${BARS * 5} 60`} preserveAspectRatio="none" aria-hidden="true">
      {(bars ?? Array<number>(BARS).fill(0)).map((v, i) => {
        const h = 3 + v * 54
        return <rect key={i} x={i * 5 + 1} y={(60 - h) / 2} width="3" height={h} rx="1.5" />
      })}
    </svg>
  )
}
