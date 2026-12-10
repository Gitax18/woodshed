// Waveform peaks written by the backend (backend/app/audio/peaks.py, version 1):
// {"version":1,"sample_rate":44100,"samples_per_peak":441,"duration":213.4,"peaks":[[0.12, ...]]}

export interface Peaks {
  duration: number
  data: number[]
}

export function parsePeaks(doc: unknown): Peaks {
  const d = doc as { version?: unknown; duration?: unknown; peaks?: unknown }
  if (!d || d.version !== 1 || typeof d.duration !== 'number' || !Array.isArray(d.peaks) || !Array.isArray(d.peaks[0])) {
    throw new Error('unsupported peaks file')
  }
  return { duration: d.duration, data: (d.peaks[0] as unknown[]).map((v) => (typeof v === 'number' ? v : 0)) }
}

export async function fetchPeaks(url: string, signal?: AbortSignal): Promise<Peaks> {
  const resp = await fetch(url, { signal })
  if (!resp.ok) throw new Error(`peaks: HTTP ${resp.status}`)
  return parsePeaks(await resp.json())
}

/** Element-wise max of several peak arrays (the overview waveform above the stems). */
export function mergePeaks(all: Peaks[]): Peaks {
  if (all.length === 0) return { duration: 0, data: [] }
  const len = Math.max(...all.map((p) => p.data.length))
  const data = new Array<number>(len).fill(0)
  for (const p of all) {
    for (let i = 0; i < p.data.length; i++) if (p.data[i] > data[i]) data[i] = p.data[i]
  }
  return { duration: Math.max(...all.map((p) => p.duration)), data }
}

/** Scale every stem by the same factor so the loudest peak of the song reaches `target`: quiet stems stay
 *  visibly quieter than loud ones (unlike per-waveform normalisation), but a quiet song still fills the rows. */
export function normalizeTogether(all: Record<string, Peaks>, target = 0.95): Record<string, Peaks> {
  const max = Math.max(0, ...Object.values(all).flatMap((p) => p.data))
  if (max <= 1e-4) return all
  const k = target / max
  return Object.fromEntries(
    Object.entries(all).map(([name, p]) => [name, { duration: p.duration, data: p.data.map((v) => Math.min(1, v * k)) }]),
  )
}
