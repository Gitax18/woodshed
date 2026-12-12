// Every song gets a factory finish and keeps it as the library changes.
// paint: the chip; on: text on paint; ink: accent on light ground; lift: accent on dark ground.
import type { CSSProperties } from 'react'

export interface Finish {
  name: string
  paint: string
  on: string
  ink: string
  lift: string
}

export const FINISHES: readonly Finish[] = [
  { name: 'Lake Blue', paint: '#2670a8', on: '#ffffff', ink: '#1d5c99', lift: '#7ab8ee' },
  { name: 'Fiesta Red', paint: '#c6372f', on: '#ffffff', ink: '#b32e27', lift: '#ff8d82' },
  { name: 'Surf Green', paint: '#9ed3b6', on: '#0f2a1e', ink: '#1b6b49', lift: '#9ed3b6' },
  { name: 'Shoreline Gold', paint: '#c4a768', on: '#241c08', ink: '#735b1c', lift: '#dcc187' },
  { name: 'Sonic Blue', paint: '#a9c9da', on: '#0e2331', ink: '#28607e', lift: '#a9c9da' },
  { name: 'Burgundy Mist', paint: '#86415a', on: '#ffffff', ink: '#86415a', lift: '#e79cb4' },
]

const KEY = 'gi:finish:'

/** A song is painted once, in the finish used least so far, and keeps it (remembered in this browser). */
export function finishFor(id: string): Finish {
  const used = FINISHES.map(() => 0)
  for (let i = 0; i < localStorage.length; i++) {
    const key = localStorage.key(i)
    if (key?.startsWith(KEY)) used[Number(localStorage.getItem(key))]++
  }
  const saved = localStorage.getItem(KEY + id)
  if (saved !== null && FINISHES[Number(saved)]) return FINISHES[Number(saved)]
  const next = used.indexOf(Math.min(...used))
  localStorage.setItem(KEY + id, String(next))
  return FINISHES[next]
}

export const forgetFinish = (id: string) => localStorage.removeItem(KEY + id)

/** Put on any element with class "finish": everything inside takes the song's colour as its accent. */
export function finishStyle(f: Finish): CSSProperties {
  return { '--paint': f.paint, '--on-paint': f.on, '--ink': f.ink, '--lift': f.lift } as CSSProperties
}

export const songName = (filename: string) => filename.replace(/\.[A-Za-z0-9]{1,5}$/, '').replace(/_+/g, ' ').trim() || filename
