import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import type { ChordSegment, ChordsInfo } from './api'
import { basicName, certainty, chordName, segmentAt, shownName } from './chords'
import { Chords } from './components/Chords'

const seg = (start: number, chord: string | null, level: 'high' | 'medium' | 'low', alt = 'D:maj'): ChordSegment => ({
  start, end: start + 2, kind: chord ? 'chord' : 'none', chord, level, score: 0.5, alt: { chord: alt, score: 0.3 },
})

afterEach(() => vi.unstubAllGlobals())

const serve = (...answers: Partial<ChordsInfo>[]) => {
  const fetch = vi.fn(async () =>
    Response.json({ status: 'none', available: true, error: null, result: null, ...(answers.length > 1 ? answers.shift() : answers[0]) }),
  )
  vi.stubGlobal('fetch', fetch)
  return fetch
}

test('names chords the way a guitarist writes them', () => {
  expect(['C:maj', 'A:min', 'Bb:maj7', 'F#:hdim7', 'G:maj/3', 'C:min/b3', 'E:sus4(b7)'].map(chordName)).toEqual([
    'C', 'Am', 'B♭maj7', 'F♯m7♭5', 'G/B', 'Cm/E♭', 'E7sus4',
  ])
  expect(['A:min7', 'G:maj/3', 'D:9'].map(basicName)).toEqual(['Am', 'G', 'D'])
})

test('shows no more detail than the score supports', () => {
  expect(shownName(seg(0, 'A:min7', 'high'))).toBe('Am7')
  expect(shownName(seg(0, 'A:min7', 'medium'))).toBe('Am')
  expect(shownName(seg(0, 'A:min7', 'low'))).toBe('Am?')
  expect(certainty(seg(0, 'A:min', 'low'))).toBe('Unsure: Am or D')
  expect(segmentAt([seg(0, 'C:maj', 'high'), seg(2, 'D:maj', 'high')], 2.5)).toBe(1)
})

test('asks for chords, waits, and shows them', async () => {
  const done = { status: 'done' as const, result: { fake: false, duration_s: 4, segments: [seg(0, 'G:maj', 'high'), seg(2, 'B:min', 'low')] } }
  const fetch = serve({}, { status: 'queued' }, done)
  const onSeek = vi.fn()
  render(<Chords jobId="job000001" time={0} onSeek={onSeek} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Find chords' }))
  expect((await screen.findByTestId('chord-now', {}, { timeout: 3000 })).textContent).toBe('G')
  expect(fetch.mock.calls.map((c) => (c as unknown as [string, RequestInit])[1].method)).toEqual(['GET', 'POST', 'GET'])
  fireEvent.click(screen.getByRole('button', { name: 'Next chord' }))
  expect(onSeek).toHaveBeenCalledWith(2)
  expect(screen.getByRole('button', { name: /Bm\?\. Unsure: Bm or D/ })).toBeTruthy()
})

test('says how to install it when it is missing', async () => {
  serve({ available: false })
  render(<Chords jobId="job000001" time={0} onSeek={() => {}} />)
  expect(await screen.findByText(/not installed/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Find chords' })).toBeNull()
})
