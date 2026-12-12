import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job } from '../api'
import { LibraryPage } from './LibraryPage'

const song = (id: string, filename: string, over: Partial<Job> = {}) =>
  ({
    id,
    filename,
    status: 'done',
    stage: 'done',
    progress: 1,
    duration_s: 185,
    created_at: '2026-12-09T10:00:00+00:00',
    stems: [],
    ...over,
  }) as unknown as Job

function serve(jobs: Job[]) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === 'DELETE') return new Response(null, { status: 204 })
    const body = String(input).startsWith('/api/models')
      ? { fake: false, guitar_only: true, missing_weights: [], options: {}, defaults: {}, sam: { available: false }, limits: { max_upload_mb: 100, max_duration_s: 600, ttl_hours: 0 } }
      : { jobs }
    return new Response(JSON.stringify(body), { status: 200 })
  })
  vi.stubGlobal('fetch', fn)
  return fn
}
const show = () =>
  render(
    <MemoryRouter>
      <LibraryPage />
    </MemoryRouter>,
  )

beforeEach(() => localStorage.clear())
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('LibraryPage', () => {
  it('lists songs by name, with length and saved loop, and searches them', async () => {
    localStorage.setItem('gi:player:aaaaaaaa', JSON.stringify({ loop: { a: 72, b: 91 } }))
    serve([song('aaaaaaaa', 'Slow Tide.mp3'), song('bbbbbbbb', 'Porch_Light.wav')])
    show()
    expect((await screen.findByRole('link', { name: 'Slow Tide' })).getAttribute('href')).toBe('/jobs/aaaaaaaa')
    expect(screen.getByText('Loop 1:12–1:31')).toBeTruthy()
    expect(screen.getByText(/2 songs, kept until you delete them/)).toBeTruthy()
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search songs' }), { target: { value: 'porch' } })
    expect(screen.queryByRole('link', { name: 'Slow Tide' })).toBeNull()
    expect(screen.getByRole('link', { name: 'Porch Light' })).toBeTruthy()
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search songs' }), { target: { value: 'zzz' } })
    expect(screen.getByText(/No song matches/)).toBeTruthy()
  })

  it('shows progress and failure on the chip', async () => {
    serve([
      song('aaaaaaaa', 'One.mp3', { status: 'running', stage: 'guitar', progress: 0.42 }),
      song('bbbbbbbb', 'Two.mp3', { status: 'error' }),
    ])
    show()
    expect(await screen.findByText('Separating guitar 42 %')).toBeTruthy()
    expect(screen.getByText('Could not separate')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Delete One' })).toBeNull()
  })

  it('deletes after asking', async () => {
    const fetch = serve([song('aaaaaaaa', 'One.mp3')])
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    show()
    fireEvent.click(await screen.findByRole('button', { name: 'Delete One' }))
    await waitFor(() => expect(fetch.mock.calls.some(([u, i]) => u === '/api/jobs/aaaaaaaa' && i?.method === 'DELETE')).toBe(true))
  })

  it('offers the upload box when there are no songs', async () => {
    serve([])
    show()
    expect(await screen.findByText('Drop a song here')).toBeTruthy()
    expect(screen.queryByRole('searchbox')).toBeNull()
  })
})
