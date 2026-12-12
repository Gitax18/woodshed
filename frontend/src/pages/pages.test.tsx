import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Job, ModelsInfo } from '../api'
import { JobPage } from './JobPage'
import { AddPage } from './AddPage'

const models = (samAvailable: boolean): ModelsInfo => ({
  fake: false,
  guitar_only: false,
  options: {
    guitar: { available: true, reason: null },
    hq: { available: true, reason: null },
    preclean: { available: true, reason: null },
    ukulele: samAvailable ? { available: true, reason: null } : { available: false, reason: 'Use Colab.' },
    split: samAvailable ? { available: true, reason: null } : { available: false, reason: 'Use Colab.' },
  },
  defaults: { guitar: true, ukulele: false, split: false, hq: false, preclean: false },
  sam: samAvailable
    ? { backend: 'fake', available: true, reason: null }
    : { backend: 'none', available: false, reason: 'SAM Audio is off on this machine. Separate on Colab and import the zip.' },
  missing_weights: [],
  limits: { max_upload_mb: 100, max_duration_s: 600, max_import_mb: 2048, ttl_hours: 24 },
})

const job = (over: Partial<Job> = {}): Job => ({
  id: 'abcdefgh1234',
  status: 'running',
  stage: 'guitar',
  progress: 0.3,
  error: null,
  cancel_requested: false,
  source: 'upload',
  filename: 'My Song.mp3',
  duration_s: 200,
  options: { guitar: true, ukulele: false, split: true, hq: false, preclean: false },
  created_at: '2026-12-09T10:00:00+00:00',
  started_at: '2026-12-09T10:00:01+00:00',
  finished_at: null,
  expires_at: '2026-12-10T10:00:00+00:00',
  events_url: '/api/jobs/abcdefgh1234/events',
  stems: [],
  downloads: {},
  ...over,
})

function mockFetch(routes: Record<string, unknown>) {
  const fn = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const key = Object.keys(routes).find((k) => url.startsWith(k))
    if (!key) return new Response('{"detail":{"code":"not_found","message":"nope"}}', { status: 404 })
    return new Response(JSON.stringify(routes[key]), { status: 200, headers: { 'Content-Type': 'application/json' } })
  })
  vi.stubGlobal('fetch', fn)
  return fn
}

class FakeEventSource {
  static last: FakeEventSource | null = null
  listeners = new Map<string, ((e: Event) => void)[]>()
  closed = false
  url: string
  constructor(url: string) {
    this.url = url
    FakeEventSource.last = this
  }
  addEventListener(type: string, fn: (e: Event) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn])
  }
  close() {
    this.closed = true
  }
  emit(type: string, data: unknown) {
    const e = new MessageEvent(type, { data: JSON.stringify(data) })
    for (const fn of this.listeners.get(type) ?? []) fn(e)
  }
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('AddPage', () => {
  it('shows no options or Colab import in guitar-only mode', async () => {
    mockFetch({ '/api/models': { ...models(false), guitar_only: true }, '/api/jobs': { jobs: [] } })
    render(
      <MemoryRouter>
        <AddPage />
      </MemoryRouter>,
    )
    expect(await screen.findByText(/You get two stems/)).toBeTruthy()
    expect(screen.queryAllByRole('checkbox')).toHaveLength(0)
    expect(screen.queryByText(/Colab/)).toBeNull()
    expect(screen.getByRole('button', { name: 'Separate' })).toBeTruthy()
  })

  it('disables ukulele and split with the reason when SAM is unavailable', async () => {
    mockFetch({ '/api/models': models(false), '/api/jobs': { jobs: [] } })
    render(
      <MemoryRouter>
        <AddPage />
      </MemoryRouter>,
    )
    expect(await screen.findByTestId('sam-reason')).toHaveProperty('textContent', expect.stringContaining('Colab'))
    expect((screen.getByRole('checkbox', { name: /ukulele/i }) as HTMLInputElement).disabled).toBe(true)
    expect((screen.getByRole('checkbox', { name: /split/i }) as HTMLInputElement).disabled).toBe(true)
    expect((screen.getByRole('checkbox', { name: /^guitar/i }) as HTMLInputElement).checked).toBe(true)
  })

  it('greys out HQ when the evaluation turned it off', async () => {
    const m = models(true)
    m.options.hq = { available: false, reason: 'HQ mode is off' }
    mockFetch({ '/api/models': m, '/api/jobs': { jobs: [] } })
    render(
      <MemoryRouter>
        <AddPage />
      </MemoryRouter>,
    )
    const hq = (await screen.findByRole('checkbox', { name: /HQ guitar/i })) as HTMLInputElement
    await waitFor(() => expect(hq.disabled).toBe(true))
    expect(screen.getByText(/did not beat the single model/)).toBeTruthy()
  })

  it('offers ukulele and split when SAM is available', async () => {
    mockFetch({ '/api/models': models(true) })
    render(
      <MemoryRouter>
        <AddPage />
      </MemoryRouter>,
    )
    await waitFor(() => expect((screen.getByRole('checkbox', { name: /ukulele/i }) as HTMLInputElement).disabled).toBe(false))
    expect(screen.queryByTestId('sam-reason')).toBeNull()
    expect((screen.getByRole('button', { name: 'Separate' }) as HTMLButtonElement).disabled).toBe(true) // no file yet
  })
})

describe('JobPage', () => {
  it('shows live progress from SSE, then the player', async () => {
    vi.stubGlobal('EventSource', FakeEventSource)
    mockFetch({ '/api/jobs/abcdefgh1234': job() })
    render(
      <MemoryRouter initialEntries={['/jobs/abcdefgh1234']}>
        <Routes>
          <Route path="/jobs/:id" element={<JobPage />} />
        </Routes>
      </MemoryRouter>,
    )
    expect((await screen.findByTestId('stage')).textContent).toBe('Separating guitar')
    const es = FakeEventSource.last!
    expect(es.url).toBe('/api/jobs/abcdefgh1234/events')
    act(() => es.emit('progress', { status: 'running', stage: 'guitar_split', progress: 0.7 }))
    expect(screen.getByTestId('stage').textContent).toBe('Splitting electric / acoustic')
    expect(screen.getByText('70 %')).toBeTruthy()

    const stems = ['guitar', 'electric_guitar', 'acoustic_guitar', 'rest'].map((name) => ({
      name,
      peak_abs: 0.5,
      clipped: false,
      wav_url: `/api/jobs/abcdefgh1234/stems/${name}.wav`,
      mp3_url: `/api/jobs/abcdefgh1234/stems/${name}.mp3`,
      peaks_url: null,
    }))
    act(() =>
      es.emit('done', job({ status: 'done', stage: 'done', progress: 1, stems, downloads: { wav: '/w.zip', mp3: '/m.zip' } })),
    )
    expect(es.closed).toBe(true)
    expect(await screen.findByLabelText('Stem player')).toBeTruthy()
    expect(screen.getAllByText(/^(Guitar|Electric guitar|Acoustic guitar|Rest of the mix)$/, { selector: '.stem-name span' })).toHaveLength(4)
    expect(screen.getByRole('link', { name: 'MP3 zip' }).getAttribute('href')).toBe('/m.zip')
    expect(screen.getByRole('button', { name: 'Play' })).toHaveProperty('disabled', true) // stems not loaded in jsdom
  })

  it('shows a failed job with its message', async () => {
    vi.stubGlobal('EventSource', FakeEventSource)
    mockFetch({ '/api/jobs/abcdefgh1234': job({ status: 'error', error: 'Ran out of memory while separating.' }) })
    render(
      <MemoryRouter initialEntries={['/jobs/abcdefgh1234']}>
        <Routes>
          <Route path="/jobs/:id" element={<JobPage />} />
        </Routes>
      </MemoryRouter>,
    )
    expect(await screen.findByText('Ran out of memory while separating.')).toBeTruthy()
    expect(screen.getByText(/worker.log/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
  })

  it('explains a failure in plain words and keeps the raw error folded away', async () => {
    vi.stubGlobal('EventSource', FakeEventSource)
    mockFetch({ '/api/jobs/abcdefgh1234': job({ status: 'error', error: 'Separation failed: RuntimeError: bad tensor' }) })
    render(
      <MemoryRouter initialEntries={['/jobs/abcdefgh1234']}>
        <Routes>
          <Route path="/jobs/:id" element={<JobPage />} />
        </Routes>
      </MemoryRouter>,
    )
    expect(await screen.findByText(/Something went wrong while separating/)).toBeTruthy()
    expect(screen.getByText(/bad tensor/).closest('details')?.open).toBe(false)
  })

  it('says when a job is gone', async () => {
    mockFetch({})
    render(
      <MemoryRouter initialEntries={['/jobs/zzzzzzzz']}>
        <Routes>
          <Route path="/jobs/:id" element={<JobPage />} />
        </Routes>
      </MemoryRouter>,
    )
    expect(await screen.findByText('Song not found')).toBeTruthy()
  })
})
