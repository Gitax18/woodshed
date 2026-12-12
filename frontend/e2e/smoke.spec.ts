import { execFileSync } from 'node:child_process'
import path from 'node:path'
import { expect, test, type Page } from '@playwright/test'

const tmp = path.resolve(import.meta.dirname, '.tmp')
const song = path.join(tmp, 'Smoke Test Song.mp3')

test.beforeAll(() => {
  // 20 s stereo MP3: two tones with a slow tremolo, so the waveforms have some shape
  execFileSync('ffmpeg', [
    '-nostdin', '-v', 'error', '-y',
    '-f', 'lavfi', '-i', 'sine=frequency=196:duration=20',
    '-f', 'lavfi', '-i', 'sine=frequency=1760:duration=20',
    '-filter_complex', '[0][1]amix=inputs=2,tremolo=f=0.5:d=0.8,volume=2[a]',
    '-map', '[a]', '-ac', '2', '-c:a', 'libmp3lame', '-b:a', '192k', song,
  ])
})

const engine = <T>(page: Page, fn: string) => page.evaluate(`(() => { const e = window.__giEngine; return ${fn} })()`) as Promise<T>

test('upload, progress, practise with the stems, download, reload', async ({ page, request }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))

  // guitar only: no options to choose
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Your songs' })).toBeVisible()
  await page.locator('header').getByRole('link', { name: 'Add a song' }).click()
  await expect(page.getByRole('heading', { name: 'Add a song' })).toBeVisible()
  await page.getByTestId('song-input').setInputFiles(song)
  await expect(page.getByText(/You get two stems/)).toBeVisible()
  await expect(page.getByRole('checkbox')).toHaveCount(0)
  await page.getByRole('button', { name: 'Separate' }).click()
  await expect(page).toHaveURL(/\/jobs\/[\w-]+$/)

  // the job finishes and the player shows one row per stem
  await expect(page.locator('.stem')).toHaveCount(2, { timeout: 60_000 })
  const names = await page.locator('.stem').evaluateAll((els) => els.map((e) => (e as HTMLElement).dataset.stem))
  expect(names).toEqual(['guitar', 'rest'])
  await expect(page.locator('.overview canvas').first()).toBeVisible()
  const play = page.getByRole('button', { name: 'Play' })
  await expect(play).toBeEnabled()

  // play: time advances
  await play.click()
  await expect.poll(() => engine<number>(page, 'e.snapshot.time')).toBeGreaterThan(1)

  // guitar only: every other stem is silent
  await page.getByText('Only', { exact: true }).click()
  // (gains ramp over ~15 ms to avoid clicks, so poll)
  await expect
    .poll(async () => {
      const gains = await engine<Record<string, number>>(page, 'e.stats().gains')
      return Object.entries(gains).map(([k, g]) => `${k}:${g > 0.99 ? 1 : g < 0.001 ? 0 : 'ramping'}`)
    })
    .toEqual(['guitar:1', 'rest:0'])

  // 70 %: every element slowed down with pitch preserved
  await page.getByRole('button', { name: '70%' }).click()
  const stats0 = await engine<{ rates: number[]; preservesPitch: boolean[] }>(page, 'e.stats()')
  expect(stats0.rates.every((r) => Math.abs(r - 0.7) < 0.03)).toBe(true)
  expect(stats0.preservesPitch.every(Boolean)).toBe(true)

  // the stems stay together
  await engine(page, 'e.resetStats()')
  await page.waitForTimeout(8_000)
  const drift = await engine<{ maxMs: number; samples: number }>(page, 'e.stats()')
  expect(drift.samples).toBeGreaterThan(50)
  expect(drift.maxMs).toBeLessThan(60)

  // A–B loop by dragging across the overview; playback wraps inside it
  const box = (await page.locator('.overview .waveform').boundingBox())!
  await page.mouse.move(box.x + box.width * 0.1, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.2, box.y + box.height / 2, { steps: 8 })
  await page.mouse.up()
  const loop = await engine<{ a: number; b: number }>(page, 'e.snapshot.loop')
  expect(loop.b - loop.a).toBeGreaterThan(1)
  await expect(page.getByText(/^Loop \d:\d\d–\d:\d\d$/)).toBeVisible()
  await page.waitForTimeout(Math.ceil(((loop.b - loop.a) / 0.7) * 1000) + 1500) // longer than one pass
  const t = await engine<number>(page, 'e.snapshot.time')
  expect(t).toBeGreaterThanOrEqual(loop.a - 0.05)
  expect(t).toBeLessThanOrEqual(loop.b + 0.05)
  await page.keyboard.press('Escape')
  expect(await engine(page, 'e.snapshot.loop')).toBeNull()
  await page.keyboard.press('Space')
  expect(await engine(page, 'e.snapshot.playing')).toBe(false)

  // chords: asked for, computed by the worker (stand-in), shown, and clickable
  await page.getByRole('button', { name: 'Find chords' }).click()
  await expect(page.getByTestId('chord-now')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.chord-lane .chord')).toHaveCount(20)
  await page.locator('.chord-lane .chord').nth(2).click()
  expect(await engine<number>(page, 'e.snapshot.time')).toBeCloseTo(2, 0)
  await expect(page.getByTestId('chord-now')).toHaveText('Am?')

  // downloads
  for (const href of [
    await page.locator('[data-stem=guitar] a', { hasText: 'WAV' }).getAttribute('href'),
    await page.locator('[data-stem=rest] a', { hasText: 'MP3' }).getAttribute('href'),
    await page.getByRole('link', { name: 'MP3 zip' }).getAttribute('href'),
  ]) {
    expect((await request.get(href!)).status()).toBe(200)
  }
  const wavZip = await request.get((await page.getByRole('link', { name: 'WAV zip' }).getAttribute('href'))!)
  expect(wavZip.status()).toBe(200)

  // a reload of /jobs/<id> works (SPA fallback) and keeps the practice settings
  await page.reload()
  await expect(page.locator('.stem')).toHaveCount(2)
  await expect(page.getByRole('button', { name: '70%' })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('radio', { name: 'Only' })).toBeChecked()

  await page.goto('/')
  const chip = page.getByRole('link', { name: 'Smoke Test Song' }).first()
  await expect(chip).toBeVisible()
  await chip.click()
  await expect(page.locator('.stem')).toHaveCount(2)

  expect(errors).toEqual([])
})
