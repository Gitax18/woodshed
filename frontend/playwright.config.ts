import { existsSync, mkdirSync, rmSync } from 'node:fs'
import path from 'node:path'
import { defineConfig, devices } from '@playwright/test'

// Full-stack smoke test: the built frontend (make frontend-build) served by the real API, plus the worker, with
// stand-in models (`dev.py --fake`) and a throwaway data directory. `make e2e` builds first.
const PORT = Number(process.env.E2E_PORT ?? 8799)
const tmp = path.resolve(import.meta.dirname, 'e2e', '.tmp')
// This file is evaluated again in each test worker: only the first (main) process starts afresh.
if (!process.env.GI_E2E_DATA_DIR) {
  rmSync(tmp, { recursive: true, force: true })
  process.env.GI_E2E_DATA_DIR = path.join(tmp, `data-${Date.now()}`)
}
const dataDir = process.env.GI_E2E_DATA_DIR
mkdirSync(dataDir, { recursive: true })

// The cloud container that built this has a pre-installed Chromium that may not match @playwright/test's
// version; elsewhere (the Mac) run `npx playwright install chromium` once and the bundled one is used.
const preinstalled = '/opt/pw-browsers/chromium'
const executablePath = process.env.PW_CHROMIUM ?? (existsSync(preinstalled) ? preinstalled : undefined)

export default defineConfig({
  testDir: './e2e',
  timeout: 90_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: 'off',
    ...devices['Desktop Chrome'],
    launchOptions: { executablePath, args: ['--autoplay-policy=no-user-gesture-required'] },
  },
  webServer: {
    command: `uv run python scripts/dev.py --fake --no-reload --no-vite --port ${PORT}`,
    cwd: path.resolve(import.meta.dirname, '..'),
    url: `http://127.0.0.1:${PORT}/api/health`,
    env: { GI_DATA_DIR: dataDir, GI_E2E_TMP: tmp },
    reuseExistingServer: false,
    gracefulShutdown: { signal: 'SIGTERM', timeout: 15_000 }, // dev.py stops the API and worker cleanly
    timeout: 60_000,
    stdout: 'ignore',
    stderr: 'pipe',
  },
})
