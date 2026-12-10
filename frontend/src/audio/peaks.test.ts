import { describe, expect, it } from 'vitest'
import { mergePeaks, normalizeTogether, parsePeaks } from './peaks'

describe('peaks', () => {
  it('parses version 1 and rejects anything else', () => {
    expect(parsePeaks({ version: 1, duration: 2, peaks: [[0.1, 0.5]] })).toEqual({ duration: 2, data: [0.1, 0.5] })
    expect(() => parsePeaks({ version: 2, duration: 2, peaks: [[0]] })).toThrow()
    expect(() => parsePeaks({ version: 1, peaks: [[0]] })).toThrow()
    expect(() => parsePeaks(null)).toThrow()
  })

  it('merges with an element-wise max', () => {
    const m = mergePeaks([
      { duration: 1, data: [0.1, 0.9, 0.2] },
      { duration: 1.02, data: [0.5, 0.1] },
    ])
    expect(m).toEqual({ duration: 1.02, data: [0.5, 0.9, 0.2] })
    expect(mergePeaks([])).toEqual({ duration: 0, data: [] })
  })

  it('normalises all stems by one factor, keeping their relative levels', () => {
    const n = normalizeTogether({ a: { duration: 1, data: [0.1, 0.2] }, b: { duration: 1, data: [0.05] } }, 1)
    expect(n.a.data).toEqual([0.5, 1])
    expect(n.b.data).toEqual([0.25])
    const silent = { a: { duration: 1, data: [0, 0] } }
    expect(normalizeTogether(silent)).toBe(silent)
  })
})
