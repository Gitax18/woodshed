import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Job } from '../api'
import { guitarMode } from '../audio/engine'
import { Player } from './Player'

const stem = (name: string) => ({
  name,
  peak_abs: null,
  clipped: false,
  wav_url: `/${name}.wav`,
  mp3_url: `/${name}.mp3`,
  peaks_url: null,
})
const job = { id: 'k', duration_s: 10, stems: [stem('guitar'), stem('rest')], downloads: {} } as unknown as Job

function setup() {
  render(<Player job={job} />)
  const engine = window.__giEngine!
  return { engine, toggle: vi.spyOn(engine, 'toggle').mockResolvedValue() }
}
const press = (key: string, target: Element = document.body) => fireEvent.keyDown(target, { key })

beforeEach(() => localStorage.clear())
afterEach(cleanup)

describe('player keyboard', () => {
  it('Space plays after a mouse click on a button', () => {
    const { toggle } = setup()
    const chip = screen.getByRole('button', { name: '70%' })
    fireEvent.pointerDown(chip)
    chip.focus()
    expect(press(' ', chip)).toBe(false) // default prevented: the chip is not clicked again
    expect(toggle).toHaveBeenCalledTimes(1)
  })

  it('Space still activates a button reached with Tab', () => {
    const { toggle } = setup()
    const chip = screen.getByRole('button', { name: '70%' })
    press('Tab')
    chip.focus()
    expect(press(' ', chip)).toBe(true)
    expect(toggle).not.toHaveBeenCalled()
  })

  it('keeps Space, L and Escape working with a slider focused', () => {
    const { engine, toggle } = setup()
    const slider = screen.getByRole('slider', { name: /speed/i })
    const clear = vi.spyOn(engine, 'clearLoop')
    const loopOn = vi.spyOn(engine, 'setLoopOn')
    press(' ', slider)
    press('l', slider)
    press('Escape', slider)
    expect(toggle).toHaveBeenCalledTimes(1)
    expect(loopOn).toHaveBeenCalledTimes(1)
    expect(clear).toHaveBeenCalledTimes(1)
  })

  it('leaves arrows to a slider reached with Tab', () => {
    const { engine } = setup()
    const skip = vi.spyOn(engine, 'skip')
    press('Tab')
    expect(press('ArrowLeft', screen.getByRole('slider', { name: /speed/i }))).toBe(true)
    expect(skip).not.toHaveBeenCalled()
  })

  it('seeks with arrows after the switch was clicked, without moving the switch', () => {
    const { engine } = setup()
    const skip = vi.spyOn(engine, 'skip')
    const off = screen.getByRole('radio', { name: 'Off' })
    fireEvent.pointerDown(off)
    expect(press('ArrowRight', off)).toBe(false)
    expect(press('ArrowDown', off)).toBe(false)
    expect(skip.mock.calls).toEqual([[5]])
  })

  it('has keys for the loop points, restart, speed and the guitar switch', () => {
    const { engine } = setup()
    const start = vi.spyOn(engine, 'markLoopStart')
    const end = vi.spyOn(engine, 'markLoopEnd')
    const restart = vi.spyOn(engine, 'restart')
    press('a')
    press('b')
    press('r')
    expect([start, end, restart].map((s) => s.mock.calls.length)).toEqual([1, 1, 1])
    press('-')
    expect(engine.snapshot.rate).toBeCloseTo(0.95)
    press('+')
    expect(engine.snapshot.rate).toBe(1)
    press('g')
    expect(guitarMode(engine.snapshot.mix)).toBe('off')
    press('g')
    expect(guitarMode(engine.snapshot.mix)).toBe('only')
    press('g')
    expect(guitarMode(engine.snapshot.mix)).toBe('on')
  })

  it('has one guitar switch and no solo or mute buttons', () => {
    const { engine } = setup()
    fireEvent.click(screen.getByRole('radio', { name: 'Only' }))
    expect(guitarMode(engine.snapshot.mix)).toBe('only')
    expect(screen.queryByRole('button', { name: /solo|mute/i })).toBeNull()
  })
})
