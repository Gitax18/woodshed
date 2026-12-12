import { beforeEach, describe, expect, it } from 'vitest'
import { FINISHES, finishFor, songName } from './finishes'

beforeEach(() => localStorage.clear())

describe('finishes', () => {
  it('gives the first six songs six different finishes, and each song keeps its own', () => {
    const ids = ['a1', 'b2', 'c3', 'd4', 'e5', 'f6']
    const first = ids.map((id) => finishFor(id).name)
    expect(new Set(first).size).toBe(FINISHES.length)
    expect(ids.map((id) => finishFor(id).name)).toEqual(first)
  })

  it('makes a readable song name from a file name', () => {
    expect(songName('Porch_Light.mp3')).toBe('Porch Light')
  })
})
