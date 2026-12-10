import { describe, expect, it } from 'vitest'
import { formatTime, parseError, stageLabel, stemLabel } from './api'

describe('api helpers', () => {
  it('parses our error shape, FastAPI strings and junk', () => {
    const e = parseError(422, '{"detail":{"code":"too_long","message":"The song is longer than 10 minutes."}}')
    expect([e.status, e.code, e.message]).toEqual([422, 'too_long', 'The song is longer than 10 minutes.'])
    expect(parseError(404, '{"detail":"Not Found"}').message).toBe('Not Found')
    expect(parseError(502, '<html>Bad gateway</html>').message).toBe('The server answered HTTP 502.')
    expect(parseError(413, '').code).toBe('too_large')
    expect(parseError(0, '').code).toBe('network')
  })

  it('formats times and labels', () => {
    expect(formatTime(0)).toBe('0:00')
    expect(formatTime(125.9)).toBe('2:05')
    expect(formatTime(null)).toBe('–:––')
    expect(stemLabel('acoustic_guitar')).toBe('Acoustic guitar')
    expect(stemLabel('other_thing')).toBe('other_thing')
    expect(stageLabel('guitar_split')).toBe('Splitting electric / acoustic')
    expect(stageLabel('new_stage')).toBe('new stage')
  })
})
