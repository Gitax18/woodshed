// Chord labels as the model writes them ("A:min7", "G:maj/3") -> what a guitarist reads ("Am7", "G/B"),
// and how much of a chord to show for how sure the model is.
import type { ChordSegment } from './api'

const NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

const SUFFIX: Record<string, string> = {
  maj: '', min: 'm', '7': '7', maj7: 'maj7', min7: 'm7', dim: 'dim', dim7: 'dim7', hdim7: 'm7♭5', aug: 'aug',
  '9': '9', maj9: 'maj9', min9: 'm9', '11': '11', '13': '13', sus2: 'sus2', sus4: 'sus4', 'sus4(b7)': '7sus4',
}

/** The triad under a quality, without sevenths, extensions or bass note. */
const BASIC: Record<string, string> = {
  maj: '', '7': '', maj7: '', '9': '', maj9: '', '11': '', '13': '',
  min: 'm', min7: 'm', min9: 'm',
  dim: 'dim', dim7: 'dim', hdim7: 'dim', aug: 'aug', sus2: 'sus2', sus4: 'sus4', 'sus4(b7)': 'sus4',
}

const BASS_STEPS: Record<string, number> = { '2': 2, b3: 3, '3': 4, '5': 7, b7: 10 }

const pretty = (note: string) => note.replace('#', '♯').replace('b', '♭')

function parts(label: string) {
  const [root, rest = 'maj'] = label.split(':')
  const [quality, bass] = rest.split('/')
  return { root, quality, bass }
}

export function chordName(label: string): string {
  const { root, quality, bass } = parts(label)
  const at = NOTES.indexOf(root)
  const slash = bass && at >= 0 && bass in BASS_STEPS ? `/${pretty(NOTES[(at + BASS_STEPS[bass]) % 12])}` : ''
  return `${pretty(root)}${SUFFIX[quality] ?? quality}${slash}`
}

export function basicName(label: string): string {
  const { root, quality } = parts(label)
  return `${pretty(root)}${BASIC[quality] ?? quality}`
}

/** The text on a chord block: never more detail than the score supports. */
export function shownName(s: ChordSegment): string {
  if (s.kind === 'silent') return ''
  if (!s.chord) return s.level === 'low' ? '–?' : '–'
  if (s.level === 'high') return chordName(s.chord)
  return s.level === 'medium' ? basicName(s.chord) : `${basicName(s.chord)}?`
}

/** One sentence on how sure the model is about this segment. */
export function certainty(s: ChordSegment): string {
  if (s.kind === 'silent') return 'No guitar here'
  const other = s.alt?.chord ? chordName(s.alt.chord) : 'no chord'
  if (s.level === 'high') return s.chord ? 'Clear' : 'Guitar, but no chord'
  if (!s.chord) return `Unsure: maybe no chord, maybe ${other}`
  if (s.level === 'medium') {
    const full = chordName(s.chord)
    return full === basicName(s.chord) ? `Likely. Could also be ${other}` : `${basicName(s.chord)} is likely; the exact chord less so (${full} or ${other})`
  }
  return `Unsure: ${chordName(s.chord)} or ${other}`
}

/** Index of the segment playing at `time` (the last one that has started). */
export function segmentAt(segments: ChordSegment[], time: number): number {
  let at = 0
  for (let i = 1; i < segments.length && segments[i].start <= time + 0.05; i++) at = i
  return at
}
