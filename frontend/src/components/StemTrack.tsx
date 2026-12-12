import type { Stem } from '../api'
import { stemLabel } from '../api'
import type { Loop, MediaLike, StemMix } from '../audio/engine'
import { Waveform } from './Waveform'

interface Props {
  stem: Stem
  peaks: number[] | null
  duration: number
  media: MediaLike
  mix: StemMix
  audible: boolean
  onMix: (change: Partial<StemMix>) => void
  onSeek: (t: number) => void
  loop: Loop | null
  loopOn: boolean
  onLoopChange: (loop: Loop) => void
  mark: number | null
}

export function StemTrack({ stem, peaks, duration, media, mix, audible, onMix, ...waveform }: Props) {
  const label = stemLabel(stem.name)
  return (
    <div className={audible ? 'stem' : 'stem stem-silent'} data-stem={stem.name}>
      <div className="stem-head">
        <div className="stem-name">
          <span>{label}</span>
          {!audible && <span className="badge">silent</span>}
          {stem.name === 'ukulele' && (
            <span className="badge" title="Ukulele separation hasn't been evaluated yet (M3)">
              experimental
            </span>
          )}
          {stem.clipped && (
            <span className="badge badge-warn" title={`Peak level ${stem.peak_abs}: the file may clip`}>
              clips
            </span>
          )}
        </div>
        <div className="stem-controls">
          <input
            type="range"
            className="volume"
            min={0}
            max={1}
            step={0.01}
            value={mix.volume}
            onChange={(e) => onMix({ volume: Number(e.target.value) })}
            aria-label={`${label} volume`}
          />
          <span className="downloads">
            <a href={stem.wav_url} download>
              WAV
            </a>
            {stem.mp3_url && (
              <a href={stem.mp3_url} download>
                MP3
              </a>
            )}
          </span>
        </div>
      </div>
      {peaks ? (
        <Waveform peaks={peaks} duration={duration} media={media} label={label} muted={!audible} height={64} {...waveform} />
      ) : (
        <div className="waveform waveform-placeholder" aria-hidden="true" />
      )}
    </div>
  )
}
