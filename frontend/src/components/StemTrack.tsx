import type { Stem } from '../api'
import { stemLabel } from '../api'
import type { MediaLike, StemMix } from '../audio/engine'
import { Waveform } from './Waveform'

interface Props {
  stem: Stem
  peaks: number[] | null
  duration: number
  media: MediaLike
  mix: StemMix
  audible: boolean
  onMix: (change: Partial<StemMix>) => void
  onSolo: () => void
  onSeek: (t: number) => void
}

export function StemTrack({ stem, peaks, duration, media, mix, audible, onMix, onSolo, onSeek }: Props) {
  const label = stemLabel(stem.name)
  return (
    <div className={audible ? 'stem' : 'stem stem-silent'} data-stem={stem.name}>
      <div className="stem-head">
        <div className="stem-name">
          <span>{label}</span>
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
          <button
            type="button"
            className="toggle toggle-solo"
            aria-pressed={mix.solo}
            onClick={onSolo}
            title="Solo (S): hear only this stem; click again to undo"
          >
            S<span className="sr-only"> solo {label}</span>
          </button>
          <button
            type="button"
            className="toggle toggle-mute"
            aria-pressed={mix.muted}
            onClick={() => onMix({ muted: !mix.muted })}
            title="Mute (M)"
          >
            M<span className="sr-only"> mute {label}</span>
          </button>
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
        <Waveform peaks={peaks} duration={duration} media={media} label={label} muted={!audible} onSeek={onSeek} />
      ) : (
        <div className="waveform waveform-placeholder" aria-hidden="true" />
      )}
    </div>
  )
}
