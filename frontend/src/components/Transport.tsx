import { formatTime } from '../api'
import { PauseIcon, PlayIcon } from '../ui/icons'
import { GUITAR_MODES, MAX_RATE, MIN_RATE, type EngineSnapshot, type GuitarMode } from '../audio/engine'

interface Props {
  state: EngineSnapshot
  onToggle: () => void
  onSkip: (delta: number) => void
  onRate: (rate: number) => void
  onLoopOn: (on: boolean) => void
  onClearLoop: () => void
  onRestoreLoop: () => void
  onMarkStart: () => void
  onMarkEnd: () => void
  guitar: GuitarMode
  onGuitar: (mode: GuitarMode) => void
}

const PRESETS = [0.5, 0.7, 0.85, 1]

const GUITAR_TEXT: Record<GuitarMode, { label: string; help: string }> = {
  on: { label: 'On', help: 'The full song' },
  off: { label: 'Off', help: 'Play along: the song without the guitar' },
  only: { label: 'Only', help: 'Learn by ear: the guitar on its own' },
}

export function Transport({ state, onToggle, onSkip, onRate, onLoopOn, onClearLoop, onRestoreLoop, onMarkStart, onMarkEnd, guitar, onGuitar }: Props) {
  const pct = Math.round(state.rate * 100)
  return (
    <div className="transport">
      <div className="transport-main">
        <button type="button" className="icon-btn" onClick={() => onSkip(-5)} disabled={!state.ready} title="Back 5 s (←)">
          <span aria-hidden="true">−5 s</span>
          <span className="sr-only">Back 5 seconds</span>
        </button>
        <button
          type="button"
          className="play"
          onClick={onToggle}
          disabled={!state.ready}
          aria-label={state.playing ? 'Pause' : 'Play'}
          title="Play / pause (Space)"
        >
          {state.playing ? <PauseIcon size={24} /> : <PlayIcon size={24} />}
        </button>
        <button type="button" className="icon-btn" onClick={() => onSkip(5)} disabled={!state.ready} title="Forward 5 s (→)">
          <span aria-hidden="true">+5 s</span>
          <span className="sr-only">Forward 5 seconds</span>
        </button>
        <span className="time" aria-live="off" data-testid="time">
          {formatTime(state.time)} / {formatTime(state.duration)}
        </span>
      </div>

      <fieldset className="segmented">
        <legend>
          Guitar <kbd aria-hidden="true">G</kbd>
        </legend>
        {GUITAR_MODES.map((mode) => (
          <label key={mode} title={GUITAR_TEXT[mode].help}>
            <input type="radio" name="guitar" checked={guitar === mode} onChange={() => onGuitar(mode)} />
            <span>{GUITAR_TEXT[mode].label}</span>
          </label>
        ))}
      </fieldset>

      <div className="transport-speed">
        <label htmlFor="speed">Speed {pct} %</label>
        <input
          id="speed"
          type="range"
          min={MIN_RATE}
          max={MAX_RATE}
          step={0.05}
          value={state.rate}
          aria-valuetext={`${pct} percent`}
          onChange={(e) => onRate(Number(e.target.value))}
        />
        <span className="presets">
          {PRESETS.map((r) => (
            <button
              type="button"
              key={r}
              className="chip"
              aria-pressed={Math.abs(state.rate - r) < 0.001}
              onClick={() => onRate(r)}
            >
              {Math.round(r * 100)}%
            </button>
          ))}
        </span>
      </div>

      <div className="transport-loop">
        <button type="button" onClick={onMarkStart} disabled={!state.ready} title="Loop starts here (A)">
          Set start <kbd aria-hidden="true">A</kbd>
        </button>
        <button type="button" onClick={onMarkEnd} disabled={!state.ready} title="Loop ends here (B)">
          Set end <kbd aria-hidden="true">B</kbd>
        </button>
        {/* a fixed slot: creating a loop must not move the waveforms under the pointer */}
        <span className="loop-state" role="status">
          {state.mark !== null ? (
            <span className="hint">Starts {formatTime(state.mark)}, now set the end</span>
          ) : state.loop ? (
            <>
              <label className="check">
                <input type="checkbox" checked={state.loopOn} onChange={(e) => onLoopOn(e.target.checked)} />
                Loop {formatTime(state.loop.a)}–{formatTime(state.loop.b)}
              </label>
              <button type="button" className="link-btn" onClick={onClearLoop} title="Clear loop (Esc)">
                clear
              </button>
            </>
          ) : (
            <span className="hint">No loop</span>
          )}
          {state.previous && (
            <button type="button" className="link-btn" onClick={onRestoreLoop} title="Back to the last loop (U)">
              undo
            </button>
          )}
        </span>
      </div>
    </div>
  )
}
