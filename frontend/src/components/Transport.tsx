import { formatTime } from '../api'
import { MAX_RATE, MIN_RATE, type EngineSnapshot } from '../audio/engine'

interface Props {
  state: EngineSnapshot
  onToggle: () => void
  onSkip: (delta: number) => void
  onRate: (rate: number) => void
  onLoopOn: (on: boolean) => void
  onClearLoop: () => void
}

const PRESETS = [0.5, 0.7, 0.85, 1]

export function Transport({ state, onToggle, onSkip, onRate, onLoopOn, onClearLoop }: Props) {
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
          {state.playing ? '❚❚' : '▶'}
        </button>
        <button type="button" className="icon-btn" onClick={() => onSkip(5)} disabled={!state.ready} title="Forward 5 s (→)">
          <span aria-hidden="true">+5 s</span>
          <span className="sr-only">Forward 5 seconds</span>
        </button>
        <span className="time" aria-live="off" data-testid="time">
          {formatTime(state.time)} / {formatTime(state.duration)}
        </span>
      </div>

      <div className="transport-speed">
        <label htmlFor="speed">Speed {pct} %</label>
        <input
          id="speed"
          type="range"
          min={MIN_RATE}
          max={MAX_RATE}
          step={0.05}
          value={state.rate}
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
        {state.loop ? (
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
          <span className="hint">Drag across the top waveform to loop a section</span>
        )}
      </div>
    </div>
  )
}
