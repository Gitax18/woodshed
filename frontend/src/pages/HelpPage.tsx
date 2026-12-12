const KEYS: [string[], string][] = [
  [['Space'], 'Play or pause'],
  [['←', '→'], 'Back or forward 5 seconds'],
  [['-', '+'], 'Slower or faster'],
  [['G'], 'Guitar: on, off, only'],
  [['A'], 'Loop starts here'],
  [['B'], 'Loop ends here'],
  [['L'], 'Loop on or off'],
  [['R'], 'Back to the start of the loop'],
  [['Esc'], 'Clear the loop'],
  [['U'], 'Bring the last loop back'],
]

export function HelpPage() {
  return (
    <div className="page narrow">
      <h1>Help</h1>
      <section className="panel prose">
        <h2>Practising a part</h2>
        <p>
          Open a song. Set the guitar to <strong>Only</strong> to learn the part by ear, and to <strong>Off</strong> to play
          it yourself over the rest of the band.
        </p>
        <p>
          Drag across any waveform to loop the hard bit, or press <kbd>A</kbd> and <kbd>B</kbd> while it plays. Slow it down
          as far as half speed; the pitch stays the same.
        </p>
        <p>Your loop, speed and volumes are remembered for each song, in this browser.</p>
      </section>
      <section className="panel">
        <h2>Keys on a song page</h2>
        <dl className="keys">
          {KEYS.map(([keys, what]) => (
            <div key={what}>
              <dt>
                {keys.map((k) => (
                  <kbd key={k}>{k}</kbd>
                ))}
              </dt>
              <dd>{what}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section className="panel prose">
        <h2>Where your songs are</h2>
        <p>
          Everything stays on this computer, in the <code>data</code> folder of the app. Deleting a song removes its files.
        </p>
      </section>
    </div>
  )
}
