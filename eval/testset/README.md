# Your own test set (for M3 evaluation)

MoisesDB has no usable ukulele track: its ukulele is filed together with banjo, mandolin and harp. Songs you
record yourself are the only way to measure the ukulele results and to test songs that sound like what you
practise. A few short songs are enough: 3–6 songs of 30–90 seconds each.

## Layout

One folder per song, with one audio file per part. Use the exact file names below; any format works
(WAV, FLAC, AIFF, MP3, M4A):

```
eval/testset/
  campfire-strum/
    acoustic_guitar.wav
    ukulele.wav
    backing.wav
  rock-riff/
    electric_guitar.wav
    acoustic_guitar.wav
    backing.wav
    levels.toml          # optional
  uke-only/
    ukulele.wav
    backing.wav
```

| File | What goes in it |
|---|---|
| `electric_guitar` / `acoustic_guitar` | Each guitar type on its own. Give both when the song has both: that scores the acoustic/electric split. |
| `guitar` | All guitars in one file, if you can't separate them. (Then the split is not scored for that song.) Don't combine it with the two files above. |
| `ukulele` | Every ukulele part. Leave the file out if the song has none: the ukulele result is then scored as leakage (how much the app wrongly calls ukulele). |
| `backing` | **Everything else**: vocals, drums, bass, keys. A ukulele or guitar hidden in here would count against the app. |

At least one of guitar / electric_guitar / acoustic_guitar / ukulele is required. Anything else in the
folder is ignored, except for an audio file with another name, which is reported as an error.

## How to record or export them

- Export every part from the **same session, starting at the same moment** (bar 1), so they line up to
  the sample. Parts of different lengths are padded with silence at the end.
- Export each part dry of anything that sits on the master bus (bus compression, limiting, mastering).
  Effects on the instrument itself are fine: they are part of how it sounds. The mix the app sees is
  simply the sum of your files.
- 44.1 or 48 kHz, 16 or 24-bit. Mono files are fine.
- Real playing works better than MIDI instruments: the models were trained on real recordings.
- Good songs to test with:
  - ukulele and acoustic guitar playing together (the hardest case)
  - ukulele alone over a backing track
  - a band mix with electric and acoustic guitar
  - one guitar-free song with ukulele (does the guitar model take the ukulele?)

## Levels

The prepared mix is set to about −20 dBFS RMS with peaks no higher than −1 dBFS. The same gain goes on
every part, so the parts still add up to the mix. To change the balance between the parts, add a
`levels.toml` with a gain in dB for each file:

```toml
ukulele = -3.0
backing = 2.0
```

## Then

```bash
make eval-prepare SOURCE=mine SRC=eval/testset SET=eval/sets/mine            # add ARGS="--excerpt 60" to shorten
make eval SET=eval/sets/mine SYSTEMS=local                                    # on the Mac: RoFormer, Demucs, HQ
```

For the SAM systems (split and ukulele), upload `eval/sets/mine` to your Drive folder and run step 12 of
`notebooks/colab.ipynb`. Then combine the two:
`make eval-report OUT="eval/out/mine path/to/colab/eval-out/mine" ARGS="--dest eval/out/mine-all"`.

These folders (`eval/testset/*/`, `eval/sets/`, `eval/out/`) are git-ignored: your recordings never get committed.
