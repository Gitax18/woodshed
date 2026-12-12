<p align="center">
  <img src="docs/assets/banner.png" alt="Woodshed: lift the guitar out of a song. Learn it by ear, or play in its place." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-1d5c99" alt="Python 3.11 to 3.13">
  <img src="https://img.shields.io/badge/FastAPI-backend-1d5c99" alt="FastAPI">
  <img src="https://img.shields.io/badge/React_19-TypeScript-1d5c99" alt="React 19 with TypeScript">
  <img src="https://img.shields.io/badge/PyTorch-Mel--Band_RoFormer-c6372f" alt="PyTorch, Mel-Band RoFormer">
  <img src="https://img.shields.io/badge/Apple_Silicon-GPU-222222" alt="Runs on the Apple GPU">
  <img src="https://img.shields.io/badge/Docker-ready-2670a8" alt="Docker">
  <img src="https://img.shields.io/badge/runs-100%25_on_your_computer-9ed3b6" alt="Runs on your computer">
</p>

<p align="center">
  <a href="#about">About</a> ·
  <a href="#features">Features</a> ·
  <a href="#play-along">Play along</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#system-requirements">Requirements</a> ·
  <a href="#expected-load">Expected load</a>
</p>

## About

*Woodshedding* is musicians' slang for practising a part alone until you have it.

Woodshed takes a song and splits it into two tracks: **the guitar** and **everything else**. Then it gives you a player
built for practice. Listen to the guitar on its own to work out what is being played, or mute it and play the part
yourself with the rest of the band. **See the chords as they go by**, slow the hard bit down, loop it, and go again.

It is a local web app. Your songs are processed on your own machine and are never uploaded anywhere.

![The song library: each song painted in its own guitar finish](docs/assets/library.png)

## Features

**Separation**
- Guitar and backing track from any MP3, WAV, FLAC or M4A, using becruily's Mel-Band RoFormer guitar model
- The two tracks add back up to the original mix exactly
- A queue that survives restarts, with live progress, cancel and retry

**Practice player**
- One guitar switch: **On**, **Off** (play along) or **Only** (learn by ear)
- Slow down to 50% without changing the pitch
- Loop any section by dragging across a waveform, or with `A` and `B` while it plays
- Keyboard control for everything, so your hands stay near the guitar
- Loop, speed and volumes remembered for each song

**Library**
- Every song gets its own vintage guitar colour
- Search, drag and drop to add, and songs kept until you delete them
- Download each track as WAV or MP3, or everything as a zip
- Light and dark mode, and layouts for phone-width screens

![The practice player with chords and a loop set](docs/assets/song-light.png)

<details>
<summary>Dark mode</summary>

![The practice player in dark mode](docs/assets/song-dark.png)

</details>

<sub>Screenshots use generated sample audio and made-up song names.</sub>

## Play along

Turn the guitar **Off** and you have a backing track with the chords on screen: the band keeps playing, you take the
guitar's place.

![The chord panel: the chord playing now, the next one, and a lane of chords over the song](docs/assets/chords.png)

Click **Find chords** on a song. Woodshed listens to the separated guitar, not the whole mix, and shows:

- **Now and next**, in type large enough to read from a music stand
- **A chord lane** that scrolls with the song. Click a chord to jump to it, or step with **Previous** and **Next chord**
- **How sure it is** about every chord:

| On screen | Meaning |
|---|---|
| Solid box, full name (`Am7`) | **Sure** |
| Dotted box, simple name (`Am`) | **Fairly sure**: it is some kind of A minor |
| Dashed box with `?` (`Am?`) | **Just a guess**: check it by ear |
| Empty grey block | No guitar playing there |

Finding chords takes a few seconds on the CPU and the result is saved with the song. These are a model's guesses and
their accuracy on separated guitar has not been measured: use them as a starting point and trust your ears.

### A practice session

1. **Listen:** set the guitar to **Only** and follow the chords to hear how the part is played.
2. **Break it down:** drag across the hard bar to loop it, and slow it to 70%. The pitch stays the same.
3. **Play it:** set the guitar to **Off** and play along with the band.
4. **Speed up:** step back to 85%, then 100%.

## Usage

1. Open the app and click **Add a song**, or drop a file onto the library.
2. Wait while it separates. On a recent MacBook this takes about as long as the song.
3. Open the song and practise.
4. Click **Find chords** to see them over time. Click a chord to jump to it.

| Key | Action | Key | Action |
|---|---|---|---|
| `Space` | Play or pause | `A` / `B` | Set loop start / end |
| `←` / `→` | Back / forward 5 s | `L` | Loop on or off |
| `-` / `+` | Slower / faster | `R` | Back to the loop start |
| `G` | Guitar: on, off, only | `Esc` / `U` | Clear loop / bring it back |

## Setup

| Platform | How | Status |
|---|---|---|
| macOS, Apple Silicon | [Native](#macos-apple-silicon) (uses the GPU) | **Tested with the real model** |
| Linux | [Native](#linux-ubuntu--debian) or [Docker](#docker) | App and tests run; real model not tried |
| Windows | [WSL2](#windows) or [Docker](#docker) | Not tested |

First get the code:

```bash
git clone https://github.com/Gitax18/woodshed.git
cd woodshed
```

### macOS (Apple Silicon)

```bash
brew install ffmpeg node uv
make setup frontend-setup    # Python and web dependencies
make fetch-models            # the guitar model, about 45 MB
make dev                     # open http://127.0.0.1:5173
```

### Linux (Ubuntu / Debian)

```bash
sudo apt update && sudo apt install -y ffmpeg make curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
# Node 22 or newer is needed; Ubuntu's own package is often older. Install it with nvm: https://github.com/nvm-sh/nvm
make setup frontend-setup
make fetch-models
make dev                     # open http://127.0.0.1:5173
```

On x86-64 Linux the standard PyTorch download includes NVIDIA libraries and is several GB. If you have no NVIDIA GPU,
the Docker route downloads the smaller CPU build.

### Windows

Native Windows is not supported (the scripts expect a Unix shell). Use either:

- **WSL2:** run `wsl --install` in PowerShell, open Ubuntu, then follow the Linux steps above.
- **Docker Desktop:** follow the Docker steps below in PowerShell.

### Docker

Works where Docker runs Linux containers. The containers use the **CPU**, which is much slower than a GPU.

```bash
make docker-up               # build, fetch the model once, start: http://127.0.0.1:8000
make docker-down             # stop; your songs stay in Docker volumes
```

Without `make` (for example in PowerShell):

```bash
docker compose run --rm --build fetch-models
docker compose up -d --build --wait
docker compose down
```

Settings: `GI_PORT` (default `8000`) and `GI_WORKER_MEMORY` (default `7g`). For an NVIDIA GPU (**not tested**):
`docker compose -f compose.yaml -f compose.gpu.yaml up --build -d`.

On a Mac, install natively instead: containers cannot use the Apple GPU.

### Try it without the model

`make dev-fake` runs the whole app with simple filters in place of the model. No download or GPU needed. With Docker:
`GI_FAKE=1 docker compose up -d --build`.

## System requirements

| | Tested | Notes |
|---|---|---|
| Computer | MacBook Air M5, 16 GB, macOS 26.6 | An 8 GB Mac has not been tried |
| Memory | Separation peaked at about 3.3 GB, chords at 1.7 GB (3.7 GB for a 10-minute song) | GPU use is capped at 7 GB (`mps_limit_gb` in `config.toml`) |
| Disk, install | about 1.1 GB | Python packages 950 MB, web packages 140 MB, model 45 MB |
| Disk, Docker | image of about 2.4 GB | measured on the Arm build |
| Software | Python 3.11–3.13, Node 22+, ffmpeg, [uv](https://docs.astral.sh/uv/) | uv installs Python if you lack it |
| Browser | Chromium-based | Firefox and Safari have not been tried |

## Expected load

Measured on the MacBook Air above, on its GPU:

| | |
|---|---|
| Separating a 3 min 5 s song | 3 min 8 s |
| Separating a 30 s clip | 45 s (model loading is a larger share) |
| Disk per 3-minute song | about 115 MB, plus about 100 MB once you download the WAV zip |
| Chords of a 3 min 5 s song | about 5 s, on the CPU |
| Songs at once | one; others wait in the queue |
| Limits per file | 100 MB and 10 minutes |

Separation on a CPU or an NVIDIA GPU has not been measured. While separating, expect the machine to be busy and warm;
playing and practising afterwards is light.

## How it works

```
browser ──upload──▶ FastAPI ──queue (SQLite)──▶ worker ──▶ Mel-Band RoFormer ──▶ guitar + rest
   ▲                   │
   └── progress (SSE), stems, waveform peaks ◀─┘
```

The web server never loads the model; one worker process does, so the app stays responsive. More in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [docs/DECISIONS.md](docs/DECISIONS.md), [MODELS.md](MODELS.md) and
[DESIGN.md](DESIGN.md).

## Limitations

- Separation is not perfect: other instruments can bleed into the guitar, and quiet parts can be lost.
- Chords are a model's guesses. Their accuracy on separated guitar has not been measured here. Chord changes are
  not snapped to beats.
- Chords are optional: to leave them out, install with `uv sync --extra models`.
- The app has no accounts and listens only on your own machine.
- Only separate music you have the right to use.

## Licence

The code in this repository is under the [MIT licence](LICENSE). That does not cover the models: the licences of the
guitar model's and the chord model's weights are not confirmed (see [MODELS.md](MODELS.md)), so check them before you
distribute or sell anything that uses them. The Geist font keeps [its own licence](docs/assets/geist-LICENSE.txt).

## Credits

[becruily's Mel-Band RoFormer guitar model](https://huggingface.co/becruily/mel-band-roformer-guitar) ·
[Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) ·
[Large-vocabulary chord recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) via
[lv-chordia](https://github.com/openmirlab/lv-chordia) ·
[wavesurfer.js](https://wavesurfer.xyz) · [Geist](https://vercel.com/font)
