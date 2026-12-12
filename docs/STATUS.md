# Project status

Last updated: 2026-12-12. Update this file whenever a task is finished or a new one is found.

**Woodshed is a working local web app:** upload a song, get two stems (the guitar and the rest of the mix), and
practise with them. becruily's guitar RoFormer on the Mac's GPU; optional chords of the guitar stem on the CPU (D49). History of earlier work and the
removed experiments: git log, and [DECISIONS.md](DECISIONS.md) D48.

## Verification state

| Check | State |
|---|---|
| `make check` (ruff, 54 pytest, tsc, 41 Vitest) and `make e2e` on the Mac | ✅ 2026-12-12, after D48 |
| Real model on 30 s of a real song after D48 | ✅ 44.6 s; stem within 35 dB of the earlier one |
| Existing library under the new code (list, stem, song page) | ✅ 2026-12-12 |
| Docker image (arm64) rebuilt after D48, stand-in model: upload → done → zip; torch + msst import | ✅ 2026-12-12 |
| Real model, full 185 s song through the web app | ✅ 188.6 s (2026-12-12) |
| Chords (D49): `make check` (ruff, 65 pytest incl. the real chord model, tsc, 45 Vitest) and `make e2e` | ✅ 2026-12-12 |
| Chord model on the real 185 s guitar stem; song page with its chords (copy of the library) | ✅ 2026-12-12 |
| Docker image (arm64) with the `chords` extra: built; real chord model ran offline in the container on a test tone | ✅ 2026-12-12 |
| Chords: accuracy, by ear; the chord button through the Docker web app; Python 3.13 | ❌ not checked |
| By ear (3 min at 70 %, loop wrap clicks, pitch at 50 %), Safari, Firefox, screen reader | ❌ not checked |
| Real model in Docker (CPU); `compose.gpu.yaml` on an NVIDIA box | ❌ not run |

## Left to do

- [x] Chords of the guitar stem, with a confidence per chord (D49).
- [ ] Judge the chords by ear; then adjust the confidence thresholds (`app/chords/segments.py`).
- [ ] Better guitar quality: a better source file, then newer guitar models. Judge by ear.
- [x] MIT LICENSE for the code.
- [ ] Read the becruily model card licence (and the chord weights question, MODELS.md).
- [ ] Listen for drift and clicks in the player; try Safari.

## Known gaps

- No accounts; the API binds to 127.0.0.1. Don't expose it on a network as is.
- The upload size cap is enforced by Content-Length and while copying, but Starlette has already spooled the body (D25).
- msst reports progress only at the start and end of a song, so the progress bar jumps.
- SSE polls SQLite every 0.5 s per open stream; fine for one user.
- `window.__giEngine` is exposed in every build (tests use it).
- Waveforms are not zoomable.
