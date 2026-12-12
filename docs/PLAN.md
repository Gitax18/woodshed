# Plan: Guitar & Ukulele Stem Isolation Web App (v1)

> **Approved plan (2026-12-08), kept as written.** Progress against it is in [STATUS.md](STATUS.md).
> Places where the code deliberately differs from this plan, and why, are in [DECISIONS.md](DECISIONS.md).
> If the two disagree, DECISIONS.md wins.
>
> **Where the project is now (D42, D43, 2026-12-11): guitar only, on the Mac.** One model, two stems (guitar, rest). Ukulele,
> the split, HQ, SAM, Colab and the GPU service below are parked.
>
> **Earlier change (D15–D19):** the models run on **Google Colab's free tier** (a T4) in a
> notebook (`notebooks/colab.ipynb`), as batch jobs whose results the web app imports. Colab's free tier
> doesn't allow serving the plan's SAM HTTP endpoint, so the Modal/remote GPU service below is now the
> optional paid path. M0's SAM measurements are taken on the T4 instead of an L4.

## Context
You want clean guitar and ukulele stems, plus a "rest of the mix" backing track, to practise with. You upload a song, pick targets and wait for a background job. Then you play the stems with solo/mute, an A–B loop and slow-down, and download them. The project is new: there is no existing code to reuse. It is built on open models (Mel-Band RoFormer, Demucs htdemucs_6s, Meta SAM Audio) behind one swappable interface. The dev machine is an M5 MacBook Air with 16 GB and no CUDA. A GPU is rented only when SAM Audio needs it.

---

## 1. Architecture

### Changes to your suggested architecture
1. **Drop Redis + RQ. Use a job table in SQLite with one worker process.** RQ's main benefit is sending work to remote machines, and that isn't needed (see point 2). A `jobs` table in SQLite (WAL mode), plus a worker that claims jobs with an atomic `UPDATE … WHERE status='queued' … RETURNING`, gives the same queue semantics. Progress is written to the same row, and the SSE endpoint polls that row. This removes Redis and pub/sub, and you keep a single source of truth. Concurrency is 1 on a 16 GB machine anyway.
2. **Run SAM Audio as a stateless HTTP GPU endpoint, not as a remote queue worker.** The local worker sends a chunk of audio (FLAC bytes) plus a prompt and gets the target and residual back. With this setup:
   - S3 isn't needed in v1. All files stay on local disk.
   - Redis isn't exposed to the internet.
   - SAM's heavy dependency stack (CUDA, xformers, a different torch pin) lives in its own image and doesn't clash with MSST's torch pin.
   - In code it's just another `Separator` (`RemoteSeparator`). The registry doesn't care where a model runs.
   - Recommended host: **Modal** (Python-defined, scales to zero, billed per second). A RunPod pod running the same small FastAPI app also works.
3. **Don't use Docker Compose in dev.** Docker on macOS runs a Linux VM that has no Metal/MPS access, so a containerised worker would run RoFormer/Demucs on CPU. Dev runs natively with `make dev`, which starts the API, the worker and the Vite dev server. Docker is used only for the M4 deployment image: one image, two commands (`api`, `worker`).
4. **Don't add a second chunking layer for RoFormer/Demucs.** MSST and Demucs already do overlap-add internally (`chunk_size`/`num_overlap`, `split/overlap`). Our own overlap-add utility is used only for SAM Audio, whose input length must be bounded. A 10-min stereo float32 track is about 212 MB in RAM, so whole-track arrays are fine.

### Diagram
```
 Browser (React + Vite, wavesurfer.js waveforms, Web Audio playback engine)
    │  REST: upload, job, stems, zip         ▲ SSE: progress events
    ▼                                        │
 FastAPI (uvicorn)  ── serves built frontend in prod
    │  insert job / read job                 │ poll job row every 0.5 s
    ▼                                        │
 SQLite (WAL) ── jobs table (status, stage, progress, error, options, timestamps)
    ▲  claim job / write progress
    │
 Worker process (native on Mac: MPS → CPU fallback)
    │  ffprobe validate → ffmpeg decode 44.1k stereo f32
    │  Pipeline → Separator registry
    │     ├─ RoformerSeparator (MSST code, local)       guitar/other, vocals/other
    │     ├─ Demucs6sSeparator (local)                   guitar (+ others)
    │     ├─ EnsembleSeparator (HQ: weighted avg)
    │     └─ SamAudioSeparator  ── local (CUDA box or MLX port) or
    │        RemoteSeparator ──HTTPS──► GPU endpoint (Modal): SAM Audio base, chunked
    │  encode WAV(24-bit) + MP3 preview + peaks.json → data/jobs/<id>/
    └─ sweeper: delete jobs older than TTL (default 24 h)
```

### Separation pipeline (a tree, so the stems always add up to the mix)
```
mix ─[optional vocal pre-clean: RoFormer vocals]→ (vocals | instrumental)
instrumental ─[guitar model: RoFormer / Demucs / HQ ensemble]→ guitar_family | other
guitar_family ─[SAM "ukulele"]→ ukulele | guitar          (only if Ukulele selected)
guitar ─[SAM "electric guitar"]→ electric | acoustic        (only if split selected)
rest_of_mix = mix − (sum of final selected stems)   (= vocals + other + any unselected guitar_family part)
```
- Each SAM call returns target and residual, so the split is a clean partition with no double subtraction.
- **Assumption to check in M0:** the guitar model puts ukulele into its guitar stem. If it doesn't, the ukulele is taken from `instrumental` instead, and `guitar` = guitar_family − ukulele.
- The SAM sample rate is not documented. Audio is resampled at the separator boundary, and the pipeline always works at 44.1 kHz.
- SAM chunking: windows of about 20–30 s (tuned in M0) with about 2 s of overlap and an equal-power crossfade. SAM is generative, so the seams need listening checks.

### Separator interface (`backend/app/separators/base.py`)
```python
class Separator(Protocol):
    name: str                       # registry key, e.g. "roformer_guitar_becruily"
    targets: frozenset[str]         # e.g. {"guitar", "other"} or prompt-based {"ukulele", ...}
    sample_rate: int
    def load(self, device: str) -> None: ...
    def unload(self) -> None: ...   # free memory between stages (16 GB machine)
    def separate(self, audio: np.ndarray,  # (2, N) float32 at self.sample_rate
                 targets: set[str],
                 progress: Callable[[float], None] = noop) -> dict[str, np.ndarray]: ...
```
- `registry.py` builds separators from `config.toml`: name → implementation class, checkpoint URL/path, config path, device, params, and SAM text prompts.
- `EnsembleSeparator(members, weights)` provides HQ mode: a sample-aligned weighted average of the RoFormer and Demucs guitar stems. Default weights come from M3.
- Pipeline defaults (also in `config.toml`): separator per target, `hq_weights`, pre-clean on/off, job TTL, upload limits, SAM chunk length and overlap.

### Repo layout
```
guitar-isolator/
├─ pyproject.toml / uv.lock      # Python 3.12 (SAM needs ≥3.11, MSST supports 3.10–3.13); extras: [sam], [mlx], [eval]
├─ Makefile                      # setup, dev, worker, test, lint, spike, eval, fetch-models, build, docker
├─ config.toml                   # registry + pipeline defaults
├─ MODELS.md                     # every checkpoint: source URL, files, hash, license, load code, verified date
├─ backend/
│  ├─ app/
│  │  ├─ main.py  settings.py  db.py  models.py        # FastAPI app, pydantic-settings, SQLModel Job (as built: D22)
│  │  ├─ api/ jobs.py  stems.py  events.py              # REST + SSE
│  │  ├─ worker.py                                      # claim loop, progress writer, sweeper
│  │  ├─ audio/ probe.py  decode.py  encode.py  peaks.py  chunking.py
│  │  ├─ pipeline/ plan.py  run.py                      # targets → step tree; execution, residual
│  │  └─ separators/ base.py registry.py roformer.py demucs6s.py sam_audio.py remote.py ensemble.py fake.py
│  ├─ gpu_service/ modal_app.py  server.py              # SAM Audio HTTP endpoint (own image, own deps)
│  └─ tests/                                            # pytest; FakeSeparator so CI needs no weights
├─ frontend/  (Vite + React + TS)
│  └─ src/ api.ts  pages/UploadPage.tsx  pages/JobPage.tsx
│          components/StemTrack.tsx Transport.tsx  audio/engine.ts   (as built: + Player, Waveform, hooks/useJob; D28)
├─ spike/run_models.py           # M0
├─ eval/ run_eval.py metrics.py datasets.py report.py  testset/README.md (how to record your set)
│        (as built: code in backend/app/evaluation, `python -m app.evaluation`; eval/ holds data only: D34)
├─ models/  data/                # gitignored: weights cache, job files
└─ Dockerfile                    # M4
```

### API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/jobs` | multipart file + `targets[]` + `hq` + `preclean` → `{id}`. Upload size enforced while streaming (413); ffprobe checks container, codec and duration ≤ 600 s (415/422) |
| GET | `/api/jobs/{id}` | status, stage, progress, error, stems[] |
| GET | `/api/jobs/{id}/events` | SSE `progress` / `done` / `error` events |
| GET | `/api/jobs/{id}/stems/{stem}.{wav\|mp3}` | file download (Range supported, for the player) |
| GET | `/api/jobs/{id}/stems/{stem}/peaks.json` | precomputed waveform peaks for wavesurfer (as built: `…/stems/{stem}.peaks.json`) |
| GET | `/api/jobs/{id}/download.zip?format=wav\|mp3` | zip (as built: cached, D24) |
| DELETE | `/api/jobs/{id}` | delete the job now |
| GET | `/api/models` | registry info, plus which targets are available (e.g. ukulele is hidden if no SAM backend is configured) |

Stored per stem: WAV PCM-24 (the master) + MP3 at 192 kbps (browser playback and MP3 download) + peaks. Worst case is about 1 GB per 10-min job. TTL cleanup handles it.

### Frontend
- **Upload page:** file picker/drop zone, target checkboxes (Guitar, Ukulele, Split acoustic/electric), HQ toggle, Vocal pre-clean toggle. Navigates to `/jobs/:id`.
- **Job page:** progress bar from SSE (stage name + %). When the job is done: one row per stem (wavesurfer waveform from `peaks.json`, solo/mute, volume, download), a shared transport (play/pause, A–B loop by dragging a region, speed 50–100 %), and Download all (WAV/MP3).
- **Playback engine (`audio/engine.ts`):** wavesurfer only *renders* the waveforms and cursor. Playback uses one HTMLAudioElement per stem with `preservesPitch = true`, routed through `MediaElementAudioSourceNode → GainNode`. A master clock corrects drift (seek a stem if it drifts more than about 30 ms; as built: rate nudge for 15–60 ms, seek above, D29). This gives slow-down without pitch change and with no extra library. If the drift turns out audible, fall back to decoding into AudioBuffers and using a SoundTouch AudioWorklet.

---

## 2. Models

Legend: **V** = verified this session from a primary page (GitHub README/docs). **V\*** = seen only through search results or mirror repos (huggingface.co could not be reached from this container). **A** = assumed, to be confirmed in M0 and written to MODELS.md.

| Role | Model | Load via | Hardware | Status |
|---|---|---|---|---|
| Guitar primary | `becruily/mel-band-roformer-guitar` (files `becruily_guitar.ckpt` ~45 MB, `config_guitar_becruily.yaml`, 44.1 kHz stereo) | MSST `MelBandRoformer` class + config, our own device selection; fallback runner python-audio-separator | MPS (A); CPU works, slower | repo exists, last updated May 2025: **V\***. Output stem names (guitar/other), license, SDR: **A**, no published SDR found |
| Guitar baseline | Demucs `htdemucs_6s` (guitar stem) | MSST `config_htdemucs_6stems.yaml` (keeps one framework) or `demucs` pip | MPS/CPU | Demucs repo **archived Jan 2025**, MIT, README says "okay quality for guitar": **V**. MSST lists htdemucs 6-stem: **V** |
| Ukulele + acoustic/electric | `facebook/sam-audio-base` (also small/large, plus `-tv` variants) | `SAMAudio.from_pretrained`, `SAMAudioProcessor(audios=, descriptions=["ukulele"])`, `model.separate(batch, predict_spans=…, reranking_candidates=…)` → `.target`, `.residual` | CUDA. Third-party GGUF measurement: about 8.6 GB VRAM in BF16 for a 15 s clip. Rent ≥16 GB (L4/A10G) | API, gating, Python ≥3.11, `.cuda()` in examples, SAM License: **V**. Sample rate, max length, runtime: **A** |
| SAM on Mac (experiment) | `mlx-community/sam-audio-base` (MLX port with `separate_long()`) | `mlx` | M5 unified memory | port exists: **V\***. Parity with the PyTorch model and memory use on 16 GB: **A** |
| Vocal pre-clean | A Mel-Band RoFormer vocal model (e.g. Kim's vocal model, or becruily's vocal model) | MSST | MPS/CPU | specific checkpoint: **A**, picked in M0 |

Other verified facts:
- MSST is MIT. It ships an `msst` package with `Separator.separate(array) → dict[str, ndarray]`. It supports Python 3.10–3.13 and pins `torch>=2.0.1,<2.12`. Its docs mention only CUDA/CPU, so **MPS isn't documented** (A, check in M0).
- python-audio-separator is MIT and documents MPS for RoFormer and Demucs. It is reported to need a newer torch on Apple, which **may conflict with MSST's torch cap**. Pin versions in M0.
- SAM Audio's official install is reported to fail on macOS because of xformers. That's another reason it runs on the GPU endpoint.

Reasons for these choices: a dedicated guitar RoFormer should beat Demucs's guitar head (to be measured in M3). Demucs is a cheap and dependable fallback. SAM Audio is the only open option for ukulele and for the acoustic/electric split, but it is general-purpose, so quality is the biggest unknown.

---

## 3. Milestones

**M0 — CLI spike** (`spike/run_models.py`, about 2–3 days)
- `uv` project, `make fetch-models` (downloads and checks hashes), with `HF_TOKEN` for the gated SAM model.
- Runs on 3 test songs: (1) a band mix with electric and acoustic guitar, (2) acoustic singer-songwriter, (3) a ukulele-led song. Runs: RoFormer guitar, htdemucs_6s, vocal pre-clean + RoFormer, and SAM ("ukulele", "electric guitar", "acoustic guitar") on (a) a rented GPU and (b) the MLX port on the Mac.
- Output: `spike/out/<song>/<model>/<stem>.wav` + `timings.json` (wall time, real-time factor, peak memory, device).
- Questions M0 must answer, with results written to MODELS.md:
  - Does MSST RoFormer run correctly on MPS, and how fast?
  - Does the guitar model take in ukulele?
  - Best SAM window length, and are the chunk seams audible?
  - SAM runtime and VRAM on L4.
  - Is MLX SAM usable on 16 GB?
  - Does reranking (`reranking_candidates>1`) or span prediction help ukulele?
- Also writes the first MODELS.md: URL, files, SHA-256, license, load snippet, date checked.

**M1 — Backend + worker** (about 3–4 days)
- SQLModel `Job`, settings, upload validation (streamed size cap, ffprobe allowlist mp3/wav/flac/m4a(aac/alac), duration), ffmpeg decode/encode, peaks.
- Separator classes behind the registry and `config.toml`. Pipeline tree and residual. SAM chunking utility.
- Worker claim loop with weighted per-stage progress, error capture, `unload()` between stages, and a TTL sweeper.
- REST + SSE, zip streaming.
- pytest:
  - `FakeSeparator` (gain-based fake stems) for the pipeline, residual sum identity and API tests
  - an overlap-add identity test (chunk → identity separator → reassemble ≈ input)
  - validation rejects (too long, wrong type, too big)
  - a sweeper test
  - an end-to-end test of upload → job → stems with the fake separator.

**M2 — React frontend** (about 3–4 days)
- Upload page, job page, SSE progress, stem rows, solo/mute, A–B loop (wavesurfer Regions plugin), speed control with pitch preserved, downloads.
- Production build served by FastAPI.

**M3 — Eval + HQ mode** (about 3 days)
- `eval/run_eval.py --models … --dataset moisesdb|mine`. Reports, per model and per target:
  - SDR (MDX-style, whole track)
  - SI-SDR (numpy, no heavy dependencies)
  - median per-segment SDR
  - runtime and RTF
  - peak memory (`torch.mps.driver_allocated_memory` / `torch.cuda.max_memory_allocated` + process RSS)
- Output: CSV + markdown table.
- Datasets:
  - (a) MoisesDB subset, about 10 songs with guitar. Its raw tracks label acoustic vs electric guitar, which lets us score the split. It is unlikely to contain ukulele (A).
  - (b) Your set: `testset/<song>/{guitar|ukulele}.wav + backing.wav`. The script makes the mixes at a fixed level and also scores the backing as the "rest" target.
- HQ mode: grid-search the RoFormer/Demucs weights on (a). Set per-target defaults in `config.toml` from the results.
- *As built (D34–D39):* `python -m app.evaluation prepare|run|report`. The datasets are first prepared into
  small canonical eval sets (excerpts optional), so they can be uploaded to Colab. The systems are the
  real pipeline with presets, plus a `mix` baseline and a `split_oracle` diagnostic. Songs without a
  target get a leakage score. HQ weights come from a grid built from one run of each model, with a
  leave-one-song-out verdict (keep HQ only if it gains ≥ 0.2 dB; dropping it means `hq_model = ""`).
  Output is resumable JSONL, merged across machines into `report.md` + `results.csv`.

**M4 — Deployment with a GPU worker** (about 2–3 days)
- `gpu_service/modal_app.py`: SAM Audio base, HF token kept as a Modal secret, `POST /separate` (FLAC chunk + prompt → target/residual FLAC), shared-secret auth header, scales to zero.
- `RemoteSeparator` with retries and timeouts.
- Dockerfile for the app (CPU image, for running it off the Mac).
- Cost/latency report from real jobs.
- Variant if you later host the whole app on a GPU box: the same image with a CUDA base, SAM run locally. S3 is added only if the API and worker ever run on different machines.

---

## 4. Risks & open questions

| Risk | Likelihood / impact | Mitigation |
|---|---|---|
| **Ukulele quality.** No dedicated ukulele model. SAM is general-purpose, ukulele and acoustic guitar sound alike, and the guitar model may absorb ukulele | High / high | Tree pipeline (ukulele separated *within* the guitar family), reranking candidates, comparison on your own recordings in M3. Label ukulele "experimental" in the UI until results are good |
| **SAM Audio on the Mac.** Official code is CUDA-only, xformers won't build on macOS | Certain for official code | Remote GPU endpoint is the default. MLX port tested in M0 as an optional local backend |
| **SAM chunk seams / generative artifacts** | Medium / medium | Longer windows, crossfades, listening checks in M0 |
| **MSST on MPS** not documented. Some STFT/complex ops may fall back. A macOS 26.4 MPS memory regression has been reported | Medium / medium | `PYTORCH_ENABLE_MPS_FALLBACK=1`, CPU fallback, python-audio-separator as a second runner. Check macOS version |
| **torch version conflicts** (MSST `<2.12` vs other runners) | Medium / low | SAM in a separate image. Pin one local torch in M0 |
| **Synced multi-stem playback with slow-down** | Medium / medium | Drift-corrected media elements. SoundTouch worklet as fallback |
| **Licenses.** SAM License, MoisesDB non-commercial (CC BY-NC-SA 4.0 / NC-RCL), becruily license unknown | Fine for personal use | Recorded in MODELS.md. Review before any public or commercial use |
| **Memory on 16 GB** (RoFormer + Demucs + browser) | Low–medium | One job at a time, `unload()` between stages, models' native chunk sizes |

**Cost per minute of audio (estimate, assumptions marked).** Cost per minute ≈ (number of SAM passes) × (SAM real-time factor) × (GPU $ per minute) + cold start.
- **A:** RTF ≈ 0.5 on an L4-class GPU at about $0.80/h ($0.013/min).
- Ukulele + split = 2 passes, so ≈ 2 × 0.5 × $0.013 ≈ **$0.013 per audio minute**. A 4-min song costs about 5¢, plus about 1–2¢ of cold start.
- Reranking ×8 multiplies the SAM cost roughly 8×.
- RoFormer and Demucs run locally for $0.
- M0 replaces these assumptions with measured RTF.

**Open questions (none block M0–M3):**
1. Where does the app run after M4: only on your Mac, or hosted? The plan assumes your Mac plus a Modal GPU endpoint for SAM.
2. GPU provider: Modal is assumed (RunPod works with the same server code).
3. Before M0, you need to: request access to `facebook/sam-audio-base` on Hugging Face, pick the 3 test songs, and request MoisesDB at music.ai/research (before M3).

Out of scope for v1: accounts, payments, real-time separation, chords/tabs (v2 candidate: chord detection on the guitar stem).

---

## Verification
- **M0:** listen to the spike outputs. `timings.json` is filled in for every model × song. MODELS.md is complete.
- **M1:** `make test` passes (pipeline, overlap-add identity, validation, sweeper, API e2e with FakeSeparator). Manual check: `curl` upload of a real MP3 → SSE progress → stems + zip download, then the job is gone after a short TTL.
- **M2:** `make dev`, upload in the browser, watch live progress. Check solo/mute, the A–B loop and 70 % speed with no pitch change or drift over 3 minutes. Downloads open correctly. A Playwright smoke test covers upload → results page.
- **M3:** `make eval` produces the CSV and markdown tables for both datasets. The chosen defaults are written to `config.toml`, and HQ beats both single models on guitar SDR (or HQ is dropped).
- **M4:** a job with Ukulele + split runs end-to-end through the Modal endpoint. Measured cost and latency per minute are recorded in MODELS.md.

## Sources
- SAM Audio: https://github.com/facebookresearch/sam-audio · https://huggingface.co/facebook/sam-audio-base · VRAM: https://huggingface.co/audio-cpp/SAM-Audio-GGUF · macOS/xformers: https://huggingface.co/facebook/sam-audio-base/discussions/5 · MLX: https://huggingface.co/mlx-community/sam-audio-base
- becruily guitar: https://huggingface.co/becruily · mirror commit: https://huggingface.co/xavriley/source_separation_mirror/commit/c7f231793a59236f2c48eab041d3a50b030d148f · https://github.com/openmirlab/melband-roformer-infer
- MSST: https://github.com/ZFTurbo/Music-Source-Separation-Training · Demucs: https://github.com/facebookresearch/demucs · python-audio-separator: https://github.com/nomadkaraoke/python-audio-separator
- MoisesDB: https://github.com/moises-ai/moises-db · https://arxiv.org/abs/2307.15913
- MPS regression: https://developer.apple.com/forums/thread/824753 · guitar SDR context: https://mvsep.com/algorithms/17
