# Decisions and research findings

Why the code looks the way it does. Newest decisions are appended at the end. Where this file
differs from older text elsewhere, this file is current.

## Decisions

**D1. No Redis/RQ: SQLite job table + one worker process.** (Plan §1.1.) The worker claims jobs
with an atomic `UPDATE … RETURNING`. Progress lives in the job row and SSE polls it. Concurrency is
1 on a 16 GB Mac anyway.

**D2. SAM Audio runs as a stateless HTTP GPU service, not as a remote queue worker.** (Plan §1.2.) *Now the optional paid path: the default GPU is Colab, as a batch notebook (D15).*
`RemoteSamBackend` is just one more SAM backend. No S3 in v1. SAM's dependency stack stays in its
own image (Modal).

**D3. No Docker in dev.** Docker on macOS has no MPS. Run natively with uv and the Makefile.

**D4. Chunk only for SAM.** msst (RoFormer, htdemucs) already does overlap-add internally.

**D5. Use the `msst` PyPI package (0.1.0) instead of cloning ZFTurbo's repo.** It exposes
`msst.Separator` for in-memory arrays. Both guitar models (becruily RoFormer and htdemucs_6s) and the
vocal model run through it, so there is one framework and no separate `demucs` API. It pins
`torch<2.12`. Code is in `separators/msst.py`; the plan's file names `roformer.py`/`demucs6s.py`
were folded into it.

**D6. SAM output is used as a soft mask by default (`output_mode = "mask"`).** SAM Audio
downmixes to mono, works at 48 kHz and regenerates audio through a DAC-VAE codec. Raw output
therefore loses stereo, carries codec artifacts, and target + residual doesn't equal the input. We
compute `|T|² / (|T|² + |R|²)` from SAM's target and residual (resampled to 44.1 kHz) and apply it
to each channel of the stereo input. That gives an exact partition with the stereo image kept.
`output_mode = "raw"` is kept so M0 can compare them by ear.

**D7. Crossfade with sin²/cos² ramps (they sum to 1), normalised by summed weights.** The plan said
equal-power, but neighbouring windows estimate the *same* signal, so the amplitudes must sum to 1.
Equal-power is for uncorrelated signals. The last window is aligned to the end of the signal.

**D8. Every `Separator.separate` call is a two-way partition.** It returns the requested targets
plus `other = input − Σ targets`. The pipeline is a tree of such splits, so
`guitar + ukulele + rest == mix` and `electric + acoustic == guitar` hold exactly. Tests enforce this.

**D9. `ukulele_source` is configurable.** `guitar_family` (default) means SAM looks for ukulele
inside the guitar model's stem. `other` means it looks in everything the guitar model didn't take.
The spike's `ukulele_absorption` run measures which side the ukulele lands on.

**D10. Acoustic/electric split = one SAM pass.** SAM extracts `split_prompt` (default
`electric_guitar`); the remainder of the guitar stem is the other kind.

**D11. Weight-free stand-ins (`kind = "fake"`, `FakeSamBackend`).** Tests, `--fake` and the future
M1 API tests run the full plumbing without any weights or GPU.

**D12. Checkpoint integrity.** msst loads checkpoints with `torch.load(weights_only=False)`, which
is pickle. `fetch_models.py` records SHA-256 on first download (trust on first use) and fails on a
mismatch afterwards. Hashes also go in MODELS.md.

**D13. Spike stems are written as 32-bit float WAV**, so separated stems above 0 dBFS don't clip
while comparing. The app itself will store PCM-24 plus MP3.

**D14. Python 3.12 is recommended (`.python-version`); requires-python is `>=3.11,<3.14`.** SAM
needs ≥ 3.11 and msst supports up to 3.13.

**D15. Google Colab's free tier is the default GPU, used as a batch runner inside a notebook, not as
a server.** (2026-12-09, user request: run the models on Colab's free tier.) The whole pipeline runs
in `notebooks/colab.ipynb`: RoFormer/Demucs through msst on the T4, SAM Audio through the official
torch code. Songs go in by upload or a Drive folder, stems come out as zips and on Drive.
- *Why not keep the plan's remote GPU service and point it at Colab?* Colab's FAQ lists, for free-tier
  users, connecting to remote proxies and bypassing the notebook to work through another web UI as
  restricted, and such runtimes can be terminated without warning. A tunnelled HTTP endpoint that the
  Mac's worker calls is exactly that. The notebook therefore starts no server, tunnel or web UI, and a
  test fails if the notebook source mentions ngrok, cloudflared, localtunnel or gradio.
- *Consequence:* on the free tier, the web app can't call SAM live. Stems separated on Colab reach the
  Mac app through an import of the result folder (`job.json`, D18; `POST /api/jobs/import` since M1). The remote GPU
  service (D2, `backend/gpu_service`, Modal) stays in the code as the optional paid path.
- *Cost:* $0. *Price:* no guaranteed GPU, sessions that end, a manual round trip, and a 15 GB T4 (D17).

**D16. Config profiles.** `config.<name>.toml` is deep-merged over `config.toml` (tables merge,
other values replace) before `${VAR}` expansion; chosen by `--profile`, `$GI_PROFILE`, or
`load_config(profile=)`. `config.colab.toml` holds only what differs on Colab. Env vars
(`SAM_MODEL_ID`, `SAM_DTYPE`, `SAM_CHUNK_S`, `SAM_BACKEND`) tweak a profile without editing files.

**D17. SAM Audio memory controls for a 15 GB T4.** Community reports (sam-audio issue #24) put base
at about 14 GB in bf16 with its span predictor loaded, about 24 GB in fp32, and far less with the
span predictor and rankers removed. fp16 is reported to break separation. So:
`dtype` (default float32 as in the official examples; Colab profile bfloat16, emulated on the T4,
which has no native bf16; `auto` = bf16 only on compute capability ≥ 8.0), `drop_modules` (set
named submodules to None after loading; `gi doctor --sam` prints their sizes), `load_kwargs`
(passed to `from_pretrained`; the string "none" means None), `sam-audio-small` via `SAM_MODEL_ID`,
and an out-of-memory fallback in `SamAudioSeparator` that halves the window and retries down to
`min_chunk_s` (5 s). Colab windows are 10 s with 1.5 s overlap. All of this is unverified on a T4
until M0 runs.

**D18. `app.cli` and the result format.** `python -m app.cli separate` (also `gi separate`) runs the
same pipeline as the future worker and writes `<out>/<song>/{stem}.wav` (PCM-24), optional MP3s,
and `job.json` (`format: guitar-isolator-result`, `version: 1`: source info, options, stems with
peak/clipping, stage timings, RTF, memory, partition error, environment). That folder (or its zip)
is the import format for the web app. `gi doctor` reports what the machine can run.

**D19. The notebook is generated, and runs project code only in subprocesses.**
`scripts/make_colab_notebook.py` holds the cells as plain strings; `make colab-notebook` writes
`notebooks/colab.ipynb` and a test checks they match, so diffs stay readable. Every heavy step is a
`!python ...` subprocess: a crash or OOM can't kill the kernel, GPU memory is freed between commands,
and installs never need a kernel restart. Weights (`models/` symlinked to Drive) and results persist
on Drive across sessions; the multi-GB SAM checkpoint is cached on Drive only if you ask.

**D20. torchaudio is capped `<2.11.1`.** torchaudio 2.11.1 (Oct 2026) doesn't load with torch 2.11.0
(undefined symbol in libtorchaudio.so), there is no torch 2.11.1, and msst caps torch `<2.12`.
Found by the slow htdemucs test.

**D21. The ruff rule set is pinned** (`E4, E7, E9, F, I, UP, B`): ruff 0.17 widened its defaults.

**D22. M1 storage: stdlib `sqlite3` and a `Settings` dataclass, not SQLModel or pydantic-settings**
(PLAN.md named both). There is one table, and the queue needs raw SQL anyway (atomic
`UPDATE … WHERE id = (SELECT …) AND status = 'queued' RETURNING *`). The schema is versioned with
`PRAGMA user_version` (app/db.py). WAL mode and `busy_timeout = 5000` let the API and the worker
process share the file. Each request opens its own connection. FastAPI's pydantic is still there
for request parsing. Net result: two fewer dependencies.

**D23. One job runner for the CLI, the worker and Colab.** `app/jobs/runner.process()` holds what
`cli.separate_one` used to do. All three paths therefore write the same flat folder (`job.json`,
`<stem>.wav|.mp3|.peaks.json`). `RESULT_FORMAT` and `RESULT_VERSION` now live in the runner (the CLI
re-exports them). Stem entries gained an optional `peaks` file name. The format stays v1: the
field is additive, and the importer generates missing peaks/MP3s. The importer accepts versions
1..RESULT_VERSION and refuses newer ones with "update the app".

**D24. Zip downloads are built once and cached in the job folder,** instead of streamed:
`download-<fmt>.zip` holds `job.json` plus the stems and peaks under `<song>/`. Audio is stored,
JSON deflated. It is written to a unique `.part` name and then renamed, so concurrent first
downloads are safe. Range requests then work for zips too, and the TTL sweep deletes them along
with the job. The WAV zip is itself a valid import.

**D25. Upload size cap: Content-Length first, then counting.** An ASGI middleware returns 413
before parsing when `Content-Length` exceeds the limit (plus 1 MB of form overhead). The handler
counts bytes again while copying the part to disk, which covers chunked bodies. Starlette spools
the multipart body before the handler runs, so a true early abort would need a custom parser. That
isn't worth it for a local app; M4 puts a proxy limit in front.

**D26. Cancelling is cooperative.** `POST /cancel` cancels a queued job at once, and only flags a
running one. The worker's progress callback reads the flag (it is returned by the same `UPDATE`
that writes progress) and raises `JobCancelled`. Partial outputs are deleted and the upload kept.
So a cancel lands at the next progress tick, never inside a model call. Long msst calls report
only at their start and end (see STATUS follow-ups). SIGINT/SIGTERM on the worker works the
same way, but puts the job back in the queue without counting the attempt.

**D27. SAM availability comes from config, plus a `/health` probe for `remote`.** `GET /api/models`
does not load anything:
- `none`: unavailable.
- `torch` / `mlx`: available if the package is installed (plus an Apple Silicon check for mlx).
- `remote`: `GET <remote_url>/health` with a 2 s timeout, cached for 60 s.

When SAM is unavailable, the reason points to the Colab import. `POST /api/jobs` with ukulele or
split then returns 422 `sam_unavailable`, rather than failing later in the worker.

**D28. Small frontend stack.** Vite + React + TypeScript (as created by `create-vite`, i.e. TypeScript 7)
with four runtime dependencies: react, react-dom, react-router and wavesurfer.js. There is no UI kit,
CSS framework or data-fetching library: one `app.css` with CSS variables (light/dark from
`prefers-color-scheme`), and `api.ts` with typed `fetch` wrappers. Uploads use `XMLHttpRequest`
because `fetch` has no upload progress. Checks are `tsc` + Vitest (no ESLint), plus one Playwright
end-to-end test.

**D29. Player engine as PLAN.md describes it, with gentler drift correction.**
- Each stem has an `HTMLAudioElement` playing the 192 kbps CBR MP3. CBR seeks accurately, and the
  files are about 7× smaller than the WAVs.
- `preservesPitch` (plus the webkit/moz prefixes) keeps the pitch at slower speeds.
- The signal path is `MediaElementSource → GainNode`. The `AudioContext` is created on the first Play
  click, and gain changes ramp over about 15 ms, so there are no clicks.
- The first stem is the master clock. Every 100 ms the others are compared with it:
  - 15–60 ms of drift: the stem's `playbackRate` is nudged by up to ±3 %.
  - Over 60 ms: a hard seek.
  - For 400 ms after any seek or play, nothing is measured or corrected (elements report stale times
    then).

  PLAN.md said "seek if > 30 ms". Repeated small seeks click, so I nudge instead. In headless
  Chromium the drift stayed under 1 ms. Real ears on a Mac are the open check.

**D30. wavesurfer only draws.** Each row's WaveSurfer gets `peaks` + `duration` from
`<stem>.peaks.json` and `media` = the engine's own element (with the absolute URL, so wavesurfer 8
doesn't reload it). The cursor therefore follows real playback, nothing is decoded in the browser,
and a click seeks the whole engine via the `interaction` event. The waveforms are scaled by one
shared factor, so relative levels between stems stay visible.

**D31. The A–B loop lives on an overview waveform.** Its peaks are the element-wise max of all stems.
You drag across it to create the loop (Regions plugin), then move or resize it. The engine wraps from
B to A, checked every animation frame plus every 100 ms tick.

**D32. SPA fallback in FastAPI.** When `frontend/dist/index.html` exists, any GET outside `/api/` that
isn't a file returns `index.html`, so `/jobs/<id>` survives a reload.
- Paths are resolved and must stay inside `dist`.
- `assets/*` (content-hashed) are cached for a year; everything else is `no-cache`.

This replaces the `StaticFiles(html=True)` mount from M1, which returned 404 for client routes.

**D33. `make dev` = API + worker + Vite.**
- Vite runs on 127.0.0.1:5173 and proxies `/api` (SSE included) to the API on 8000.
- Vite starts only once `frontend/node_modules` exists.
- On stop, `dev.py` signals the API and worker directly. Vite (npm → sh → vite) runs in its own
  process group, which gets SIGTERM, so it can't be orphaned.
- Playwright's web server uses `gracefulShutdown: SIGTERM`, so `dev.py` can stop its children.

**D34. Evaluation code is `app.evaluation`, run as `python -m app.evaluation`.** PLAN.md had
`eval/run_eval.py` with a `datasets.py` next to it. The plan changed for two reasons:
- A top-level `datasets.py` would shadow Hugging Face's `datasets` package, which Colab has installed.
- Script-style imports are awkward to test.

`eval/` now holds only data: `testset/README.md` (committed), plus `testset/<song>/`, `sets/` and `out/`
(all git-ignored). The package uses numpy and what `app` already uses, nothing more (no museval, no
pandas).

**D35. Two steps: `prepare` a canonical eval set, then `run` it.**
- A set is `<song>/mix.flac` + `<target>.flac` (24-bit) + `track.json`, which records each target's
  reference as `present`, `absent` (known silent, so only leakage is scored) or `unknown` (not scored).
  `rest` is never stored: it is computed as mix − guitar − ukulele, the pipeline's own definition.
- **MoisesDB:**
  - Guitar track types "clean/distorted electric guitar" → electric, "acoustic guitar" → acoustic.
  - "lap steel guitar or slide guitar" makes the split `unknown` for that song.
  - Ukulele only exists inside "other plucked" (banjo, mandolin, ukulele, harp), so ukulele is `unknown`
    when that stem is there, and `absent` otherwise.
  - Matching is case-insensitive and treats `_` as a space. Unrecognised types are logged.
  - Song selection prefers songs with both electric and acoustic guitar.
  - The strings come from the moisesdb library's taxonomy (`moisesdb/defaults.py`), **not** from a real
    `data.json`; check them on the first real `prepare --list`.
- **Your recordings:** fixed names (`guitar|electric_guitar|acoustic_guitar|ukulele|backing`), plus an
  optional `levels.toml`. The mix is set to −20 dBFS RMS with a −1 dBFS peak ceiling, and the same gain
  goes on every reference.
- `--excerpt N` keeps the N seconds where the quieter of the scored parts is loudest. That way a set for
  Colab is small (MoisesDB full download → about 10 × 60 s).

**D36. Systems are the real pipeline.**
- Every system except two is a `PipelineOptions` preset run through `run_pipeline`.
- The two exceptions are diagnostics:
  - `mix`: the input as every estimate, the baseline for "Δ mix".
  - `split_oracle`: SAM's split of the *true* guitar stem.
- Systems run song by song (the HQ grid needs both estimates in memory).
- Timing includes model loading, because the worker also loads models per job.
- A system that lacks the references it needs is recorded as `skipped`. `SamUnavailable` disables that
  system for the rest of the run, with one message.
- `--sam-override key=value` re-runs SAM settings and tags the rows, which keeps them apart in reports.

**D37. Metrics.**
- SDR the MDX way (whole track, no BSSEval projection), so it is comparable with MDX/MVSEP numbers.
- SI-SDR, and the median of 1 s segment SDRs (segments whose reference is below −60 dBFS are skipped).
- Leakage (estimate level relative to the mix) where the reference is absent. That is how false ukulele
  on guitar-only songs, and guitar taken from ukulele-only songs, show up.
- Across songs the report uses the **median**.

**D38. The HQ verdict comes from a weight grid, with leave-one-song-out scoring.**
- HQ is linear, so w·RoFormer + (1−w)·Demucs is scored for w = 0…1 in steps of 0.05, plus the config's
  weight, from one run of each model. w = 0 and w = 1 *are* the single models, so the comparison uses
  identical audio.
- HQ is kept only if its leave-one-song-out median beats the better single model by ≥ 0.2 dB
  (`--hq-margin`), because HQ doubles the run time.
- The report prints the exact config lines. The decision is applied by hand: the report never rewrites
  `config.toml`.
- **Dropping HQ** = `[pipeline] hq_model = ""`. `PipelineOptions.validate` then refuses `hq`, so the
  API returns 422 `bad_options`, and `GET /api/models` marks HQ unavailable with a reason the upload page
  shows.

**D39. Results are append-only JSONL, resumable and mergeable.**
- `results.jsonl` has one line per (song, system, tag), written as soon as the line exists.
- Re-running skips `ok`/`skipped` lines, and a damaged last line is ignored.
- If a run stops between a song's RoFormer/Demucs and its HQ grid, those models are re-run without being
  scored again.
- `report` merges several output folders (Colab's SAM runs plus the Mac's local runs). When there is a
  duplicate, the later folder wins, but a later failure never hides an earlier success.

**D40. Complex `scatter_add_` is patched on Apple GPUs** (2026-12-11, `separators/msst.py`).
- Mel-Band RoFormer sums complex masks with it; torch 2.11 raises "scatter(): Yet not supported for complex" on MPS,
  and `PYTORCH_ENABLE_MPS_FALLBACK` doesn't catch that error.
- The patch adds real and imaginary parts separately, only for complex tensors on MPS. CUDA and CPU are unchanged.
  A test checks that MPS matches the CPU.

**D41. Real models don't run on the Mac; they run on Colab.** (2026-12-11, user request: RAM reached 95 %. **Superseded by D43** for the guitar model.)
- This extends D15 to the local models too: the spike and `eval SYSTEMS=all` (not just `sam`) run in the notebook.
- The Mac runs only the light parts: the web app without models (`make dev-fake`, importing Colab zips) and tests.
- The free tier still can't host the app (D15), so where to deploy it is open (M4).

**D42. Guitar RoFormer only; SAM is dropped for now.** (2026-12-11, user's listening test.)
- On a real 30 s clip the user found only the plain guitar RoFormer stem good. SAM as the guitar extractor, SAM
  clean-up of the RoFormer stem, the acoustic/electric split and the ukulele stem were all rejected; vocal
  pre-clean was rejected earlier. The code stays; none of it is the default.
- `[pipeline] guitar_only = true` in config.toml enforces it: `PipelineOptions.validate()` refuses the parked options
  (so the API, worker and CLI all do), `GET /api/models` reports `guitar_only`, the upload page shows no options, and
  `make fetch-models` downloads only the guitar model. `config.experimental.toml` turns everything back on. The eval
  and the spike always allow the parked options, since comparing them is their job.

**D43. The guitar model runs on the Mac, with a GPU memory limit.** (2026-12-11, the user agreed; replaces D41 for this
model and the plan to run it on Kaggle.)
- RoFormer's attention was the memory hog: CUDA has a memory-efficient version, but MPS builds the whole matrix
  (60 bands x 8 heads x 1101 x 1101 floats = 2.2 GB), so a 4 GB limit failed. `msst.py` now runs it in slices of
  at most 256 MB on MPS. Bands are independent there, so the result is the same.
- `[memory] mps_limit_gb` (7.0; 4.0 at first, raised at the user's request the same day) caps the process: past it torch raises "out of memory" and the job fails with a message,
  instead of the Mac running out of RAM.
- Measured on 30 s of a real song: peak footprint 3.3 GB (MPS 2.7 GB, 8.9 GB before on a 20 s clip), RTF 1.49.

**D44. The app is containerized; the model weights are not baked into the image.** (2026-12-12, user request.)
- One image (frontend build + API + worker + CPU PyTorch), run by `compose.yaml` as `api` and `worker`. This is the
  Dockerfile part of M4; the Modal/SAM part stays parked.
- The model's runtime is in the container; the weights are in a `models` volume filled by `fetch-models`. That keeps
  the image reusable when the model changes, and doesn't redistribute a checkpoint whose license isn't confirmed
  (see MODELS.md).
- No separate model server: one worker runs one model, so an HTTP hop would add moving parts for nothing.
- torch/torchaudio come from PyTorch's CPU index (PyPI's x86_64 Linux wheels pull in the NVIDIA libraries);
  `compose.gpu.yaml` switches the index to CUDA. Versions still come from `uv.lock`.
- D3 still holds: dev on the Mac stays native.

**D45. One guitar switch instead of solo and mute; practice shortcuts survive mouse clicks.** (2026-12-12, user chose.)
- On / Off / Only covers both jobs with two stems and can't silence everything. Every stem except `rest` belongs to it.
- `Space` plays or pauses unless a button or checkbox was reached with `Tab`; `A`/`B` set the loop, `R` restarts,
  `-`/`+` change speed, `G` moves the switch, `U` restores the last loop. Arrows follow the same pointer-vs-`Tab` rule.
- A seek outside an active loop switches the loop off (it stays drawn); ±5 s stays inside it.
- A failed or cancelled job can be queued again from the upload already on disk (`POST /api/jobs/{id}/retry`).

## Research findings (with sources)

Checked on 2026-12-08/09 by reading source code. Hugging Face itself was unreachable, so model-card
facts come from search results and mirrors (marked V\* in MODELS.md).

- **msst** (github.com/ZFTurbo/Music-Source-Separation-Training @ `bb773113`, PyPI `msst` 0.1.0, MIT):
  - Device order is CUDA, then MPS, then CPU (`msst/_inference.py: resolve_device`). `force_cpu` overrides it.
  - `Separator.separate(audio, sample_rate=)` returns `{stem: (C, N)}`. Models with a `target_instrument` return only that stem.
  - Loading handles Demucs `.th` files (`state` key) as well as plain state dicts.
  - `docs/pretrained_models.md` lists htdemucs 6-stem with `config_htdemucs_6stems.yaml` and Meta's `5c90dfd2-34c22ccb.th`, and Kim's vocal RoFormer (`KimberleyJSN/melbandroformer/MelBandRoformer.ckpt`, SDR 10.98).
  - No becruily model is in its list.
- **becruily guitar**: HF repo `becruily/mel-band-roformer-guitar`, updated 2025-05-20 (search result). A mirror (`xavriley/source_separation_mirror`) has `becruily_guitar.ckpt` (~45 MB) and `config_guitar_becruily.yaml` (44.1 kHz stereo, n_fft 2048). The stem name, license and SDR were not verified.
- **SAM Audio** (github.com/facebookresearch/sam-audio @ `bb4c6999`, SAM License):
  - Python ≥ 3.11. 48 kHz (`config.py: sample_rate=48_000`); mono (`processor.batch_audio: wav.mean(0)`).
  - `model.separate(batch, predict_spans=, reranking_candidates=)` returns `SeparationResult(target, residual, noise)`, with lists per batch item.
  - Rerankers: CLAP, Judge, ImageBind. Models come in small/base/large, each also `-tv`.
  - Third-party GGUF numbers: about 8.6 GB in BF16 for a 15 s clip on base. A macOS install failure on xformers was reported in an HF discussion.
- **mlx-audio** (github.com/Blaizzy/mlx-audio @ `602f00a4`, MIT): `mlx_audio.sts.SAMAudio.from_pretrained("facebook/sam-audio-…")`, `separate_long(audios=(1,1,N), descriptions, chunk_seconds=10, overlap_seconds=3)`.
- **Demucs**: the repo was archived on 2025-01-01 (MIT). Its README says guitar quality is "okay" and piano bleeds.
- **python-audio-separator** (MIT): a fallback runner that documents MPS for RoFormer and Demucs. Not used yet.
- **MoisesDB**: non-commercial (CC BY-NC-SA 4.0 / NC-RCL), requested via music.ai/research. Its raw tracks include acoustic guitar.
- **macOS 26.4 MPS memory regression**: reported on Apple's developer forums (thread 824753). Check the macOS version if MPS runs out of memory.
- **Google Colab free tier** (Colab FAQ via search results, 2026-12-09; research.google.com itself was
  unreachable from the dev container): free-tier usage is restricted, and the restricted list includes
  connecting to remote proxies and bypassing the notebook interface to work mainly through another web
  UI; such runtimes can be terminated at any time. Google doesn't publish the free-tier limits (they
  vary): no GPU is guaranteed, idle runtimes time out, sessions last at most about 12 h (third-party),
  the GPU is usually a T4 (15 GB, compute capability 7.5, no native bf16), and system RAM is about
  12–13 GB (third-party, dated). Colab secrets are read with `google.colab.userdata.get(name)`.
- **SAM Audio memory and Colab** (github.com/facebookresearch/sam-audio issues #24, #79, #99, read
  2026-12-09): bf16 cuts VRAM to about 12 GB (small), 14 GB (base), 17 GB (large); fp32 peaks are far
  higher (one report: base about 24 GB); the span predictor is several billion parameters and is
  loaded by default; with the span predictor and rankers removed and chunking, 4–6 GB was reported;
  "quantisation to FP16 … does not separate audio correctly"; a maintainer recommends base, rerank
  size 1, span prediction off and windows of 10–30 s. Installing on Colab (Python 3.12, torch
  2.9.0+cu126 at the time) failed with numpy/protobuf conflicts in issue #79; the workaround reported
  there involved uninstalling TensorFlow and pinning protobuf. No report of inference on a T4 was
  found. Dependencies include perception-models (which pulls xformers), dacvae, ImageBind and CLAP
  from git; torch is unpinned.

## D47: Woodshed: the UI redesign (2026-12-12)

- The app is named **Woodshed** in the UI (user's choice). The folder and GitHub repository are `woodshed`; packages, the Docker image and env vars
  keep their old names.
- The home screen is the song library; upload moved to `/add`. Songs are kept until deleted (`ttl_hours = 0`;
  a positive value still expires them). `expires_at` is null then.
- Look: "Factory colours", with Geist after the user asked for a more modern font. DESIGN.md holds the rules.
- A song's finish is chosen by the browser (least used so far) and kept in localStorage, like its loop and speed.

## D48: The parked features were removed (2026-12-12)

At the user's request, everything D42 had parked was deleted rather than kept behind a profile: ukulele, the
electric/acoustic split, HQ, vocal pre-clean, SAM Audio and its GPU service, Colab and Kaggle, the M0 spike,
the M3 evaluation, the result-zip import, config profiles, `docs/PLAN.md`, and the Demucs, torchaudio and MLX
dependencies. The last commit that has them is `8440f04`.

- Entries above that describe those features are history. D42's "kept and tested" no longer applies.
- The schema is unchanged: the `options` and `source` columns of the jobs table are now unused.
- `job.json` keeps `format`/`version`; it no longer has `options` or `profile`.
- A new model still goes through `config.toml` and `separators/registry.py`.

## D49: Chords of the guitar stem, with lv-chordia (2026-12-12)

Chosen from published specs, issue trackers and reported results; **only the chosen model was run** (the user
asked not to test them all).

| Candidate | Why not / why |
|---|---|
| **lv-chordia** (chosen) | MIT code; uses the torch already installed; Python 3.11–3.13; weights in the wheel; large vocabulary; CPU. [PyPI](https://pypi.org/project/lv-chordia/) |
| [BTC](https://github.com/jayg996/BTC-ISMIR19) | MIT, but no package, last commit 2020, weight licence asked and unanswered (issues 14, 15) |
| [CREMA](https://github.com/bmcfee/crema) | TensorFlow; fails on Python 3.12 ([#41](https://github.com/bmcfee/crema/issues/41)); weight licence unclear ([#42](https://github.com/bmcfee/crema/issues/42)) |
| [madmom](https://github.com/CPJKU/madmom) | model files are non-commercial (CC BY-NC-SA); last release 2018, install problems |
| [autochord](https://pypi.org/project/autochord/) | TensorFlow, needs a Vamp plugin binary, downloads models at run time |
| [Chordino](https://github.com/c4dm/nnls-chroma) | GPL, needs a Vamp plugin binary; the Python wrapper stops at Python 3.11 ([chord-extractor](https://pypi.org/project/chord-extractor/)) |
| [Essentia](https://essentia.upf.edu/reference/std_ChordsDetection.html) | AGPL; major/minor only, marked experimental by its authors; no Linux arm64 wheel |

The most relevant accuracy figures found are a third party's own, on GuitarSet (solo guitar accompaniment),
from [chordotomy](https://pypi.org/project/chordotomy/), root / maj-min / sevenths: lv-chordia .846 / .893 / .839,
BTC .809 / .864 / .775, crema .816 / .873 / .785. We have not reproduced them.

How it is built:

- **On demand.** "Find chords" on the song page queues it (`jobs.chords_status`, schema v2); the worker runs it
  after any waiting separation. The stem flow is unchanged, and songs added earlier work too.
- **Cached** as `chords.json` in the job folder. `chords.VERSION` invalidates old results.
- **Optional** `chords` extra (about 50 MB). `make setup` and the Docker image include it.
- lv-chordia's own function returns bare labels, so `app/chords/recognizer.py` uses its parts and keeps the
  probabilities. **The version is pinned**: check this module before changing it.
- **Honest confidence.** Scores are uncalibrated, so the UI mostly uses three levels: clear (exact label ≥ 0.6),
  only the basic chord (root and triad ≥ 0.6), unsure (shown with "?" and the runner-up).
- Where the stem is near-silent for over a second, no chord is named, whatever the model says.
- No beat tracking: chord changes are not snapped to beats.
- The chord model is not a separator, so it is not in `config.toml` or the registry.
- Python 3.13 needs `audioop-lts` for lv-chordia's `pydub`; it is in the extra but **not tested** on 3.13.
