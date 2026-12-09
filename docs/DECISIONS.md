# Decisions and research findings

Why the code looks the way it does. Newest decisions are appended at the end. Where this file
differs from [PLAN.md](PLAN.md), this file is current.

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
  Mac app through an import of the result folder (`job.json`, D18), planned for M1. The remote GPU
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
