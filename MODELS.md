# Models

The app uses one model, on the Mac's GPU (MPS) with a 7 GB memory limit (DECISIONS D42, D43). Models are
registered in `config.toml`.

Status: **V** = verified by reading the code or docs, or by running it (date given). **A** = assumption.

## Guitar: `roformer_guitar_becruily`

| | |
|---|---|
| Source | https://huggingface.co/becruily/mel-band-roformer-guitar |
| Files | `becruily_guitar.ckpt` (~45 MB), `config_guitar_becruily.yaml` |
| Runs as | msst `mel_band_roformer`, 44.1 kHz stereo; its stem is `Guitar` (capital G), mapped in config.toml |
| Licence | **Not confirmed**: read the model card before distributing anything |
| Status | **V** (2026-12-11): downloaded and run on real audio. SDR not measured; judged by ear by the user |

| File | SHA-256 | Bytes |
|---|---|---|
| models/becruily_guitar/becruily_guitar.ckpt | `83472bbf125774af5282d2e0b86df89eaf2dd45e8a4ec8d68e820ebf3e42a83c` | 45142183 |
| models/becruily_guitar/config_guitar_becruily.yaml | `b681c3f886251b04b666b3f06e87ce65d7ec610e40b5d75915c01782e5444b0e` | 1411 |

Measured on the MacBook Air M5 (16 GB), with sliced attention (D43):

- 30 s of a real song, 4 GB GPU cap: 44.7 s (RTF 1.49), peak footprint 3.3 GB, MPS peak 2.7 GB.
- A full 185 s song through the web app, 7 GB cap: 188.6 s (RTF 1.02).

## Runner

`msst` 0.1.0 (ZFTurbo/Music-Source-Separation-Training, MIT). **V**: `msst.Separator(model_type=, config_path=,
checkpoint_path=, force_cpu=)`; `.separate(array, sample_rate=)` returns `{stem: (C, N)}`; device order is CUDA, then
MPS, then CPU. It pins `torch<2.12`. It loads checkpoints with `torch.load(weights_only=False)` (pickle), so only
use the source above and check the hashes. Mel-Band RoFormer on MPS needs the complex `scatter_add_` patch (D40).

## Tried and rejected

Demucs (htdemucs_6s), a vocal pre-clean model and SAM Audio (ukulele and acoustic/electric split) were rejected by
ear on 2026-12-11 and removed (D48). Their measurements are in this file's history at commit `8440f04`.
