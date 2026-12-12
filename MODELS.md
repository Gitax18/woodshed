# Models

One separation model, on the Mac's GPU (MPS) with a 7 GB memory limit (DECISIONS D42, D43), registered in
`config.toml`; and one optional chord model, on the CPU (D49).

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

## Chords: lv-chordia (optional `chords` extra)

| | |
|---|---|
| Source | https://pypi.org/project/lv-chordia/1.1.0/ (packaged by https://github.com/openmirlab/lv-chordia) of https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition |
| Paper | Jiang, Chen, Li, Xia, ISMIR 2019: https://archives.ismir.net/ismir2019/paper/000078.pdf |
| Files | five checkpoints inside the wheel, ~2.9 MB each (`share/lv-chordia/cache_data/`), an ensemble |
| Runs as | `app/chords/recognizer.py`: CQT at 22.05 kHz -> five CNN + BiLSTM networks on the CPU -> HMM decoding |
| Licence | code MIT. **Weights not explicitly confirmed**: the question is open upstream (music-x-lab issue #4). Trained on annotations of commercial recordings |
| Status | **V** (2026-12-12): run on the user's guitar stem. Accuracy on it **not measured** (no labelled chords) and not yet judged by ear |

| Ensemble member | SHA-256 | Bytes |
|---|---|---|
| s0 | `921b42d5d1cf9ce1c0c0e45a74d409b8066e0acec46058ef74e24ee0fb540761` | 5746183 |
| s1 | `bcb75859e0efa256696cf5da396b320093317b9b1d9560c304f46c25fe1f8b17` | 5746175 |
| s2 | `acddf85c3fff29954c4877021177d72e2cba9f729ce80c1010f054c477bf3f61` | 5746179 |
| s3 | `65d81a3ab73435aaaade586981b4cabdf57b8953d76052703e6968c32ef8421c` | 5746175 |
| s4 | `5ff6b0ec85640e17a09a9b3de68c93fdd45adc24488e8fa9be5715c28d561122` | 5746227 |

The checkpoints load with `torch.load(weights_only=True)`: no pickled code is run.

Measured on the MacBook Air M5, CPU only:

- 185 s guitar stem: 4.5 to 6 s, peak resident memory 1.7 GB.
- 600 s (the upload limit): 12 s, 3.7 GB. Without running the convolutions in time blocks
  (`convolve_in_blocks`) it needed 9 GB; the segments are identical either way.

The scores shown in the player are the ensemble's averaged probabilities, normalised over the chord vocabulary.
They are **not calibrated** on guitar recordings. The thresholds are in `app/chords/segments.py`.

## Tried and rejected

Demucs (htdemucs_6s), a vocal pre-clean model and SAM Audio (ukulele and acoustic/electric split) were rejected by
ear on 2026-12-11 and removed (D48). Their measurements are in this file's history at commit `8440f04`.
