"""Run the real msst code paths with randomly initialised weights (no downloads).

Checks our wrapper against msst: config parsing, checkpoint loading (plain state dict and Demucs'
{"state": ...} layout), the stem-name mapping and the vendored htdemucs_6s config.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from app.config import REPO_ROOT
from app.separators import OTHER
from app.separators.msst import MsstSeparator

torch = pytest.importorskip("torch")
pytest.importorskip("msst")
from msst.utils.settings import get_model_from_config  # noqa: E402

pytestmark = pytest.mark.slow
SR = 44100


def tiny_roformer_config(tmp_path: Path, stem: str) -> Path:
    """The vendored KJ vocal config, shrunk and retargeted to `stem`."""
    text = (REPO_ROOT / "configs" / "config_vocals_mel_band_roformer_kj.yaml").read_text()
    for pattern, repl in [
        (r"\n  dim: 384", "\n  dim: 32"), (r"\n  depth: 6", "\n  depth: 1"), (r"heads: 8", "heads: 2"),
        (r"dim_head: 64", "dim_head: 16"), (r"chunk_size: 352800", "chunk_size: 88200"),
        (r"batch_size: 4", "batch_size: 1"), (r"use_amp: true", "use_amp: false"),
        (r"flash_attn: True", "flash_attn: False"), (r"- vocals", f"- {stem}"),
        (r"target_instrument: vocals", f"target_instrument: {stem}"),
    ]:
        text, n = re.subn(pattern, repl, text)
        assert n >= 1, pattern
    path = tmp_path / f"tiny_{stem}.yaml"
    path.write_text(text)
    return path


@pytest.fixture
def short_mix(mix):
    return mix[:, : 3 * SR]


def test_mel_band_roformer_wrapper(tmp_path, short_mix):
    cfg = tiny_roformer_config(tmp_path, "guitar")
    model, _ = get_model_from_config("mel_band_roformer", str(cfg))
    ckpt = tmp_path / "tiny.ckpt"
    torch.save(model.state_dict(), ckpt)

    sep = MsstSeparator("tiny", model_type="mel_band_roformer", config=cfg, checkpoint=ckpt,
                        stems={"guitar": "guitar"}, device="cpu")
    out = sep.separate(short_mix, {"guitar"})
    assert out["guitar"].shape == short_mix.shape and out["guitar"].dtype == np.float32
    assert np.isfinite(out["guitar"]).all()
    np.testing.assert_allclose(out["guitar"] + out[OTHER], short_mix, atol=1e-5)
    assert sep.device == "cpu"
    sep.unload()
    assert not sep.loaded


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_mel_band_roformer_on_mps_matches_cpu(tmp_path, short_mix):
    """torch has no complex scatter_add_ on MPS, which Mel-Band RoFormer needs (see _patch_mps_complex_scatter)."""
    cfg = tiny_roformer_config(tmp_path, "guitar")
    model, _ = get_model_from_config("mel_band_roformer", str(cfg))
    ckpt = tmp_path / "tiny.ckpt"
    torch.save(model.state_dict(), ckpt)
    outs = {}
    for device in ("cpu", "auto"):
        sep = MsstSeparator("tiny", model_type="mel_band_roformer", config=cfg, checkpoint=ckpt,
                            stems={"guitar": "guitar"}, device=device)
        sep.load()
        assert sep.device == ("cpu" if device == "cpu" else "mps")
        outs[device] = sep.separate(short_mix, {"guitar"})["guitar"]
        sep.unload()
    assert np.max(np.abs(outs["cpu"])) > 1e-3
    np.testing.assert_allclose(outs["auto"], outs["cpu"], atol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_sliced_attention_matches_whole_attention(monkeypatch):
    """MPS attention runs in slices to save memory (_slice_mps_attention); the result must not change."""
    from app.separators import msst as ours
    from msst.models.bs_roformer.attend import Attend

    ours._slice_mps_attention()
    q, k, v = (torch.randn(6, 2, 50, 16, device="mps") for _ in range(3))
    whole = Attend(flash=True).flash_attn(q, k, v)
    calls = []
    real = torch.nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention",
                        lambda *a, **kw: calls.append(a[0].shape[0]) or real(*a, **kw))
    monkeypatch.setattr(ours, "ATTENTION_SLICE_BYTES", 4 * 2 * 50 * 50 * 4)   # room for four of the six rows
    sliced = Attend(flash=True).flash_attn(q, k, v)
    assert calls == [4, 2]
    torch.testing.assert_close(sliced, whole, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_mps_memory_limit(monkeypatch):
    from app.separators.msst import _limit_mps_memory

    seen = []
    monkeypatch.setattr(torch.mps, "set_per_process_memory_fraction", seen.append)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10 * 2**30)
    _limit_mps_memory(4.0)
    _limit_mps_memory(50.0)
    _limit_mps_memory(0)
    assert seen == [pytest.approx(0.4), 1.0]


def test_wrong_stem_name_gives_a_helpful_error(tmp_path):
    cfg = tiny_roformer_config(tmp_path, "guitar")
    model, _ = get_model_from_config("mel_band_roformer", str(cfg))
    ckpt = tmp_path / "tiny.ckpt"
    torch.save(model.state_dict(), ckpt)
    sep = MsstSeparator("tiny", model_type="mel_band_roformer", config=cfg, checkpoint=ckpt,
                        stems={"Guitar": "guitar"}, device="cpu")
    with pytest.raises(ValueError, match=r"outputs \['guitar'\]"):
        sep.load()


def test_missing_checkpoint_points_to_fetch_models(tmp_path):
    sep = MsstSeparator("x", model_type="mel_band_roformer", config=tmp_path / "nope.yaml",
                        checkpoint=tmp_path / "nope.ckpt", stems={"guitar": "guitar"})
    with pytest.raises(FileNotFoundError, match="fetch-models"):
        sep.load()


def test_htdemucs_6s_vendored_config(tmp_path, short_mix):
    cfg = REPO_ROOT / "configs" / "config_htdemucs_6stems.yaml"
    model, _ = get_model_from_config("htdemucs", str(cfg))
    ckpt = tmp_path / "htdemucs_random.th"
    torch.save({"state": model.state_dict()}, ckpt)  # Meta's .th files keep weights under "state"

    sep = MsstSeparator("demucs", model_type="htdemucs", config=cfg, checkpoint=ckpt,
                        stems={"guitar": "guitar"}, device="cpu")
    sep.load()
    assert set(sep._model.instruments) == {"drums", "bass", "other", "vocals", "guitar", "piano"}
    out = sep.separate(short_mix, {"guitar"})
    assert out["guitar"].shape == short_mix.shape and np.isfinite(out["guitar"]).all()
    np.testing.assert_allclose(out["guitar"] + out[OTHER], short_mix, atol=1e-5)
