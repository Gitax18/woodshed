"""Colab support: config profiles, SAM memory controls, the `app.cli` commands and the notebook."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from app import cli
from app.config import REPO_ROOT, deep_merge, load_config
from app.separators.fake import FakeSamBackend
from app.separators.sam_audio import SamAudioSeparator, is_out_of_memory
from app.separators.sam_backends import TorchSamBackend, drop_modules, resolve_dtype

from .conftest import ffmpeg_tone, make_mix

# -- config profiles ---------------------------------------------------------------------------


def test_deep_merge_tables_merge_values_replace():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    assert deep_merge(base, {"a": {"y": [3]}, "c": 2}) == {"a": {"x": 1, "y": [3]}, "b": 1, "c": 2}
    assert base["a"]["y"] == [1, 2]  # not mutated


def test_colab_profile_overlays_sam_settings(monkeypatch):
    for var in ("SAM_BACKEND", "SAM_DTYPE", "SAM_CHUNK_S", "SAM_MODEL_ID", "GI_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    base = load_config()
    colab = load_config(profile="colab")
    assert base.profile is None and colab.profile == "colab"
    sam = colab.model("sam_base")
    assert sam["backend"] == "torch" and sam["dtype"] == "bfloat16" and float(sam["chunk_s"]) == 10.0
    assert sam["model_id"] == "facebook/sam-audio-base"       # untouched keys survive the merge
    assert colab.model("roformer_guitar_becruily") == base.model("roformer_guitar_becruily")
    assert base.model("sam_base")["dtype"] == "float32"


def test_profile_from_env_and_env_overrides(monkeypatch):
    monkeypatch.setenv("GI_PROFILE", "colab")
    monkeypatch.setenv("SAM_MODEL_ID", "facebook/sam-audio-small")
    monkeypatch.setenv("SAM_CHUNK_S", "5")
    cfg = load_config()
    assert cfg.profile == "colab"
    assert cfg.model("sam_base")["model_id"] == "facebook/sam-audio-small"
    assert float(cfg.model("sam_base")["chunk_s"]) == 5.0


def test_unknown_profile_lists_available():
    with pytest.raises(FileNotFoundError, match="colab"):
        load_config(profile="nope")


# -- SAM memory controls -----------------------------------------------------------------------


def test_resolve_dtype():
    assert resolve_dtype("auto", (7, 5)) == "float32"      # T4: no native bf16
    assert resolve_dtype("auto", (8, 0)) == "bfloat16"     # A100 / L4 and newer
    assert resolve_dtype("auto", None) == "float32"
    assert resolve_dtype("BFloat16", (7, 5)) == "bfloat16"
    with pytest.raises(ValueError):
        resolve_dtype("int8", None)


def test_drop_modules_reports_missing():
    class Model:
        span_predictor = object()
        ranker = object()
        core = object()

    m = Model()
    dropped, missing = drop_modules(m, ["span_predictor", "ranker", "nonexistent"])
    assert dropped == ["span_predictor", "ranker"] and missing == ["nonexistent"]
    assert m.span_predictor is None and m.core is not None


def test_torch_backend_reads_config_without_importing_torch():
    b = TorchSamBackend("facebook/sam-audio-small", dtype="bfloat16", drop=["span_predictor"],
                        load_kwargs={"span_predictor": "none", "x": 1})
    assert b.load_kwargs == {"span_predictor": None, "x": 1}
    assert b.info()["dtype"] == "bfloat16" and b._model is None


class OutOfMemoryError(RuntimeError):
    """Stands in for torch.cuda.OutOfMemoryError (matched by class name)."""


class SmallGpuSamBackend(FakeSamBackend):
    """Fails with an out-of-memory error on windows longer than `limit_s`."""

    def __init__(self, limit_s: float):
        super().__init__()
        self.limit = int(limit_s * self.sample_rate)

    def separate(self, mono, description, **kw):
        if len(mono) > self.limit:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().separate(mono, description, **kw)


@pytest.mark.slow
def test_torch_backend_loads_with_the_installed_huggingface_hub(tmp_path, monkeypatch):
    """SAM's `_from_pretrained` (same signature below) requires `proxies` and `resume_download`, which
    huggingface_hub >= 1.0 no longer passes, and hands them to snapshot_download, which rejects them."""
    torch = pytest.importorskip("torch")
    import huggingface_hub

    seen = {}

    class SAMAudio(torch.nn.Module, huggingface_hub.ModelHubMixin):
        @classmethod
        def _from_pretrained(cls, *, model_id, cache_dir, force_download, proxies, resume_download,
                             local_files_only, token, map_location="cpu", strict=True, revision=None, **model_kwargs):
            seen.update(model_id=model_id, model_kwargs=model_kwargs)
            return cls()

    class SAMAudioProcessor:
        audio_sampling_rate = 48_000

        @classmethod
        def from_pretrained(cls, path):
            seen["processor"] = path
            return cls()

    def snapshot_download(repo_id):
        seen["repo_id"] = repo_id
        return str(tmp_path)

    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setitem(sys.modules, "sam_audio",
                        SimpleNamespace(SAMAudio=SAMAudio, SAMAudioProcessor=SAMAudioProcessor))
    b = TorchSamBackend("facebook/sam-audio-base", device="cpu", load_kwargs={"text_ranker": "none"})
    b.load()
    assert seen["repo_id"] == "facebook/sam-audio-base"
    assert seen["model_id"] == seen["processor"] == str(tmp_path)
    assert seen["model_kwargs"] == {"text_ranker": None}


def test_is_out_of_memory():
    assert is_out_of_memory(OutOfMemoryError("x"))
    assert is_out_of_memory(RuntimeError("MPS backend out of memory"))
    assert not is_out_of_memory(ValueError("bad prompt"))


def test_sam_halves_window_on_out_of_memory():
    mix = make_mix(12.0)
    sep = SamAudioSeparator("sam", backend=SmallGpuSamBackend(limit_s=3.5), prompts={"ukulele": "ukulele"},
                            chunk_s=8.0, overlap_s=1.0, min_chunk_s=2.0)
    stems = sep.separate(mix, {"ukulele"})
    assert sep.chunk_s == 2.0 and sep.oom_retries == 2
    np.testing.assert_allclose(stems["ukulele"] + stems["other"], mix, atol=1e-5)


def test_sam_gives_up_below_min_window():
    sep = SamAudioSeparator("sam", backend=SmallGpuSamBackend(limit_s=1.0), prompts={"ukulele": "ukulele"},
                            chunk_s=8.0, overlap_s=1.0, min_chunk_s=4.0)
    with pytest.raises(OutOfMemoryError):
        sep.separate(make_mix(10.0), {"ukulele"})


def test_sam_does_not_retry_other_errors():
    class Broken(FakeSamBackend):
        def separate(self, mono, description, **kw):
            raise ValueError("bad prompt")

    sep = SamAudioSeparator("sam", backend=Broken(), prompts={"ukulele": "ukulele"}, chunk_s=8.0, min_chunk_s=1.0)
    with pytest.raises(ValueError):
        sep.separate(make_mix(4.0), {"ukulele"})
    assert sep.chunk_s == 8.0


# -- app.cli -----------------------------------------------------------------------------------


def test_cli_separate_fake_writes_stems_manifest_zip(tmp_path):
    song = ffmpeg_tone(tmp_path / "My Song (demo).mp3", 6.0, ["-c:a", "libmp3lame"])
    out = tmp_path / "results"
    code = cli.main(["separate", "--profile", "experimental", "--fake", "--ukulele", "--split", "--mp3", "--zip", "--out", str(out), str(song)])
    assert code == 0
    folder = out / "My_Song_demo"
    manifest = json.loads((folder / "job.json").read_text())
    assert manifest["format"] == cli.RESULT_FORMAT and manifest["version"] == cli.RESULT_VERSION
    names = [s["name"] for s in manifest["stems"]]
    assert names == ["guitar", "electric_guitar", "acoustic_guitar", "ukulele", "rest"]
    for s in manifest["stems"]:
        assert (folder / s["wav"]).is_file() and (folder / s["mp3"]).is_file()
    assert manifest["partition_error"] < 1e-4
    assert [st["name"] for st in manifest["stages"]] == ["guitar", "ukulele", "guitar_split"]
    with zipfile.ZipFile(out / "My_Song_demo.zip") as zf:
        assert "My_Song_demo/job.json" in zf.namelist()
    # a second run does not overwrite the first
    assert cli.main(["separate", "--fake", "--out", str(out), str(song)]) == 0
    assert (out / "My_Song_demo-2" / "job.json").is_file()


def test_cli_separate_rejects_bad_options(tmp_path, capsys):
    song = ffmpeg_tone(tmp_path / "a.wav", 1.0, ["-c:a", "pcm_s16le"])
    assert cli.main(["separate", "--fake", "--no-guitar", "--out", str(tmp_path), str(song)]) == 2
    assert "at least one target" in capsys.readouterr().err


def test_cli_separate_reports_failed_song_and_continues(tmp_path):
    bad = tmp_path / "not_audio.mp3"
    bad.write_text("hello")
    good = ffmpeg_tone(tmp_path / "good.wav", 2.0, ["-c:a", "pcm_s16le"])
    assert cli.main(["separate", "--fake", "--out", str(tmp_path / "r"), str(bad), str(good)]) == 1
    assert (tmp_path / "r" / "good" / "job.json").is_file()


def test_cli_doctor_json(capsys):
    assert cli.main(["doctor", "--json", "--profile", "colab"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["config"]["profile"] == "colab"
    assert report["config"]["sam"]["backend"] == "torch"
    assert {"python", "ram_total_gb", "packages", "cuda"} <= set(report["environment"])
    assert isinstance(report["warnings"], list)


# -- notebook and pins -------------------------------------------------------------------------


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_colab_notebook_is_generated_from_script():
    gen = _load_script("make_colab_notebook")
    assert (REPO_ROOT / "notebooks" / "colab.ipynb").read_text() == gen.build(), \
        "run `make colab-notebook` after editing scripts/make_colab_notebook.py"
    nb = json.loads(gen.build())
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "app.cli\", \"separate\"" in code and "GI_PROFILE" in code
    assert '"app.evaluation", "run"' in code
    assert not re.search(r"ngrok|cloudflared|localtunnel|gradio", code, re.I)  # free-tier rules (D15)


def test_sam_commit_pinned_consistently():
    req = (REPO_ROOT / "requirements" / "sam-cuda.txt").read_text()
    modal = (REPO_ROOT / "backend" / "gpu_service" / "modal_app.py").read_text()
    pinned = re.search(r"sam-audio@([0-9a-f]{40})", req).group(1)
    assert f'SAM_AUDIO_COMMIT = "{pinned}"' in modal
