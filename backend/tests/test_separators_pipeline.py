import numpy as np
import pytest

from app.pipeline import PipelineOptions, run_pipeline
from app.separators import OTHER, Registry, SamUnavailable, model_targets
from app.separators.ensemble import EnsembleSeparator
from app.separators.fake import FakeSamBackend, FakeSeparator
from app.separators.sam_audio import SamAudioSeparator

ATOL = 1e-5


def test_fake_separator_partitions_exactly(mix):
    sep = FakeSeparator("f", bands={"guitar": (80, 5000)})
    out = sep.separate(mix, {"guitar"})
    assert set(out) == {"guitar", OTHER}
    np.testing.assert_allclose(out["guitar"] + out[OTHER], mix, atol=ATOL)


def test_separator_rejects_bad_input(mix):
    sep = FakeSeparator("f", bands={"guitar": (80, 5000)})
    with pytest.raises(ValueError):
        sep.separate(mix[0], {"guitar"})
    with pytest.raises(ValueError, match="cannot produce"):
        sep.separate(mix, {"ukulele"})


def test_ensemble_is_weighted_average(mix):
    a = FakeSeparator("a", bands={"guitar": (80, 1000)})
    b = FakeSeparator("b", bands={"guitar": (80, 5000)})
    ens = EnsembleSeparator("hq", members=[a, b], weights=[3, 1], target="guitar")
    out = ens.separate(mix, {"guitar"})
    expected = 0.75 * a.separate(mix)["guitar"] + 0.25 * b.separate(mix)["guitar"]
    np.testing.assert_allclose(out["guitar"], expected, atol=ATOL)
    assert not a.loaded and not b.loaded  # sequential mode unloads members after use


@pytest.mark.parametrize("mode", ["mask", "raw"])
def test_sam_separator_chunks_and_partitions(mix, mode):
    backend = FakeSamBackend()
    sep = SamAudioSeparator("sam", backend=backend, prompts={"ukulele": "ukulele"}, chunk_s=2.0,
                            overlap_s=0.5, output_mode=mode)
    seen = []
    out = sep.separate(mix, {"ukulele"}, progress=seen.append)
    assert out["ukulele"].shape == mix.shape
    np.testing.assert_allclose(out["ukulele"] + out[OTHER], mix, atol=ATOL)
    assert len(backend.calls) == 4  # 6 s in 2 s windows with 0.5 s overlap
    assert all(desc == "ukulele" and n == 2 * 48000 for desc, n in backend.calls)
    assert seen == sorted(seen) and seen[-1] == 1.0
    if mode == "raw":
        np.testing.assert_allclose(out["ukulele"][0], out["ukulele"][1])
    else:  # mask mode keeps the input's stereo differences
        assert not np.allclose(out["ukulele"][0], out["ukulele"][1])


def test_registry_builds_every_configured_model_in_fake_mode(cfg, mix):
    reg = Registry(cfg, fake=True)
    for name in cfg.models:
        sep = reg.get(name)
        assert set(model_targets(cfg, name)) == set(sep.targets), name
    assert reg.get("roformer_guitar_becruily") is reg.get("roformer_guitar_becruily")


def test_registry_sam_none_backend_is_explicit(cfg):
    with pytest.raises(SamUnavailable):
        Registry(cfg, sam_backend="none").get("sam_base")


ALL_OPTION_SETS = [
    dict(guitar=True),
    dict(guitar=True, hq=True),
    dict(guitar=True, preclean=True),
    dict(ukulele=True, guitar=False),
    dict(guitar=True, ukulele=True),
    dict(guitar=True, ukulele=True, ukulele_source="other"),
    dict(guitar=True, split=True),
    dict(guitar=True, ukulele=True, split=True, preclean=True, hq=True),
    dict(guitar=True, split=True, split_prompt="acoustic_guitar"),
]


@pytest.mark.parametrize("choices", ALL_OPTION_SETS)
def test_pipeline_stems_add_up_to_mix(cfg, mix, choices):
    opts = PipelineOptions.from_config(cfg, **choices)
    events = []
    result = run_pipeline(mix, opts, Registry(cfg, fake=True), progress=lambda f, s: events.append((f, s)))
    stems = result.stems
    assert list(stems) == opts.output_stems
    disjoint = sum(stems[k] for k in ("guitar", "ukulele") if k in stems)
    np.testing.assert_allclose(disjoint + stems["rest"], mix, atol=ATOL)
    if opts.split:
        np.testing.assert_allclose(stems["electric_guitar"] + stems["acoustic_guitar"], stems["guitar"], atol=ATOL)
    fracs = [f for f, _ in events]
    assert fracs == sorted(fracs) and fracs[-1] == 1.0
    assert set(result.timings_s) == {s.name for s in result.stages}


@pytest.mark.parametrize("choices", [dict(guitar=False, ukulele=False), dict(guitar=False, ukulele=True, split=True),
                                     dict(ukulele_source="nowhere", ukulele=True)])
def test_pipeline_rejects_invalid_options(cfg, mix, choices):
    with pytest.raises(ValueError):
        run_pipeline(mix, PipelineOptions.from_config(cfg, **choices), Registry(cfg, fake=True))
