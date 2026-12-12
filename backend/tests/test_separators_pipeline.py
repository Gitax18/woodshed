import numpy as np
import pytest
from app.pipeline import run_pipeline
from app.separators import OTHER, Registry
from app.separators.fake import FakeSeparator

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
        sep.separate(mix, {"drums"})


def test_registry_builds_every_configured_model_in_fake_mode(cfg):
    reg = Registry(cfg, fake=True)
    for name in cfg.models:
        assert reg.get(name).targets == {"guitar"}
    assert reg.get(cfg.guitar_model) is reg.get(cfg.guitar_model)


def test_pipeline_gives_guitar_and_rest_that_add_up_to_the_mix(cfg, mix):
    sep = Registry(cfg, fake=True).get(cfg.guitar_model)
    seen = []
    stems = run_pipeline(mix, sep, progress=seen.append)
    assert list(stems) == ["guitar", "rest"]
    np.testing.assert_allclose(stems["guitar"] + stems["rest"], mix, atol=ATOL)
    assert seen[-1] == 1.0 and not sep.loaded   # unloaded again to free memory
