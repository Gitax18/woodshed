"""What gets evaluated. Each system is the app's own pipeline (`run_pipeline`) with a preset of options, so a
score describes what you would hear in the app. Two exceptions, both diagnostics: `mix` (the input as the
estimate: the baseline every improvement is measured against) and `split_oracle` (SAM's split applied to
the true guitar stem, i.e. the split's own error without the guitar model's).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import AppConfig
from ..pipeline import PipelineOptions, run_pipeline
from ..pipeline.run import COMPLEMENT
from ..separators import OTHER, Registry
from .sets import ABSENT, ACOUSTIC, ELECTRIC, GUITAR, PRESENT, REST, UKULELE, UNKNOWN, EvalTrack

ROFORMER, DEMUCS = "roformer_guitar_becruily", "demucs_6s"

Stems = dict[str, np.ndarray]
RunFn = Callable[[np.ndarray, dict[str, np.ndarray], Registry, AppConfig], tuple[Stems, dict[str, Any]]]


@dataclass(frozen=True)
class System:
    name: str
    group: str                                    # baseline | local | sam
    help: str
    options: dict[str, Any] = field(default_factory=dict)   # PipelineOptions overrides (pipeline systems)
    needs: tuple[str, ...] = ()                   # targets whose reference must be known (present or absent)
    needs_present: tuple[str, ...] = ()           # ... and must be present
    custom: str | None = None                     # "mix" | "split_oracle"

    @property
    def uses_sam(self) -> bool:
        return self.group == "sam"

    def applies_to(self, track: EvalTrack) -> bool:
        return (all(track.status(t) != UNKNOWN for t in self.needs)
                and all(track.status(t) == PRESENT for t in self.needs_present))


BASE = {"guitar": True, "ukulele": False, "split": False, "hq": False, "preclean": False}
SPLIT_NEEDS = (ELECTRIC, ACOUSTIC)

SYSTEMS: dict[str, System] = {s.name: s for s in [
    System("mix", "baseline", "No separation: the mix itself as every estimate (the baseline)", custom="mix"),
    System("roformer", "local", "Guitar RoFormer (becruily)", {**BASE, "guitar_model": ROFORMER}),
    System("demucs", "local", "htdemucs_6s guitar head", {**BASE, "guitar_model": DEMUCS}),
    System("preclean", "local", "Vocal RoFormer first, then the guitar RoFormer",
           {**BASE, "guitar_model": ROFORMER, "preclean": True}),
    System("split", "sam", "Guitar RoFormer, then SAM prompted for electric guitar (acoustic = remainder)",
           {**BASE, "guitar_model": ROFORMER, "split": True, "split_prompt": ELECTRIC}, needs=SPLIT_NEEDS,
           needs_present=(GUITAR,)),
    System("split_acoustic", "sam", "Guitar RoFormer, then SAM prompted for acoustic guitar",
           {**BASE, "guitar_model": ROFORMER, "split": True, "split_prompt": ACOUSTIC}, needs=SPLIT_NEEDS,
           needs_present=(GUITAR,)),
    System("split_oracle", "sam", "SAM split of the TRUE guitar stem (config split_prompt): the split's own error",
           needs=SPLIT_NEEDS, needs_present=(GUITAR,), custom="split_oracle"),
    System("ukulele", "sam", "Guitar RoFormer, then SAM ukulele inside the guitar stem (ukulele_source = guitar_family)",
           {**BASE, "guitar_model": ROFORMER, "ukulele": True, "ukulele_source": "guitar_family"}, needs=(UKULELE,)),
    System("ukulele_other", "sam", "Guitar RoFormer, then SAM ukulele in everything else (ukulele_source = other)",
           {**BASE, "guitar_model": ROFORMER, "ukulele": True, "ukulele_source": "other"}, needs=(UKULELE,)),
]}
GROUPS = {"local": ["mix", "roformer", "demucs", "preclean"],
          "sam": ["mix", "split", "split_acoustic", "split_oracle", "ukulele", "ukulele_other"]}
GROUPS["all"] = list(SYSTEMS)


def resolve(spec: str) -> list[System]:
    """'all' | 'local' | 'sam' | comma-separated names (groups allowed in the list)."""
    names: list[str] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part in GROUPS:
            names += GROUPS[part]
        elif part in SYSTEMS:
            names.append(part)
        else:
            raise ValueError(f"unknown system {part!r}; choose from {', '.join([*GROUPS, *SYSTEMS])}")
    seen: dict[str, None] = dict.fromkeys(names)
    return [SYSTEMS[n] for n in seen]


def run_system(system: System, mix: np.ndarray, refs: dict[str, np.ndarray], registry: Registry,
               cfg: AppConfig) -> tuple[Stems, dict[str, Any]]:
    """Return (estimates by target, extra info such as per-stage timings)."""
    if system.custom == "mix":
        return {t: mix for t in (GUITAR, UKULELE, ELECTRIC, ACOUSTIC, REST)}, {}
    if system.custom == "split_oracle":
        opts = PipelineOptions.from_config(cfg, guitar_only=False)
        sep = registry.get(opts.sam_model)
        out = sep.separate(refs[GUITAR], {opts.split_prompt})
        if opts.unload_between_stages:
            sep.unload()
        return {opts.split_prompt: out[opts.split_prompt], COMPLEMENT[opts.split_prompt]: out[OTHER]}, \
            {"split_prompt": opts.split_prompt}
    opts = PipelineOptions.from_config(cfg, guitar_only=False, **system.options)
    result = run_pipeline(mix, opts, registry)
    return dict(result.stems), {"stages_s": {k: round(v, 3) for k, v in result.timings_s.items()},
                                "options": {k: v for k, v in system.options.items()}}


def scored_targets(system: System, track: EvalTrack, estimates: Stems) -> list[str]:
    """Targets to score: those the system produced whose reference is known. The baseline skips absent
    references (leakage of the unprocessed mix means nothing)."""
    out = []
    for t in estimates:
        st = track.status(t)
        if st == UNKNOWN or (system.custom == "mix" and st == ABSENT):
            continue
        out.append(t)
    return out
