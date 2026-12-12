"""Run the separation tree. Every step is a two-way split, so the stems always add back up to the mix.

    mix --[vocal pre-clean]--> vocals | instrumental                       (optional)
    instrumental --[guitar model / HQ ensemble]--> guitar_family | non_guitar
    guitar_family --[SAM "ukulele"]--> ukulele | guitar                    (ukulele_source = guitar_family)
      or non_guitar --[SAM "ukulele"]--> ukulele | ...                      (ukulele_source = other)
    guitar --[SAM split_prompt]--> electric_guitar | acoustic_guitar        (split)
    rest = mix - guitar - ukulele   (electric/acoustic are parts of guitar, not extra)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from time import perf_counter
from typing import Any

import numpy as np

from ..config import AppConfig
from ..separators import OTHER, Registry

GUITAR, UKULELE, ELECTRIC, ACOUSTIC, REST, VOCALS = (
    "guitar", "ukulele", "electric_guitar", "acoustic_guitar", "rest", "vocals")
COMPLEMENT = {ELECTRIC: ACOUSTIC, ACOUSTIC: ELECTRIC}
UKULELE_SOURCES = ("guitar_family", "other")
HQ_OFF_REASON = ("HQ mode is off: [pipeline] hq_model is empty in config.toml, because the evaluation found "
                 "it doesn't beat the single guitar model (docs/DECISIONS.md)")

GUITAR_ONLY_REASON = ("The app is guitar only: it makes the guitar and the rest of the mix. Ukulele, split, HQ and vocal "
                      "pre-clean are parked (docs/DECISIONS.md D42); `--profile experimental` turns them on.")

ProgressCallback = Callable[[float, str], None]  # (overall fraction 0..1, current stage name)


@dataclass
class PipelineOptions:
    guitar: bool = True
    ukulele: bool = False
    split: bool = False
    hq: bool = False
    preclean: bool = False
    guitar_model: str = "roformer_guitar_becruily"
    hq_model: str = "hq_guitar"
    preclean_model: str = "vocals_kj"
    sam_model: str = "sam_base"
    ukulele_source: str = "guitar_family"
    split_prompt: str = ELECTRIC
    unload_between_stages: bool = True
    guitar_only: bool = False   # [pipeline] guitar_only: refuse the parked options

    @classmethod
    def from_config(cls, cfg: AppConfig, **choices: Any) -> PipelineOptions:
        names = {f.name for f in fields(cls)}
        defaults = {k: v for k, v in cfg.pipeline.items() if k in names}
        return cls(**{**defaults, **{k: v for k, v in choices.items() if v is not None}})

    def validate(self) -> None:
        if self.guitar_only and (self.ukulele or self.split or self.hq or self.preclean):
            raise ValueError(GUITAR_ONLY_REASON)
        if not (self.guitar or self.ukulele):
            raise ValueError("choose at least one target: guitar or ukulele")
        if self.hq and not self.hq_model:
            raise ValueError(HQ_OFF_REASON)
        if self.split and not self.guitar:
            raise ValueError("the acoustic/electric split needs the guitar target")
        if self.ukulele_source not in UKULELE_SOURCES:
            raise ValueError(f"ukulele_source must be one of {UKULELE_SOURCES}")
        if self.split_prompt not in COMPLEMENT:
            raise ValueError(f"split_prompt must be one of {sorted(COMPLEMENT)}")

    @property
    def output_stems(self) -> list[str]:
        out = [GUITAR] if self.guitar else []
        if self.guitar and self.split:
            out += [ELECTRIC, ACOUSTIC]
        if self.ukulele:
            out.append(UKULELE)
        return out + [REST]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage:
    name: str
    model: str
    weight: float  # relative cost, for the progress bar


def plan_stages(opts: PipelineOptions) -> list[Stage]:
    stages = []
    if opts.preclean:
        stages.append(Stage("vocal_removal", opts.preclean_model, 1.0))
    stages.append(Stage("guitar", opts.hq_model if opts.hq else opts.guitar_model, 2.0 if opts.hq else 1.0))
    if opts.ukulele:
        stages.append(Stage("ukulele", opts.sam_model, 1.5))
    if opts.guitar and opts.split:
        stages.append(Stage("guitar_split", opts.sam_model, 1.5))
    return stages


@dataclass
class PipelineResult:
    stems: dict[str, np.ndarray]
    timings_s: dict[str, float] = field(default_factory=dict)
    stages: list[Stage] = field(default_factory=list)


def run_pipeline(mix: np.ndarray, opts: PipelineOptions, registry: Registry,
                 progress: ProgressCallback | None = None) -> PipelineResult:
    opts.validate()
    stages = plan_stages(opts)
    by_name = {s.name: s for s in stages}
    total = sum(s.weight for s in stages)
    remaining_uses: dict[str, int] = {}
    for s in stages:
        remaining_uses[s.model] = remaining_uses.get(s.model, 0) + 1
    timings: dict[str, float] = {}
    done = 0.0

    def report(frac: float, stage: str) -> None:
        if progress:
            progress(min(frac, 1.0), stage)

    def run_stage(stage_name: str, audio: np.ndarray, target: str) -> tuple[np.ndarray, np.ndarray]:
        nonlocal done
        stage = by_name[stage_name]
        sep = registry.get(stage.model)
        start_done = done
        report(start_done / total, stage.name)
        t0 = perf_counter()
        out = sep.separate(audio, {target},
                           progress=lambda f: report((start_done + f * stage.weight) / total, stage.name))
        timings[stage.name] = perf_counter() - t0
        done += stage.weight
        remaining_uses[stage.model] -= 1
        if opts.unload_between_stages and remaining_uses[stage.model] == 0:
            sep.unload()
        return out[target], out[OTHER]

    instrumental = mix
    if opts.preclean:
        _vocals, instrumental = run_stage("vocal_removal", mix, VOCALS)
    family, non_guitar = run_stage("guitar", instrumental, GUITAR)

    stems: dict[str, np.ndarray] = {}
    guitar = family
    if opts.ukulele:
        if opts.ukulele_source == "guitar_family":
            stems[UKULELE], guitar = run_stage("ukulele", family, UKULELE)
        else:
            stems[UKULELE], _ = run_stage("ukulele", non_guitar, UKULELE)
    if opts.guitar:
        stems[GUITAR] = guitar
        if opts.split:
            part, remainder = run_stage("guitar_split", guitar, opts.split_prompt)
            stems[opts.split_prompt] = part
            stems[COMPLEMENT[opts.split_prompt]] = remainder
    stems[REST] = mix - sum(stems[k] for k in (GUITAR, UKULELE) if k in stems)
    report(1.0, "done")
    return PipelineResult(stems={k: stems[k] for k in opts.output_stems}, timings_s=timings, stages=stages)
