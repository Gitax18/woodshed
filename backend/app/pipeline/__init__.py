"""The separation tree: (vocal pre-clean) -> guitar family -> SAM ukulele / acoustic-electric split -> rest."""

from .run import PipelineOptions, PipelineResult, plan_stages, run_pipeline

__all__ = ["PipelineOptions", "PipelineResult", "plan_stages", "run_pipeline"]
