"""M3 evaluation: score the real pipeline against reference stems; choose defaults (HQ weights, split prompt,
ukulele source). CLI: `python -m app.evaluation prepare|run|report` (see __main__.py, docs/DECISIONS.md D34–D39).

Only numpy and what `app` already uses: model code is reached through `app.pipeline` and the registry.
"""
