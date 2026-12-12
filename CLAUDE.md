# CLAUDE.md

@AGENTS.md

## Claude Code: start of every session

1. Read `docs/STATUS.md`. It says which milestone is current, what's done, and what's unverified.
2. On a machine where the tests haven't run yet (see the "Verification state" table in STATUS.md; e.g. the
   Mac), run `make setup frontend-setup && make check` first, and `make e2e` once Playwright's Chromium is
   installed (`cd frontend && npx playwright install chromium`). Fix failures before building anything new,
   then update the table.
3. Pick the next unchecked item in STATUS.md. For a new milestone (M1–M4), use plan mode: base the plan on the
   matching section of `docs/PLAN.md` and on `docs/DECISIONS.md`, and get approval before writing code.
4. When you finish, tick the item in STATUS.md (and add to DECISIONS.md / MODELS.md if relevant).

## Notes for Claude

- The user wants questions only when they block progress. Prefer a sensible default and say which one you picked.
- **Guitar only** (DECISIONS D42): don't work on or suggest the parked features (ukulele, split, HQ, pre-clean, SAM, Colab,
  Kaggle) unless asked. The user judges quality by ear.
- The guitar model runs on the user's 16 GB Mac with a memory limit (D43). Don't raise `mps_limit_gb` or run any other
  real model there without asking. `make dev-fake` / `make test-fast` check plumbing with no model.
- Don't claim a model works until it has run on real audio, and record the result in MODELS.md.
- Never commit `models/`, `data/`, `spike/out/` or audio files. Never put tokens in files.
- Commit only when asked. Keep commit messages descriptive.
