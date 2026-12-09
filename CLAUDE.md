# CLAUDE.md

@AGENTS.md

## Claude Code: start of every session

1. Read `docs/STATUS.md`. It says which milestone is current, what's done, and what's unverified.
2. If the "Verification state" table in STATUS.md still shows `make test` as never run, do that first:
   `make setup && make test`. Fix failures before building anything new, then update the table.
3. Pick the next unchecked item in STATUS.md. For a new milestone (M1–M4), use plan mode: base the plan on the
   matching section of `docs/PLAN.md` and on `docs/DECISIONS.md`, and get approval before writing code.
4. When you finish, tick the item in STATUS.md (and add to DECISIONS.md / MODELS.md if relevant).

## Notes for Claude

- The user wants questions only when they block progress. Prefer a sensible default and say which one you picked.
- Real model runs need weights (`make fetch-models`), and SAM needs HF access plus a GPU or MLX. Run
  `make spike-fake` / `make test-fast` to check plumbing changes quickly. Don't claim a model works until it
  has run on real audio, and record the result in MODELS.md.
- Never commit `models/`, `data/`, `spike/out/` or audio files. Never put tokens in files.
- Commit only when asked. Keep commit messages descriptive.
