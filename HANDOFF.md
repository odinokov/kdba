# HANDOFF — KDBA (Klemera–Doubal Biological Age)

## 1. Goal

(a) Replace the legacy notebook with a numerically-correct, documented KDM
implementation validated against K&D 2006 and the R BioAge package — **done**;
(b) productionize it as an installable typed package via /research-to-package —
**done through Phase 3** (no Phase 4: optimizations deliberately not proposed).

## 2. Current Progress

- Branch `main`, working tree clean. Key commits: `de3be68` (validated module),
  `468e27e` (Phase 1 scaffold), `2ef78f9` (Phase 2 port), then Phase 3 docs.
- Package `kdba` 0.1.0: `src/kdba/{__init__,core,errors}.py` + `py.typed`;
  editable-installed in `.venv` (uv; Python 3.10, numpy 2.2.6, pandas 2.2.3 —
  pinned, upgrades are gated Phase 4 work). mypy `--strict` clean.
- Tests: `tests/test_kdm.py` (27, offline via committed NHANES-derived fixtures
  in `tests/fixtures/`) + `tests/test_nhanes_full.py` (2 full-NHANES gates,
  auto-skip without local data). Last run: 29 passed.
- `validate.py` gates (last run): `bioage` vs live R < 1e-11; `bioage2020` vs
  shipped `kdm0` < 1e-12 (9,583 + 8,243 rows), 0 NA mismatches.
- Key finding (README §Provenance, CHANGELOG): shipped `kdm0` columns come from
  the 2020-era `kdm_calc.R` (`08b13654`); current master cannot reproduce them
  (~43 y off) → `mode="bioage2020"`.
- Gitignored local artifacts (present, regenerable): `data/*.rda`,
  `data/*_bridge.csv.gz`, `validation/out/*.csv`, `.venv/`.
- Legacy notebook still tracked, untouched (mentions removed from docs/code).
  NOTE: it once vanished from the worktree unexplained (no command targeted
  it); restored from HEAD — if it happens again, suspect an external hook.
- Memory: `~/.claude/projects/-home-denis-tools/memory/project_kdba_kdm.md`.

## 3. What Worked

- Full verification chain (repo root):
  `Rscript validation/make_golden.R && .venv/bin/python validation/validate.py && .venv/bin/python -m pytest -q && .venv/bin/python -m mypy`
- Env setup: `uv venv .venv --python 3.10` then
  `uv pip install --python .venv/bin/python -e ".[dev]"` (installs nothing
  beyond the pins; verify with `uv pip list`).
- R deps `dplyr`+`survey` in user lib (R 4.6.0); NHANES `.rda` from
  `https://raw.githubusercontent.com/dayoonkwon/BioAge/master/data/`.
- Ruff: `.venv/bin/python -m ruff format` / `check` (or system `python3 -m ruff`).

## 4. What Didn't Work

- Master `kdm_calc.R` chasing `kdm0`: never do it — that's the 2020 lineage's job.
- `formatC(digits=17)` in R exports pads with spaces (breaks pandas NA parsing);
  use `sprintf("%.17g")` (current code does).
- Pure-noise panels as an `s_ba2<=0` test are a coin flip; the deterministic
  trigger is `recalibrate` on rows lying exactly on the fitted lines.
- Invariants: vendored `validation/kdm_calc*.R` stay byte-identical to upstream;
  `tests/fixtures/*` regenerated only via `make_golden.R` (its `stopifnot`
  gates must pass); numeric expressions in `core.py` are the spec — re-run the
  full chain after any edit that could touch behavior.

## 5. Next Steps

All approved work is complete. Tag `v0.1.0` exists (on the Phase 3 commit);
the upstream issue draft is at `validation/upstream_issue_draft.md`
(repro numbers verified verbatim; NOT yet filed).

1. Cold-state sanity: `cd /home/denis/tools/KDBA && .venv/bin/python -m pytest -q`
   — expect `29 passed`. If not, record the error in §4 and stop.
2. (Optional, ask user) File the drafted issue on `dayoonkwon/BioAge`
   (gh CLI absent; use the GitHub API token in `~/.config/gh/hosts.yml`).
3. (Optional, ask user) `git rm` the legacy notebook.

Bootstrap: Read ./HANDOFF.md, start at §5 Next Steps.
