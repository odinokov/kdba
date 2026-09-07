# kdba — Klemera–Doubal Biological Age

[![version](https://img.shields.io/github/v/tag/odinokov/kdba?label=version)](https://github.com/odinokov/kdba/tags)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
[![ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![tests](https://img.shields.io/badge/tests-27%20passing%20%7C%202%20skipped-brightgreen)
![kdm0 parity](https://img.shields.io/badge/BioAge%20kdm0%20parity-%3C1e--12-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

Numerically validated Python implementation of the Klemera & Doubal (2006)
biological age estimators, with bit-parity modes for both algorithms found in
the R [BioAge](https://github.com/dayoonkwon/BioAge) package lineage.
Runtime deps: `numpy` + `pandas`; Python ≥ 3.10; fully typed (`py.typed`,
mypy `--strict`).

Not on PyPI — install from source (`[dev]` adds pytest/ruff/mypy, needed only
to run the test suite):

```bash
git clone https://github.com/odinokov/kdba && cd kdba
python -m venv .venv && .venv/bin/pip install -e .        # library only
# or, with uv:  uv venv .venv && uv pip install -e .
# add the toolchain to run the tests:  .venv/bin/pip install -e ".[dev]"
```

Runnable as-is, on a synthetic cohort:

```python
import numpy as np, pandas as pd, kdba

# biological age deviates from chronological age by ~6 years; markers track BA
rng = np.random.default_rng(0)
ca = rng.uniform(30, 75, 2000)
ba = ca + rng.normal(0, 6, 2000)
ref = pd.DataFrame({
    "age": ca,
    "sbp": 90 + 0.7 * ba + rng.normal(0, 8, 2000),
    "crp": 0.4 + 0.02 * ba + rng.normal(0, 0.2, 2000),
    "hba1c": 4.0 + 0.03 * ba + rng.normal(0, 0.3, 2000),
    "alp": 45 + 0.4 * ba + rng.normal(0, 10, 2000),
})

fit = kdba.fit(ref, ["sbp", "crp", "hba1c", "alp"], age="age")   # mode="klemera2006"
out = kdba.predict(ref.head(3), fit)
print(out.round(2))
#      kdm  kdm_advance  kdm_uncorrected  kdm_z  kdm_n_missing
# 0  60.55         1.88            63.74   0.62              0
# 1  44.11         1.97            47.46  -0.64              0
# 2  30.42        -1.42            28.00  -1.68              0
```

A weak panel (few markers, or markers barely tracking age) makes the estimated
`s_BA²` non-positive; `klemera2006` raises `CalibrationError` rather than
returning a silently sign-flipped estimate.

API: `kdba.fit(data, biomarkers, age, mode, weights, groups, allow_missing)` →
`KDMFit` (or `GroupedKDMFit` with `groups=`); `kdba.predict(data, fit)`;
`kdba.recalibrate(fit, data)` re-estimates `s²`/`s_BA²` on a new population.
Errors: `kdba.KDMError(ValueError)`, `kdba.CalibrationError`.

## NHANES example

End to end on the BioAge NHANES data (`pip install pyreadr requests` for the
loader): train `bioage2020` per gender on NHANES III — the exact recipe behind
the published `kdm0` columns — and estimate one NHANES IV person; the shipped
`kdm0` value printed alongside is the parity receipt.

```python
from pathlib import Path

import pandas as pd
import pyreadr
import requests

import kdba


def nhanes(name: str) -> pd.DataFrame:
    p = Path(f"{name}.rda")
    if not p.exists():
        r = requests.get(
            f"https://raw.githubusercontent.com/dayoonkwon/BioAge/master/data/{p.name}",
            timeout=60,
        )
        r.raise_for_status()
        p.write_bytes(r.content)
    return pyreadr.read_r(p)[name]


n3, n4 = nhanes("NHANES3"), nhanes("NHANES4")
markers = ["fev", "sbp", "totchol", "hba1c", "albumin", "creat", "lncrp", "alp", "bun"]

train = n3[n3.age.between(30, 75) & (n3.pregnant == 0)]
fit = kdba.fit(train, markers, age="age", mode="bioage2020", groups="gender")

person = n4.dropna(subset=markers).sample(1, random_state=0)
out = kdba.predict(person, fit)
# kdm0 = the precomputed biological age shipped inside the BioAge NHANES4 data;
# kdm  = the same quantity computed here from scratch. They agree to < 1e-12;
# they print differently only because kdm goes through .round(2) while kdm0
# is shown unrounded.
print(pd.concat([person[["gender", "age", "kdm0"]], out.round(2)], axis=1).T)
#                     29105
# gender            1.00000
# age              44.00000
# kdm0             45.50835
# kdm              45.51000
# kdm_advance       1.51000
# kdm_uncorrected  48.59000
# kdm_z            -0.38000
# kdm_n_missing     0.00000
```

## Math

Each biomarker is regressed on chronological age in the reference data:
`x_j = q_j + k_j·CA + ε_j`, `sd(ε_j) = s_j`. For an individual:

    BA_E  = Σ_j (x_j − q_j) k_j / s_j²  /  Σ_j (k_j / s_j)²                (uncorrected)
    BA_EC = [Σ_j (x_j − q_j) k_j / s_j² + CA/s_BA²] / [Σ_j (k_j/s_j)² + 1/s_BA²]

    s_BA² = s² − s_r,   s² = mean of centered (BA_E − CA)²,
    s_r   = (1 − r_char²)/r_char² · (CA_max − CA_min)²/(12 m)
    r_char = Σ_j r_j²/√(1−r_j²)  /  Σ_j r_j/√(1−r_j²),   r_j = √R²_j

`s_r` estimates the sampling noise of BA_E via the r_char approximation; it is
exact only for homogeneous panels, so `ŝ_BA²` is a biased estimator of the true
var(BA − CA) under heterogeneous panels (verified analytically in the tests).
`s_BA² ≤ 0` means the panel is too weakly age-correlated to calibrate:
`klemera2006` raises `CalibrationError`, the parity modes warn (as R computes
silently).

## Modes

| | `klemera2006` | `bioage` | `bioage2020` |
|---|---|---|---|
| target | K&D 2006 paper | current `kdm_calc.R` (master) | `kdm_calc.R` @ `08b13654` (2020) |
| `s_j` | ddof 2 (unbiased) | ddof 1 (`sd(residuals)`, glm branch) | ddof 2 (`summary(lm)$sigma`) |
| `r_char` | paper formula above | `Σ\|k/s\|·√R² / Σ\|k/s\|` (equal on complete cases) | same as `bioage` |
| `s²` | centered, /n | centered, /n | `var(BA_E − CA)`, /(n−1) |
| missing markers | NaN row; `allow_missing=True` drops terms from **both** sums | calibration prorates numerator ×m/m_obs; final BA_EC keeps the **full** denominator; NaN only when >2 missing | plain sums: any missing → NaN |
| weights | frequency weights supported | — | — |

`kdba.recalibrate(fit, data)` with `mode="bioage"` reproduces R's
`kdm_calc(fit=..., s_ba2=NULL)` projection quirk. `kdm_z` is our extra output:
`(kdm − mean CA)/sd CA` of the fitting stratum's reference data.

## Provenance finding

The `kdm0`/`kdm_advance0` columns shipped in BioAge's NHANES data were **not**
produced by the package's current algorithm: the master `kdm_calc.R` re-run on
the shipped data diverges by up to ~43 years (and by ~3 y even complete-case).
They reproduce exactly (max diff < 1e-12) under the 2020-era `kdm_calc.R`
(commit `08b13654`, per-marker `lm`, in force when the `.rda` was built —
`data-raw/nhanes_all.R` calls the *installed* `BioAge::kdm_calc`). Hence
`mode="bioage2020"`, the algorithm behind the published columns.

## Validation

`validation/make_golden.R` runs both vendored, unmodified R lineages
(`kdm_calc.R`, `kdm_calc_2020.R`) on the BioAge NHANES data, hard-fails unless
the 2020 lineage reproduces shipped `kdm0` (< 1e-8), and exports goldens.
Gates on the full data:

| gate | scope | result |
|---|---|---|
| `bioage` vs live R (master) | params, scalars, 10,636 + 48,462 kdm values | max diff < 1e-11, 0 NA mismatches |
| `bioage2020` vs shipped `kdm0` | 9,583 (NHANES3) + 8,243 (NHANES4) values | max diff < 1e-12, 0 NA mismatches |

`tests/` (29 tests; 27 run offline, the 2 full-NHANES gates skip without local
data): R-golden parity for both parity modes incl. the
projection quirk (offline, from committed NHANES-derived fixtures), analytic
ground-truth recovery on the K&D generative model, weights ≡ row-duplication
invariance, mode-equivalence identities on complete cases, missingness
policies, grouping, failure modes — plus the two full-NHANES gates above as
pytest, auto-skipped unless the local data exists.

Reproduce: install R pkgs `dplyr`, `survey`; put `NHANES3.rda`/`NHANES4.rda`
(from the BioAge repo) in `data/`; then

    Rscript validation/make_golden.R
    .venv/bin/python validation/validate.py
    .venv/bin/python -m pytest -q && .venv/bin/python -m mypy

## Files

    src/kdba/                   the package (core.py, errors.py, py.typed)
    tests/                      pytest suite + committed NHANES-derived fixtures
    validation/kdm_calc.R       vendored upstream master (unmodified; BioAge, GPL-3)
    validation/kdm_calc_2020.R  vendored upstream @ 08b13654 (unmodified; BioAge, GPL-3)
    validation/make_golden.R    golden generator + kdm0 gate
    validation/validate.py      full-NHANES end-to-end gates (standalone)

The two vendored R files are unmodified source from
[dayoonkwon/BioAge](https://github.com/dayoonkwon/BioAge) (GPL-3) and are
included solely as the validation reference; the Python package itself is an
independent implementation of the published method.

This repo was produced from the original research code via the
[research-to-package](https://github.com/odinokov/research-to-package/)
workflow.

## Contributing

Issues and pull requests welcome at
[github.com/odinokov/kdba](https://github.com/odinokov/kdba/issues). Numeric
behavior is a parity spec: `.venv/bin/python -m pytest -q` and
`.venv/bin/python -m mypy` must stay green, and any change touching the math in
`src/kdba/core.py` needs the full R validation chain re-run (see Validation
above) with unchanged diffs. Bug reports are most useful with the mode, the
biomarker panel, and a minimal frame that reproduces.

## License

MIT (see `LICENSE`) for the `kdba` package and everything else in this repo,
except the two vendored BioAge R files in `validation/`, which remain GPL-3.0
(notice and full text in `validation/LICENSE`).

## References

- Klemera P, Doubal S. *A new approach to the concept and computation of biological age.* Mech Ageing Dev 2006;127:240–248. doi:10.1016/j.mad.2005.10.004
- Levine ME. *Modeling the rate of senescence…* J Gerontol A 2013;68:667–674. doi:10.1093/gerona/gls233
- Kwon D, Belsky DW. *A toolkit for quantification of biological age from blood chemistry…* GeroScience 2021;43:2795–2808. doi:10.1007/s11357-021-00480-5
- Sluiskes MH et al. *Clarifying the biological and statistical assumptions of cross-sectional biological age predictors.* BMC Med Res Methodol 2024;24:58. doi:10.1186/s12874-024-02181-x
