"""End-to-end validation of kdba against BioAge on the full NHANES data.

Gate 1: mode="bioage" reproduces a live run of the vendored current-master
        kdm_calc.R (params, scalars, and every kdm/kdm_advance value).
Gate 2: mode="bioage2020" reproduces the kdm0/kdm_advance0 columns shipped in
        the BioAge NHANES3/NHANES4 .rda data (Levine-2013 biomarker recipe).

Prerequisite:  Rscript validation/make_golden.R   (writes data/*_bridge.csv.gz
and validation/out/).  Run from the repo root:  python3 validation/validate.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)  # fallback when kdba is not installed
import kdba

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "out"
BIOMARKERS = [
    "fev",
    "sbp",
    "totchol",
    "hba1c",
    "albumin",
    "creat",
    "lncrp",
    "alp",
    "bun",
]
TOL = 1e-8


def report(label, got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    na_mismatch = int((np.isnan(got) != np.isnan(want)).sum())
    both = np.isfinite(got) & np.isfinite(want)
    d = float(np.abs(got[both] - want[both]).max()) if both.any() else 0.0
    print(
        f"  {label:<44} n={both.sum():>6}  max|diff|={d:.3e}  NA-mismatch={na_mismatch}"
    )
    assert d < TOL and na_mismatch == 0, f"FAILED: {label}"


def main():
    n3 = pd.read_csv(ROOT / "data" / "nhanes3_bridge.csv.gz")
    n4 = pd.read_csv(ROOT / "data" / "nhanes4_bridge.csv.gz")
    train = n3[n3.age.between(30, 75) & (n3.pregnant == 0)]

    print("Gate 1: mode='bioage' vs live R run of current-master kdm_calc.R")
    gfit = kdba.fit(train, BIOMARKERS, age="age", mode="bioage", groups="gender")
    for sex, tag in ((2, "f"), (1, "m")):
        f = gfit.fits[sex]
        p = (
            pd.read_csv(OUT / f"nhanes_params_{tag}.csv")
            .set_index("bm")
            .loc[BIOMARKERS]
        )
        for name, mine, ref in (
            ("q", f.q, p.q),
            ("k", f.k, p.k),
            ("s", f.s, p.s),
            ("r2", f.r2, p.r),
        ):
            report(f"params gender={sex} {name}", mine.to_numpy(), ref.to_numpy())
        sc = pd.read_csv(OUT / f"nhanes_scalars_{tag}.csv").iloc[0]
        report(
            f"scalars gender={sex}",
            [f.r_char, f.s_r, f.s2, f.s_ba2, f.n, *f.age_range],
            [sc.rchar, sc.s_r, sc.s2, sc.s_ba2, sc.nobs, sc.age_min, sc.age_max],
        )
    for data, golden_file in (
        (train, "nhanes3_kdm_master.csv"),
        (n4, "nhanes4_kdm_master.csv"),
    ):
        golden = pd.read_csv(OUT / golden_file).set_index("sampleID")
        out = kdba.predict(data, gfit).set_index(data.sampleID)
        for col in ("kdm", "kdm_advance"):
            report(f"{golden_file} {col}", out[col], golden.loc[out.index, col])

    print("Gate 2: mode='bioage2020' vs shipped kdm0/kdm_advance0 columns")
    gfit20 = kdba.fit(train, BIOMARKERS, age="age", mode="bioage2020", groups="gender")
    for data, label in (
        (train, "NHANES3 (training rows)"),
        (n4, "NHANES4 (projection)"),
    ):
        out = kdba.predict(data, gfit20)
        report(f"{label} kdm vs kdm0", out["kdm"], data.kdm0)
        report(
            f"{label} kdm_advance vs kdm_advance0",
            out["kdm_advance"],
            data.kdm_advance0,
        )

    print("VALIDATION OK")


if __name__ == "__main__":
    main()
