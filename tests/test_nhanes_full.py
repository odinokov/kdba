"""Full-NHANES parity gates (the validate.py checks, as pytest).

Runs only when the gitignored local NHANES artifacts exist
(``Rscript validation/make_golden.R`` creates them); skipped otherwise so the
suite stays green offline.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kdba

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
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

pytestmark = pytest.mark.skipif(
    not (DATA / "nhanes3_bridge.csv.gz").exists()
    or not (OUT / "nhanes_params_f.csv").exists(),
    reason="local NHANES bridges/goldens not generated (run: Rscript validation/make_golden.R)",
)


def assert_close(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert (np.isnan(got) == np.isnan(want)).all()
    both = np.isfinite(got)
    np.testing.assert_allclose(got[both], want[both], rtol=0, atol=TOL)


@pytest.fixture(scope="module")
def nhanes():
    n3 = pd.read_csv(DATA / "nhanes3_bridge.csv.gz")
    n4 = pd.read_csv(DATA / "nhanes4_bridge.csv.gz")
    train = n3[n3.age.between(30, 75) & (n3.pregnant == 0)]
    return train, n4


def test_bioage_matches_live_r_on_full_nhanes(nhanes):
    train, n4 = nhanes
    gfit = kdba.fit(train, BIOMARKERS, age="age", mode="bioage", groups="gender")
    for sex, tag in ((2, "f"), (1, "m")):
        f = gfit.fits[sex]
        p = (
            pd.read_csv(OUT / f"nhanes_params_{tag}.csv")
            .set_index("bm")
            .loc[BIOMARKERS]
        )
        for mine, ref in ((f.q, p.q), (f.k, p.k), (f.s, p.s), (f.r2, p.r)):
            assert_close(mine.to_numpy(), ref.to_numpy())
        sc = pd.read_csv(OUT / f"nhanes_scalars_{tag}.csv").iloc[0]
        assert_close(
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
            assert_close(out[col], golden.loc[out.index, col])


def test_bioage2020_reproduces_shipped_kdm0(nhanes):
    train, n4 = nhanes
    gfit = kdba.fit(train, BIOMARKERS, age="age", mode="bioage2020", groups="gender")
    for data in (train, n4):
        out = kdba.predict(data, gfit)
        assert_close(out["kdm"], data.kdm0)
        assert_close(out["kdm_advance"], data.kdm_advance0)
