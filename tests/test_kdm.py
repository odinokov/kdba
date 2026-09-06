"""Tests for kdba.

Three layers:
- Golden: bit-parity of mode="bioage" against CSVs produced by the vendored,
  unmodified BioAge kdm_calc.R (validation/make_golden.R).
- Synthetic: mode="klemera2006" against the K&D generative model where the
  truth (q, k, s, s_BA) is known analytically.
- Contract: error handling, missingness, weights, grouping, output columns.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kdba

FIX = Path(__file__).parent / "fixtures"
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def golden():
    g = {
        name: pd.read_csv(FIX / f"fixture_{name}.csv")
        for name in [
            "train",
            "test",
            "params",
            "scalars",
            "train_out",
            "test_out",
            "test_out_quirk",
            "params_2020",
            "scalars_2020",
            "train_out_2020",
            "test_out_2020",
        ]
    }
    return g


@pytest.fixture(scope="module")
def compat_fits(golden):
    return {
        sex: kdba.fit(
            golden["train"][golden["train"].gender == sex],
            BIOMARKERS,
            age="age",
            mode="bioage",
        )
        for sex in (1, 2)
    }


@pytest.fixture(scope="module")
def v2020_fits(golden):
    return {
        sex: kdba.fit(
            golden["train"][golden["train"].gender == sex],
            BIOMARKERS,
            age="age",
            mode="bioage2020",
        )
        for sex in (1, 2)
    }


def synth(
    n,
    s_ba=6.0,
    seed=0,
    q=(10.0, 120.0, 4.0, -30.0, 0.5),
    k=(0.4, -0.9, 0.05, 1.5, 0.02),
    s=(5.0, 12.0, 0.8, 18.0, 0.3),
):
    """K&D generative model: CA ~ U(30, 75); BA = CA + N(0, s_ba^2); x_j = q_j + k_j*BA + N(0, s_j^2)."""
    rng = np.random.default_rng(seed)
    ca = rng.uniform(30, 75, n)
    ba = ca + rng.normal(0, s_ba, n)
    X = {
        f"x{j}": qj + kj * ba + rng.normal(0, sj, n)
        for j, (qj, kj, sj) in enumerate(zip(q, k, s))
    }
    return pd.DataFrame({"age": ca, "ba_true": ba, **X})


SYNTH_MARKERS = [f"x{j}" for j in range(5)]


# ---------------------------------------------------------------------------
# Golden parity with BioAge kdm_calc.R (mode="bioage")
# ---------------------------------------------------------------------------


def test_compat_params_match_r(golden, compat_fits):
    for sex, f in compat_fits.items():
        p = (
            golden["params"][golden["params"].gender == sex]
            .set_index("bm")
            .loc[list(BIOMARKERS)]
        )
        np.testing.assert_allclose(f.q.to_numpy(), p.q.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.k.to_numpy(), p.k.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.s.to_numpy(), p.s.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.r2.to_numpy(), p.r.to_numpy(), rtol=1e-8)


def test_compat_scalars_match_r(golden, compat_fits):
    for sex, f in compat_fits.items():
        sc = golden["scalars"][golden["scalars"].gender == sex].iloc[0]
        np.testing.assert_allclose(
            [f.r_char, f.s_r, f.s2, f.s_ba2, f.age_range[0], f.age_range[1]],
            [sc.rchar, sc.s_r, sc.s2, sc.s_ba2, sc.age_min, sc.age_max],
            rtol=1e-8,
        )
        assert f.n == sc.nobs


def _assert_kdm_matches(out, expected_frame, sample_ids):
    exp = expected_frame.set_index("sampleID").loc[sample_ids]
    np.testing.assert_allclose(
        out["kdm"].to_numpy(), exp["kdm"].to_numpy(), rtol=1e-8, equal_nan=True
    )
    np.testing.assert_allclose(
        out["kdm_advance"].to_numpy(),
        exp["kdm_advance"].to_numpy(),
        rtol=1e-8,
        atol=1e-8,
        equal_nan=True,
    )


def test_compat_kdm_matches_r_on_training_data(golden, compat_fits):
    for sex, f in compat_fits.items():
        sub = golden["train"][golden["train"].gender == sex]
        _assert_kdm_matches(kdba.predict(sub, f), golden["train_out"], sub.sampleID)


def test_compat_projection_matches_r(golden, compat_fits):
    for sex, f in compat_fits.items():
        sub = golden["test"][golden["test"].gender == sex]
        _assert_kdm_matches(kdba.predict(sub, f), golden["test_out"], sub.sampleID)


def test_compat_recalibrated_projection_matches_r_quirk(golden, compat_fits):
    # BioAge: kdm_calc(fit=..., s_ba2=NULL) recomputes s_ba2 = s2(new data) - s_r(train).
    for sex, f in compat_fits.items():
        sub = golden["test"][golden["test"].gender == sex]
        refit = kdba.recalibrate(f, sub)
        sc = golden["scalars"][golden["scalars"].gender == sex].iloc[0]
        np.testing.assert_allclose(refit.s_ba2, sc.s_ba2_quirk, rtol=1e-8)
        _assert_kdm_matches(
            kdba.predict(sub, refit), golden["test_out_quirk"], sub.sampleID
        )


def test_compat_masks_rows_with_more_than_two_missing():
    data = synth(500, seed=3)
    f = kdba.fit(data, SYNTH_MARKERS, age="age", mode="bioage")
    probe = data.head(3).copy()
    probe.iloc[0, probe.columns.get_indexer(SYNTH_MARKERS[:3])] = (
        np.nan
    )  # 3 missing -> NA
    probe.iloc[1, probe.columns.get_indexer(SYNTH_MARKERS[:2])] = (
        np.nan
    )  # 2 missing -> kept
    out = kdba.predict(probe, f)
    assert np.isnan(out["kdm"].iloc[0]) and np.isfinite(out["kdm"].iloc[1:]).all()
    assert list(out["kdm_n_missing"]) == [3, 2, 0]


@pytest.mark.parametrize("mode", ["bioage", "bioage2020"])
def test_compat_rejects_weights(mode):
    data = synth(100).assign(w=1.0)
    with pytest.raises(ValueError, match="weights"):
        kdba.fit(data, SYNTH_MARKERS, age="age", mode=mode, weights="w")


# ---------------------------------------------------------------------------
# Golden parity with the 2020-era kdm_calc.R (mode="bioage2020"), the
# algorithm that generated the shipped NHANES kdm0/kdm_advance0 columns
# ---------------------------------------------------------------------------


def test_2020_params_match_r(golden, v2020_fits):
    for sex, f in v2020_fits.items():
        p = (
            golden["params_2020"][golden["params_2020"].gender == sex]
            .set_index("bm")
            .loc[list(BIOMARKERS)]
        )
        np.testing.assert_allclose(f.q.to_numpy(), p.q.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.k.to_numpy(), p.k.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.s.to_numpy(), p.s.to_numpy(), rtol=1e-8)
        np.testing.assert_allclose(f.r2.to_numpy(), p.r.to_numpy(), rtol=1e-8)


def test_2020_scalars_match_r(golden, v2020_fits):
    for sex, f in v2020_fits.items():
        sc = golden["scalars_2020"][golden["scalars_2020"].gender == sex].iloc[0]
        np.testing.assert_allclose(
            [f.r_char, f.s_r, f.s2, f.s_ba2],
            [sc.rchar, sc.s_r, sc.s2, sc.s_ba2],
            rtol=1e-8,
        )
        assert f.n == sc.nobs


def test_2020_kdm_matches_r_on_training_data(golden, v2020_fits):
    for sex, f in v2020_fits.items():
        sub = golden["train"][golden["train"].gender == sex]
        _assert_kdm_matches(
            kdba.predict(sub, f), golden["train_out_2020"], sub.sampleID
        )


def test_2020_projection_matches_r(golden, v2020_fits):
    for sex, f in v2020_fits.items():
        sub = golden["test"][golden["test"].gender == sex]
        _assert_kdm_matches(kdba.predict(sub, f), golden["test_out_2020"], sub.sampleID)


def test_2020_any_missing_marker_gives_nan():
    data = synth(500, seed=18)
    f = kdba.fit(data, SYNTH_MARKERS, age="age", mode="bioage2020")
    probe = data.head(2).copy()
    probe.loc[probe.index[0], "x0"] = np.nan
    out = kdba.predict(probe, f)
    assert np.isnan(out["kdm"].iloc[0]) and np.isfinite(out["kdm"].iloc[1])


# ---------------------------------------------------------------------------
# Paper mode (mode="klemera2006") against analytic ground truth
# ---------------------------------------------------------------------------


def test_paper_recovers_generative_parameters():
    q, k, s, s_ba = (
        (10.0, 120.0, 4.0, -30.0, 0.5),
        (0.4, -0.9, 0.05, 1.5, 0.02),
        (5.0, 12.0, 0.8, 18.0, 0.3),
        6.0,
    )
    f = kdba.fit(
        synth(200_000, s_ba=s_ba, seed=1, q=q, k=k, s=s), SYNTH_MARKERS, age="age"
    )
    qa, ka, sa = np.asarray(q), np.asarray(k), np.asarray(s)
    # x_j = q_j + k_j*BA + e: regression on CA has slope k_j and residual sd sqrt(k_j^2 s_ba^2 + s_j^2)
    s_fit2 = ka**2 * s_ba**2 + sa**2
    np.testing.assert_allclose(f.k.to_numpy(), ka, rtol=2e-2)
    np.testing.assert_allclose(f.q.to_numpy(), qa, rtol=2e-2, atol=0.5)
    np.testing.assert_allclose(f.s.to_numpy(), np.sqrt(s_fit2), rtol=2e-2)
    # Analytic chain for CA ~ U(30, 75), var_CA = 45^2/12.  Note ŝ_BA^2 is NOT an
    # unbiased estimator of s_ba^2: s_r uses K&D's r_char approximation of the
    # estimator noise, which is exact only for homogeneous panels.  The correct
    # expectation is sigma_E^2 + s_ba^2 - s_r, which we reproduce here.
    var_ca = 45.0**2 / 12.0
    r2 = ka**2 * var_ca / (ka**2 * var_ca + s_fit2)
    r = np.sqrt(r2)
    wgt = r / np.sqrt(1 - r2)
    r_char = np.sum(wgt * r) / np.sum(wgt)
    s_r = (1 - r_char**2) / r_char**2 * 45.0**2 / (12 * len(ka))
    den = np.sum(ka**2 / s_fit2)
    sigma_e2 = np.sum(ka**2 * sa**2 / s_fit2**2) / den**2
    np.testing.assert_allclose(f.r_char, r_char, rtol=2e-2)
    assert f.s2 == pytest.approx(sigma_e2 + s_ba**2, rel=5e-2)
    assert f.s_ba2 == pytest.approx(sigma_e2 + s_ba**2 - s_r, rel=8e-2)


def test_paper_corrected_estimator_beats_uncorrected():
    train, test = synth(50_000, seed=2), synth(50_000, seed=42)
    out = kdba.predict(test, kdba.fit(train, SYNTH_MARKERS, age="age"))

    def mse(col):
        return np.mean((out[col] - test.ba_true) ** 2)

    assert mse("kdm") < mse("kdm_uncorrected")


def test_paper_equals_compat_on_complete_case():
    data = synth(1000, seed=4)
    fp = kdba.fit(data, SYNTH_MARKERS, age="age", mode="klemera2006")
    fc = kdba.fit(data, SYNTH_MARKERS, age="age", mode="bioage")
    # r_char, s_r, s2, s_ba2 and BA_E are df-invariant on complete data; final kdm differs O(1/n).
    np.testing.assert_allclose(
        [fp.r_char, fp.s_r, fp.s2, fp.s_ba2],
        [fc.r_char, fc.s_r, fc.s2, fc.s_ba2],
        rtol=1e-9,
    )
    op, oc = kdba.predict(data, fp), kdba.predict(data, fc)
    np.testing.assert_allclose(op["kdm_uncorrected"], oc["kdm_uncorrected"], rtol=1e-9)
    np.testing.assert_allclose(op["kdm"], oc["kdm"], rtol=3e-3)
    # 2020 lineage on complete data: same params (ddof=2) and BA_E as paper mode;
    # only the s2 divisor differs (n-1 vs n).
    f20 = kdba.fit(data, SYNTH_MARKERS, age="age", mode="bioage2020")
    np.testing.assert_allclose(f20.s.to_numpy(), fp.s.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(f20.r_char, fp.r_char, rtol=1e-12)
    np.testing.assert_allclose(f20.s2, fp.s2 * f20.n / (f20.n - 1), rtol=1e-12)
    np.testing.assert_allclose(
        kdba.predict(data, f20)["kdm_uncorrected"], op["kdm_uncorrected"], rtol=1e-12
    )


def test_paper_requires_complete_panel_by_default():
    data = synth(1000, seed=5)
    f = kdba.fit(data, SYNTH_MARKERS, age="age")
    probe = data.head(2).copy()
    probe.loc[probe.index[0], "x1"] = np.nan
    out = kdba.predict(probe, f)
    assert np.isnan(out["kdm"].iloc[0]) and np.isfinite(out["kdm"].iloc[1])
    assert np.isfinite(out["kdm_uncorrected"].iloc[1])


def test_paper_calibration_ignores_incomplete_rows():
    data = synth(1000, seed=6)
    extra = data.tail(1).copy()
    extra[SYNTH_MARKERS] = np.nan  # age present, all markers missing
    f0 = kdba.fit(data, SYNTH_MARKERS, age="age")
    f1 = kdba.fit(pd.concat([data, extra], ignore_index=True), SYNTH_MARKERS, age="age")
    # incomplete row enters no regression and is excluded from the s2 calibration
    assert f1.s2 == pytest.approx(f0.s2, rel=1e-12) and f1.n == f0.n
    np.testing.assert_allclose(f1.k.to_numpy(), f0.k.to_numpy(), rtol=1e-12)


def test_paper_allow_missing_drops_terms_from_both_sums():
    data = synth(2000, seed=7)
    f = kdba.fit(data, SYNTH_MARKERS, age="age", allow_missing=True)
    probe = data.head(1).copy()
    probe["x3"] = np.nan
    out = kdba.predict(probe, f)
    obs = [m for m in SYNTH_MARKERS if m != "x3"]
    num = (
        sum((probe[m].iloc[0] - f.q[m]) * f.k[m] / f.s[m] ** 2 for m in obs)
        + probe.age.iloc[0] / f.s_ba2
    )
    den = sum((f.k[m] / f.s[m]) ** 2 for m in obs) + 1.0 / f.s_ba2
    assert out["kdm"].iloc[0] == pytest.approx(num / den, rel=1e-12)


def test_paper_weights_equal_row_duplication():
    data = synth(300, seed=8)
    w = np.tile([1.0, 2.0, 3.0], 100)
    weighted = kdba.fit(data.assign(w=w), SYNTH_MARKERS, age="age", weights="w")
    dup = data.loc[data.index.repeat(w.astype(int))].reset_index(drop=True)
    duplicated = kdba.fit(dup, SYNTH_MARKERS, age="age")
    for attr in ["r_char", "s_r", "s2", "s_ba2", "age_mean"]:
        np.testing.assert_allclose(
            getattr(weighted, attr), getattr(duplicated, attr), rtol=1e-9
        )
    np.testing.assert_allclose(
        weighted.s.to_numpy(), duplicated.s.to_numpy(), rtol=1e-9
    )
    probe = synth(10, seed=9)
    np.testing.assert_allclose(
        kdba.predict(probe, weighted)["kdm"],
        kdba.predict(probe, duplicated)["kdm"],
        rtol=1e-9,
    )


# ---------------------------------------------------------------------------
# Grouping, z-score, output contract
# ---------------------------------------------------------------------------


def test_grouped_fit_dispatches_predictions_by_group():
    a, b = (
        synth(2000, seed=10).assign(sex=1),
        synth(2000, seed=11, k=(0.8, -0.4, 0.1, 0.9, 0.05)).assign(sex=2),
    )
    data = pd.concat([a, b], ignore_index=True).sample(frac=1, random_state=0)
    gfit = kdba.fit(data, SYNTH_MARKERS, age="age", groups="sex")
    out = kdba.predict(data, gfit)
    assert out.index.equals(data.index)
    for sex in (1, 2):
        sub = data[data.sex == sex]
        np.testing.assert_allclose(
            out.loc[sub.index, "kdm"],
            kdba.predict(sub, gfit.fits[sex])["kdm"],
            rtol=1e-12,
        )


def test_grouped_predict_rejects_unseen_group():
    data = synth(500, seed=12).assign(sex=1)
    gfit = kdba.fit(data, SYNTH_MARKERS, age="age", groups="sex")
    with pytest.raises(ValueError, match="group"):
        kdba.predict(data.assign(sex=3), gfit)


def test_z_score_uses_reference_age_distribution():
    data = synth(3000, seed=13)
    f = kdba.fit(data, SYNTH_MARKERS, age="age")
    out = kdba.predict(data, f)
    expected = (out["kdm"] - data.age.mean()) / data.age.std(ddof=1)
    np.testing.assert_allclose(out["kdm_z"], expected, rtol=1e-12)


def test_nan_age_gives_nan_kdm_but_finite_uncorrected():
    data = synth(1000, seed=14)
    f = kdba.fit(data, SYNTH_MARKERS, age="age")
    probe = data.head(1).copy()
    probe["age"] = np.nan
    out = kdba.predict(probe, f)
    assert np.isnan(out["kdm"].iloc[0]) and np.isnan(out["kdm_z"].iloc[0])
    assert np.isfinite(out["kdm_uncorrected"].iloc[0])


def test_predict_output_columns():
    data = synth(200, seed=15)
    out = kdba.predict(data, kdba.fit(data, SYNTH_MARKERS, age="age"))
    assert list(out.columns) == [
        "kdm",
        "kdm_advance",
        "kdm_uncorrected",
        "kdm_z",
        "kdm_n_missing",
    ]
    np.testing.assert_allclose(out["kdm_advance"], out["kdm"] - data.age, rtol=1e-12)


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------


def test_nonpositive_s_ba2_raises_in_paper_mode_and_warns_in_compat():
    data = synth(1000, seed=16)
    f = kdba.fit(data, SYNTH_MARKERS, age="age")
    # rows lying exactly on the fitted lines: BA_E == age, so s2 = 0 and s_ba2 = -s_r < 0
    probe = data.head(50).copy()
    for m in SYNTH_MARKERS:
        probe[m] = f.q[m] + f.k[m] * probe.age
    with pytest.raises(ValueError, match="s_ba2"):
        kdba.recalibrate(f, probe)
    fc = kdba.fit(data, SYNTH_MARKERS, age="age", mode="bioage")
    with pytest.warns(UserWarning, match="s_ba2"):
        rc = kdba.recalibrate(fc, probe)
    assert rc.s_ba2 < 0


def test_degenerate_inputs_raise():
    data = synth(100, seed=17)
    with pytest.raises(ValueError, match="constant"):
        kdba.fit(data.assign(x0=5.0), SYNTH_MARKERS, age="age")
    with pytest.raises(ValueError, match="duplicate"):
        kdba.fit(data, ["x0", "x0", "x1"], age="age")
    with pytest.raises(ValueError, match="rows"):
        kdba.fit(data.head(2), SYNTH_MARKERS, age="age")
    with pytest.raises(ValueError, match="column"):
        kdba.fit(data, SYNTH_MARKERS + ["nope"], age="age")
