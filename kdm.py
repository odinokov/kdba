"""Klemera-Doubal biological age estimation.

Implements the Klemera & Doubal (2006) estimators (doi:10.1016/j.mad.2005.10.004).
Each biomarker x_j is regressed on chronological age (CA) in a reference
population, giving intercept q_j, slope k_j and residual SD s_j.  For an
individual with biomarker values x_j and chronological age CA:

  uncorrected  BA_E  = sum_j (x_j - q_j) k_j / s_j^2  /  sum_j (k_j / s_j)^2

  corrected    BA_EC = [sum_j (x_j - q_j) k_j / s_j^2 + CA / s_BA^2]
                       / [sum_j (k_j / s_j)^2 + 1 / s_BA^2]

s_BA^2, the population variance of BA - CA, is estimated from the reference
data as   s_BA^2 = s^2 - s_r,   where

  s^2 = mean of centered (BA_E - CA)^2
  s_r = (1 - r_char^2) / r_char^2 * (CA_max - CA_min)^2 / (12 m)

with m biomarkers and r_char the characteristic correlation coefficient.

Three computation modes (identical structure, different conventions):

  mode="klemera2006"  Paper-exact.  s_j uses ddof=2 (unbiased simple-regression
      residual SD); r_char = sum(r_j^2/sqrt(1-r_j^2)) / sum(r_j/sqrt(1-r_j^2))
      with r_j = sqrt(R_j^2) (K&D's own formula); s^2 divides by n.  Rows with
      missing biomarkers get NaN unless allow_missing=True, in which case the
      missing terms are dropped from BOTH sums (the precision-weighted estimate
      over observed markers).  Supports frequency weights.

  mode="bioage"  Bit-parity with R/kdm_calc.R of dayoonkwon/BioAge (master).
      s_j = sd(residuals) (ddof=1) and R^2 = 1 - deviance/null.deviance via its
      svyglm/glm branch; r_char = sum(|k/s| sqrt(R^2)) / sum(|k/s|) (equal to the
      paper formula on complete-case data); calibration BA_E is prorated for
      missing markers (numerator only, x m/m_obs); the final BA_EC uses the raw
      numerator with the FULL denominator and masks rows with >2 missing markers.

  mode="bioage2020"  Bit-parity with the 2020-era kdm_calc.R (commit 08b13654),
      the version that generated the kdm0/kdm_advance0 columns shipped in the
      BioAge NHANES3/NHANES4 data (the current master algorithm does not
      reproduce them).  Per-marker lm: s_j ddof=2, R^2; s^2 = var(BA_E - CA)
      with ddof=1; plain sums, so any missing marker gives NaN; no mask.

All modes fit each biomarker regression on its pairwise-complete rows
(marker and age both present), as R's na.omit does.

Typical use:

    fit = kdm.fit(ref, biomarkers, age="age", groups="gender")
    out = kdm.predict(new_data, fit)
    # columns: kdm, kdm_advance, kdm_uncorrected, kdm_z, kdm_n_missing

References: Klemera & Doubal 2006 (Mech Ageing Dev 127:240-248); Levine 2013
(J Gerontol A 68:667-674, doi:10.1093/gerona/gls233); Kwon & Belsky 2021
(GeroScience 43:2795-2808, doi:10.1007/s11357-021-00480-5).
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

MODES = ("klemera2006", "bioage", "bioage2020")


@dataclass(frozen=True)
class KDMFit:
    """Trained KDM parameters for one population (see module docstring).

    q, k, s, r2 are pd.Series indexed by biomarker: intercept, slope, residual
    SD and R^2 of each biomarker~age regression.  n is the number of reference
    rows that entered the s^2 calibration.  age_mean/age_sd (of the reference
    CA distribution) define the kdm_z output.
    """

    mode: str
    biomarkers: tuple
    age_col: str
    allow_missing: bool
    q: pd.Series
    k: pd.Series
    s: pd.Series
    r2: pd.Series
    r_char: float
    s_r: float
    s2: float
    s_ba2: float
    n: int
    age_range: tuple
    age_mean: float
    age_sd: float


@dataclass(frozen=True)
class GroupedKDMFit:
    """Per-stratum KDM fits keyed by the values of `group_col`."""

    group_col: str
    fits: dict


def fit(
    data,
    biomarkers,
    age="age",
    mode="klemera2006",
    weights=None,
    groups=None,
    allow_missing=False,
):
    """Fit KDM parameters on reference data.

    Parameters
    ----------
    data : DataFrame with age, biomarker (and optional weights/groups) columns.
    biomarkers : list of column names (the m markers).
    age : chronological age column name.
    mode : "klemera2006" | "bioage" | "bioage2020" (see module docstring).
    weights : optional frequency weights (column name or array-like aligned to
        data), klemera2006 mode only.  Fitting with weights w is equivalent to
        repeating each row w times.
    groups : optional column name; fits each stratum separately and returns a
        GroupedKDMFit (e.g. sex, as in Levine 2013 / kdm_nhanes).
    allow_missing : klemera2006 only.  If True, individuals' missing markers
        are dropped from both sums of the estimators; s_r keeps the full-panel
        m, so the calibration is approximate under heavy missingness.

    Raises ValueError on: unknown mode, duplicate/missing columns, <3 usable
    rows or a constant marker/age, weights or allow_missing outside
    klemera2006 mode, invalid weights, and (klemera2006) s_ba2 <= 0, which
    means the panel is too weakly age-correlated to calibrate (other modes
    warn, as the R code computes silently).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    biomarkers = list(biomarkers)
    if len(set(biomarkers)) != len(biomarkers):
        raise ValueError("duplicate biomarker names")
    if mode != "klemera2006":
        if weights is not None:
            raise ValueError(
                f"weights are only supported in mode='klemera2006', not {mode!r}"
            )
        if allow_missing:
            raise ValueError(
                f"allow_missing is only supported in mode='klemera2006', not {mode!r}"
            )
    needed = (
        biomarkers
        + [age]
        + ([groups] if groups else [])
        + ([weights] if isinstance(weights, str) else [])
    )
    missing = [c for c in needed if c not in data.columns]
    if missing:
        raise ValueError(f"column(s) not in data: {missing}")

    if weights is None:
        w = pd.Series(1.0, index=data.index)
    else:
        w = (
            data[weights]
            if isinstance(weights, str)
            else pd.Series(np.asarray(weights, float), index=data.index)
        )
        w = w.astype(float)
        if not (np.isfinite(w) & (w > 0)).all():
            raise ValueError("weights must be finite and > 0")

    if groups is None:
        return _fit_single(data, biomarkers, age, mode, w, allow_missing)
    return GroupedKDMFit(
        groups,
        {
            key: _fit_single(
                sub, biomarkers, age, mode, w.loc[sub.index], allow_missing
            )
            for key, sub in data.groupby(groups)
        },
    )


def predict(data, fit):
    """Project KDM biological age onto `data` using a (Grouped)KDMFit.

    Returns a DataFrame aligned to data.index with columns:
      kdm            corrected estimator BA_EC (years)
      kdm_advance    kdm - chronological age
      kdm_uncorrected  biomarker-only estimator BA_E (mode's convention:
                       prorated for missing markers in "bioage")
      kdm_z          (kdm - mean ref CA) / SD ref CA of the fitting stratum
      kdm_n_missing  count of missing biomarkers in the row

    Rows get NaN kdm when age is missing, and per the mode's missing-marker
    policy (klemera2006: any missing unless allow_missing; bioage: >2 missing;
    bioage2020: any missing).
    """
    if isinstance(fit, GroupedKDMFit):
        if fit.group_col not in data.columns:
            raise ValueError(f"column(s) not in data: ['{fit.group_col}']")
        unseen = set(data[fit.group_col].dropna().unique()) - set(fit.fits)
        if unseen:
            raise ValueError(
                f"unknown group(s) {sorted(unseen)!r}: fit has {sorted(fit.fits)!r}"
            )
        parts = [
            _predict_single(sub, fit.fits[key])
            for key, sub in data.groupby(fit.group_col)
        ]
        return pd.concat(parts).loc[data.index]
    return _predict_single(data, fit)


def recalibrate(fit, data):
    """Return a copy of `fit` with s2/s_ba2/n recomputed on `data`.

    s_ba2 = s2(data) - s_r(fit): re-estimates the BA variance on a new
    population while keeping the trained regressions.  With mode="bioage" this
    reproduces R's kdm_calc(fit=..., s_ba2=NULL) behavior.
    """
    if isinstance(fit, GroupedKDMFit):
        return GroupedKDMFit(
            fit.group_col,
            {
                key: recalibrate(f, data[data[fit.group_col] == key])
                for key, f in fit.fits.items()
            },
        )
    a = data[fit.age_col].to_numpy(float)
    C, obs_den = _contributions(data, fit)
    ba_e = _calibration_ba_e(fit.mode, fit.allow_missing, C, obs_den, _full_den(fit))
    w = np.ones(len(a))
    s2, n = _s2(fit.mode, ba_e - a, w)
    s_ba2 = _check_s_ba2(fit.mode, s2 - fit.s_r)
    return dataclasses.replace(fit, s2=s2, s_ba2=s_ba2, n=n)


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------


def _wmean(x, w):
    return np.sum(w * x) / np.sum(w)


def _fit_single(data, biomarkers, age, mode, w, allow_missing):
    a = data[age].to_numpy(float)
    wv = w.to_numpy(float)
    s_ddof = 1 if mode == "bioage" else 2

    q, k, s, r2 = (np.empty(len(biomarkers)) for _ in range(4))
    for j, m in enumerate(biomarkers):
        x = data[m].to_numpy(float)
        use = np.isfinite(a) & np.isfinite(x)
        if use.sum() < 3:
            raise ValueError(
                f"{m!r}: needs at least 3 rows with marker and age, got {use.sum()}"
            )
        aj, xj, wj = a[use], x[use], wv[use]
        am, xm = _wmean(aj, wj), _wmean(xj, wj)
        sxx = np.sum(wj * (aj - am) ** 2)
        sst = np.sum(wj * (xj - xm) ** 2)
        if sxx == 0:
            raise ValueError(f"age is constant on the rows where {m!r} is observed")
        if sst == 0:
            raise ValueError(f"{m!r} is constant")
        k[j] = np.sum(wj * (aj - am) * (xj - xm)) / sxx
        q[j] = xm - k[j] * am
        sse = np.sum(wj * (xj - (q[j] + k[j] * aj)) ** 2)
        r2[j] = max(1.0 - sse / sst, 0.0)
        s[j] = np.sqrt(sse / (np.sum(wj) - s_ddof))
        if s[j] == 0:
            raise ValueError(
                f"{m!r}: zero residual SD (marker is an exact function of age)"
            )

    r = np.sqrt(r2)
    if mode == "klemera2006":
        wgt = r / np.sqrt(1.0 - np.clip(r2, None, 1.0 - 1e-12))
    else:
        wgt = np.abs(k / s)
    r_char = np.sum(wgt * r) / np.sum(wgt)

    a_fin = a[np.isfinite(a)]
    age_range = (float(a_fin.min()), float(a_fin.max()))
    m_count = len(biomarkers)
    s_r = ((1.0 - r_char**2) / r_char**2) * (
        (age_range[1] - age_range[0]) ** 2 / (12.0 * m_count)
    )

    params = (
        pd.Series(q, biomarkers),
        pd.Series(k, biomarkers),
        pd.Series(s, biomarkers),
        pd.Series(r2, biomarkers),
    )
    fit0 = KDMFit(
        mode,
        tuple(biomarkers),
        age,
        allow_missing,
        *params,
        r_char=float(r_char),
        s_r=float(s_r),
        s2=np.nan,
        s_ba2=np.nan,
        n=0,
        age_range=age_range,
        age_mean=float(_wmean(a_fin, wv[np.isfinite(a)])),
        age_sd=float(
            np.sqrt(
                np.sum(
                    wv[np.isfinite(a)]
                    * (a_fin - _wmean(a_fin, wv[np.isfinite(a)])) ** 2
                )
                / (np.sum(wv[np.isfinite(a)]) - 1)
            )
        ),
    )

    C, obs_den = _contributions(data, fit0)
    ba_e = _calibration_ba_e(mode, allow_missing, C, obs_den, _full_den(fit0))
    s2, n = _s2(mode, ba_e - a, wv)
    s_ba2 = _check_s_ba2(mode, s2 - s_r)
    return dataclasses.replace(fit0, s2=s2, s_ba2=s_ba2, n=n)


def _contributions(data, fit):
    """Per-row, per-marker terms (x-q)*k/s^2 and observed-marker denominators (k/s)^2."""
    missing = [c for c in fit.biomarkers if c not in data.columns] + (
        [fit.age_col] if fit.age_col not in data.columns else []
    )
    if missing:
        raise ValueError(f"column(s) not in data: {missing}")
    X = data[list(fit.biomarkers)].to_numpy(float)
    q, k, s = (v.to_numpy() for v in (fit.q, fit.k, fit.s))
    C = (X - q) * (k / s**2)
    with np.errstate(invalid="ignore"):
        obs_den = np.where(np.isnan(C), 0.0, (k / s) ** 2).sum(axis=1)
    return C, obs_den


def _full_den(fit):
    return float(np.sum((fit.k.to_numpy() / fit.s.to_numpy()) ** 2))


def _calibration_ba_e(mode, allow_missing, C, obs_den, full_den):
    """BA_E used for the s^2 calibration (mode conventions differ, see module docstring)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "bioage":  # prorated: raw/full_den * m/m_obs
            m = C.shape[1]
            m_obs = m - np.isnan(C).sum(axis=1)
            return (np.nansum(C, axis=1) / full_den) / m_obs * m
        if mode == "klemera2006" and allow_missing:
            ba_e = np.nansum(C, axis=1) / obs_den
            ba_e[obs_den == 0] = np.nan
            return ba_e
        return C.sum(axis=1) / full_den  # plain sums: any missing -> NaN


def _s2(mode, ba_ca, w):
    valid = np.isfinite(ba_ca)
    d, wv = ba_ca[valid], w[valid]
    mu = _wmean(d, wv)
    if mode == "bioage2020":  # R: sd(BA_CA)^2, ddof=1
        s2 = np.sum((d - mu) ** 2) / (valid.sum() - 1)
    else:  # centered mean of squares, /n (paper Eq.; R master: mean((BA_CA - mean)^2))
        s2 = np.sum(wv * (d - mu) ** 2) / np.sum(wv)
    return float(s2), int(valid.sum())


def _check_s_ba2(mode, s_ba2):
    if s_ba2 <= 0:
        msg = (
            f"s_ba2 = {s_ba2:.6g} <= 0: estimated noise (s_r) exceeds the variance of "
            f"BA_E - CA; the biomarker panel is too weakly age-correlated to calibrate"
        )
        if mode == "klemera2006":
            raise ValueError(msg)
        warnings.warn(msg)
    return float(s_ba2)


def _predict_single(data, fit):
    a = data[fit.age_col].to_numpy(float)
    C, obs_den = _contributions(data, fit)
    n_miss = np.isnan(C).sum(axis=1)
    full_den = _full_den(fit)
    w0 = 1.0 / fit.s_ba2

    with np.errstate(invalid="ignore", divide="ignore"):
        if fit.mode == "bioage":
            num = np.nansum(C, axis=1)
            kdm = (num + a * w0) / (full_den + w0)
            kdm[n_miss > 2] = np.nan
            m = len(fit.biomarkers)
            uncorrected = (num / full_den) / (m - n_miss) * m
        elif fit.mode == "klemera2006" and fit.allow_missing:
            num = np.nansum(C, axis=1)
            kdm = (num + a * w0) / (obs_den + w0)
            kdm[obs_den == 0] = np.nan
            uncorrected = np.where(obs_den > 0, num / obs_den, np.nan)
        else:  # klemera2006 strict and bioage2020: plain sums, any missing -> NaN
            num = C.sum(axis=1)
            kdm = (num + a * w0) / (full_den + w0)
            uncorrected = num / full_den

    return pd.DataFrame(
        {
            "kdm": kdm,
            "kdm_advance": kdm - a,
            "kdm_uncorrected": uncorrected,
            "kdm_z": (kdm - fit.age_mean) / fit.age_sd,
            "kdm_n_missing": n_miss,
        },
        index=data.index,
    )
