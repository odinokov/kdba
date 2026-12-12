"""Klemera-Doubal biological age estimation.

Implements the Klemera & Doubal (2006) estimators (doi:10.1016/j.mad.2005.10.004).
Each biomarker x_j is regressed on chronological age (CA) in a reference
population, giving intercept q_j, slope k_j and residual SD s_j.  For an
individual with biomarker values x_j and chronological age CA::

    uncorrected  BA_E  = sum_j (x_j - q_j) k_j / s_j^2  /  sum_j (k_j / s_j)^2

    corrected    BA_EC = [sum_j (x_j - q_j) k_j / s_j^2 + CA / s_BA^2]
                         / [sum_j (k_j / s_j)^2 + 1 / s_BA^2]

s_BA^2, the population variance of BA - CA, is estimated from the reference
data as ``s_BA^2 = s^2 - s_r``, where::

    s^2 = mean of centered (BA_E - CA)^2
    s_r = (1 - r_char^2) / r_char^2 * (CA_max - CA_min)^2 / (12 m)

with m biomarkers and r_char the characteristic correlation coefficient.

Three computation modes (identical structure, different conventions):

``mode="klemera2006"``
    Paper-exact.  s_j uses ddof=2 (unbiased simple-regression residual SD);
    ``r_char = sum(r_j^2/sqrt(1-r_j^2)) / sum(r_j/sqrt(1-r_j^2))`` with
    ``r_j = sqrt(R_j^2)`` (K&D's own formula); s^2 divides by n.  Rows with
    missing biomarkers get NaN unless ``allow_missing=True``, in which case
    the missing terms are dropped from BOTH sums (the precision-weighted
    estimate over observed markers).  Supports frequency weights.

``mode="bioage"``
    Bit-parity with R/kdm_calc.R of dayoonkwon/BioAge (master).
    ``s_j = sd(residuals)`` (ddof=1) and ``R^2 = 1 - deviance/null.deviance``
    via its svyglm/glm branch; ``r_char = sum(|k/s| sqrt(R^2)) / sum(|k/s|)``
    (equal to the paper formula on complete-case data); calibration BA_E is
    prorated for missing markers (numerator only, x m/m_obs); the final BA_EC
    uses the raw numerator with the FULL denominator and masks rows with >2
    missing markers.

``mode="bioage2020"``
    Bit-parity with the 2020-era kdm_calc.R (commit 08b13654), the version
    that generated the kdm0/kdm_advance0 columns shipped in the BioAge
    NHANES3/NHANES4 data (the current master algorithm does not reproduce
    them).  Per-marker lm: s_j ddof=2, R^2; ``s^2 = var(BA_E - CA)`` with
    ddof=1; plain sums, so any missing marker gives NaN; no mask.

All modes fit each biomarker regression on its pairwise-complete rows
(marker and age both present), as R's na.omit does.

Typical use::

    import kdba

    fit = kdba.fit(ref, biomarkers, age="age", groups="gender")
    out = kdba.predict(new_data, fit)
    # columns: kdm, kdm_advance, kdm_uncorrected, kdm_z, kdm_n_missing

References: Klemera & Doubal 2006 (Mech Ageing Dev 127:240-248); Levine 2013
(J Gerontol A 68:667-674, doi:10.1093/gerona/gls233); Kwon & Belsky 2021
(GeroScience 43:2795-2808, doi:10.1007/s11357-021-00480-5).
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np
import numpy.typing as npt
import pandas as pd

from kdba.errors import CalibrationError, KDMError

FloatArray = npt.NDArray[np.float64]

MODES = ("klemera2006", "bioage", "bioage2020")


@dataclass(frozen=True)
class KDMFit:
    """Trained KDM parameters for one population.

    Attributes:
        mode: Computation mode (see module docstring).
        biomarkers: Marker column names, in fitting order.
        age_col: Chronological-age column name.
        allow_missing: Whether missing markers are dropped from both sums
            (``klemera2006`` only).
        q: Intercept of each biomarker~age regression, indexed by biomarker.
        k: Slope of each regression.
        s: Residual SD of each regression.
        r2: R^2 of each regression.
        r_char: Characteristic correlation coefficient.
        s_r: Estimated sampling-noise term of BA_E.
        s2: Centered second moment of ``BA_E - CA`` on the reference data.
        s_ba2: Estimated ``s_BA^2 = s2 - s_r``.
        n: Number of reference rows that entered the s2 calibration.
        age_range: (min, max) of reference chronological age.
        age_mean: Reference chronological-age mean (defines ``kdm_z``).
        age_sd: Reference chronological-age SD (defines ``kdm_z``).
    """

    mode: str
    biomarkers: tuple[str, ...]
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
    age_range: tuple[float, float]
    age_mean: float
    age_sd: float


@dataclass(frozen=True)
class GroupedKDMFit:
    """Per-stratum KDM fits keyed by the values of ``group_col``."""

    group_col: str
    fits: dict[Hashable, KDMFit]


@overload
def fit(
    data: pd.DataFrame,
    biomarkers: Sequence[str],
    age: str = ...,
    mode: str = ...,
    weights: str | Sequence[float] | pd.Series | None = ...,
    groups: None = ...,
    allow_missing: bool = ...,
) -> KDMFit: ...
@overload
def fit(
    data: pd.DataFrame,
    biomarkers: Sequence[str],
    age: str = ...,
    mode: str = ...,
    weights: str | Sequence[float] | pd.Series | None = ...,
    *,
    groups: str,
    allow_missing: bool = ...,
) -> GroupedKDMFit: ...
def fit(
    data: pd.DataFrame,
    biomarkers: Sequence[str],
    age: str = "age",
    mode: str = "klemera2006",
    weights: str | Sequence[float] | pd.Series | None = None,
    groups: str | None = None,
    allow_missing: bool = False,
) -> KDMFit | GroupedKDMFit:
    """Fit KDM parameters on reference data.

    Args:
        data: Reference frame with age, biomarker (and optional
            weights/groups) columns.
        biomarkers: Column names of the m markers.
        age: Chronological-age column name.
        mode: ``"klemera2006"`` | ``"bioage"`` | ``"bioage2020"`` (see module
            docstring).
        weights: Optional frequency weights (column name or array-like
            aligned to ``data``), ``klemera2006`` mode only.  Fitting with
            weights w is equivalent to repeating each row w times.
        groups: Optional column name; fits each stratum separately and
            returns a :class:`GroupedKDMFit` (e.g. sex, as in Levine 2013 /
            kdm_nhanes).
        allow_missing: ``klemera2006`` only.  If True, individuals' missing
            markers are dropped from both sums of the estimators; ``s_r``
            keeps the full-panel m, so the calibration is approximate under
            heavy missingness.

    Returns:
        A :class:`KDMFit`, or a :class:`GroupedKDMFit` when ``groups`` is
        given.

    Raises:
        KDMError: On unknown mode, duplicate/missing columns, <3 usable rows
            or a constant marker/age, weights or ``allow_missing`` outside
            ``klemera2006`` mode, or invalid weights.
        CalibrationError: (``klemera2006``) when ``s_ba2 <= 0`` — the panel
            is too weakly age-correlated to calibrate.  The R-parity modes
            warn instead, as the R code computes silently.
    """
    if mode not in MODES:
        raise KDMError(f"unknown mode {mode!r}; expected one of {MODES}")
    biomarkers = list(biomarkers)
    if not biomarkers:
        raise KDMError("at least one biomarker is required")
    if len(set(biomarkers)) != len(biomarkers):
        raise KDMError("duplicate biomarker names")
    if mode != "klemera2006":
        if weights is not None:
            raise KDMError(
                f"weights are only supported in mode='klemera2006', not {mode!r}"
            )
        if allow_missing:
            raise KDMError(
                f"allow_missing is only supported in mode='klemera2006', not {mode!r}"
            )
    _require_columns(
        data,
        biomarkers
        + [age]
        + ([groups] if groups else [])
        + ([weights] if isinstance(weights, str) else []),
    )

    if weights is None:
        w = pd.Series(1.0, index=data.index)
    else:
        w = (
            data[weights]
            if isinstance(weights, str)
            else pd.Series(np.asarray(weights, float), index=data.index)
        )
        w = w.astype(float)
        if not bool((np.isfinite(w) & (w > 0)).all()):
            raise KDMError("weights must be finite and > 0")

    if groups is None:
        return _fit_single(data, biomarkers, age, mode, w, allow_missing)
    if data[groups].isna().any():
        raise KDMError(f"group column {groups!r} contains missing values")
    return GroupedKDMFit(
        groups,
        {
            key: _fit_single(
                data.iloc[rows],
                biomarkers,
                age,
                mode,
                w.take([int(row) for row in rows]),
                allow_missing,
            )
            for key, rows in data.groupby(groups).indices.items()
        },
    )


def predict(data: pd.DataFrame, fit: KDMFit | GroupedKDMFit) -> pd.DataFrame:
    """Project KDM biological age onto ``data``.

    Args:
        data: Frame with the fit's age and biomarker columns (and the group
            column for a :class:`GroupedKDMFit`).
        fit: A fit from :func:`fit`.

    Returns:
        DataFrame aligned to ``data.index`` with columns:

        - ``kdm``: corrected estimator BA_EC (years);
        - ``kdm_advance``: ``kdm`` minus chronological age;
        - ``kdm_uncorrected``: biomarker-only estimator BA_E (mode's
          convention: prorated for missing markers in ``"bioage"``);
        - ``kdm_z``: ``(kdm - mean ref CA) / SD ref CA`` of the fitting
          stratum;
        - ``kdm_n_missing``: count of missing biomarkers in the row.

        Rows get NaN ``kdm`` when age is missing, and per the mode's
        missing-marker policy (``klemera2006``: any missing unless
        ``allow_missing``; ``bioage``: >2 missing; ``bioage2020``: any
        missing).

    Raises:
        KDMError: On missing columns, or a group value absent from the fit.
    """
    if isinstance(fit, GroupedKDMFit):
        _validate_groups(data, fit, require_all=False)
        parts = []
        positions = []
        for key, rows in data.groupby(fit.group_col).indices.items():
            positions.append(rows)
            parts.append(_predict_single(data.iloc[rows], fit.fits[key]))
        if not parts:
            return pd.DataFrame(
                columns=[
                    "kdm",
                    "kdm_advance",
                    "kdm_uncorrected",
                    "kdm_z",
                    "kdm_n_missing",
                ],
                index=data.index,
            )
        # Group positions, rather than index labels, restore the original row
        # order. Index labels need not be unique.
        order = np.argsort(np.concatenate(positions))
        out = pd.concat(parts, ignore_index=True).iloc[order]
        out.index = data.index
        return out
    return _predict_single(data, fit)


@overload
def recalibrate(fit: KDMFit, data: pd.DataFrame) -> KDMFit: ...
@overload
def recalibrate(fit: GroupedKDMFit, data: pd.DataFrame) -> GroupedKDMFit: ...
def recalibrate(
    fit: KDMFit | GroupedKDMFit, data: pd.DataFrame
) -> KDMFit | GroupedKDMFit:
    """Return a copy of ``fit`` with ``s2``/``s_ba2``/``n`` recomputed on ``data``.

    ``s_ba2 = s2(data) - s_r(fit)``: re-estimates the BA variance on a new
    population while keeping the trained regressions.  With ``mode="bioage"``
    this reproduces R's ``kdm_calc(fit=..., s_ba2=NULL)`` behavior.

    Grouped recalibration requires every fitted group and no unknown or
    missing group values.

    Raises:
        KDMError: On missing/invalid group values or insufficient usable rows.
        CalibrationError: (``klemera2006``) when the recomputed
            ``s_ba2 <= 0``; the R-parity modes warn instead.
    """
    if isinstance(fit, GroupedKDMFit):
        _validate_groups(data, fit, require_all=True)
        groups = data.groupby(fit.group_col).indices
        return GroupedKDMFit(
            fit.group_col,
            {
                key: recalibrate(f, data.iloc[groups[key]])
                for key, f in fit.fits.items()
            },
        )
    return _calibrate(fit, data, np.ones(len(data)))


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------


def _require_columns(data: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KDMError(f"column(s) not in data: {missing}")


def _validate_groups(
    data: pd.DataFrame, fit: GroupedKDMFit, *, require_all: bool
) -> None:
    """Validate group values before dispatching to stratum-specific fits."""
    _require_columns(data, [fit.group_col])
    values = data[fit.group_col]
    if values.isna().any():
        raise KDMError(f"group column {fit.group_col!r} contains missing values")
    observed = set(values.unique())
    unseen = observed - set(fit.fits)
    if unseen:
        raise KDMError(
            f"unknown group(s) {sorted(unseen, key=repr)!r}: "
            f"fit has {sorted(fit.fits, key=repr)!r}"
        )
    if require_all and (absent := set(fit.fits) - observed):
        raise KDMError(
            f"recalibration data is missing group(s) {sorted(absent, key=repr)!r}"
        )


def _wmean(x: FloatArray, w: FloatArray) -> float:
    return float(np.sum(w * x) / np.sum(w))


def _calibrate(fit: KDMFit, data: pd.DataFrame, w: FloatArray) -> KDMFit:
    """Recompute s2/s_ba2/n on ``data`` with ``fit``'s regressions (frequency weights ``w``)."""
    a = data[fit.age_col].to_numpy(float)
    C, obs_den = _contributions(data, fit)
    ba_e = _ba_e(fit.mode, fit.allow_missing, C, obs_den, _full_den(fit))
    s2, n = _s2(fit.mode, ba_e - a, w)
    s_ba2 = _check_s_ba2(fit.mode, s2 - fit.s_r)
    return dataclasses.replace(fit, s2=s2, s_ba2=s_ba2, n=n)


def _fit_single(
    data: pd.DataFrame,
    biomarkers: list[str],
    age: str,
    mode: str,
    w: pd.Series,
    allow_missing: bool,
) -> KDMFit:
    a = data[age].to_numpy(float)
    wv = w.to_numpy(float)
    fin = np.isfinite(a)
    s_ddof = 1 if mode == "bioage" else 2

    n_bm = len(biomarkers)
    q = np.empty(n_bm)
    k = np.empty(n_bm)
    s = np.empty(n_bm)
    r2 = np.empty(n_bm)
    for j, m in enumerate(biomarkers):
        x = data[m].to_numpy(float)
        use = fin & np.isfinite(x)
        if use.sum() < 3:
            raise KDMError(
                f"{m!r}: needs at least 3 rows with marker and age, got {use.sum()}"
            )
        aj, xj, wj = a[use], x[use], wv[use]
        am, xm = _wmean(aj, wj), _wmean(xj, wj)
        sxx = np.sum(wj * (aj - am) ** 2)
        sst = np.sum(wj * (xj - xm) ** 2)
        if sxx == 0:
            raise KDMError(f"age is constant on the rows where {m!r} is observed")
        if sst == 0:
            raise KDMError(f"{m!r} is constant")
        k[j] = np.sum(wj * (aj - am) * (xj - xm)) / sxx
        q[j] = xm - k[j] * am
        sse = np.sum(wj * (xj - (q[j] + k[j] * aj)) ** 2)
        r2[j] = max(1.0 - sse / sst, 0.0)
        s[j] = np.sqrt(sse / (np.sum(wj) - s_ddof))
        if s[j] == 0:
            raise KDMError(
                f"{m!r}: zero residual SD (marker is an exact function of age)"
            )

    r = np.sqrt(r2)
    if mode == "klemera2006":
        wgt = r / np.sqrt(1.0 - np.clip(r2, None, 1.0 - 1e-12))
    else:
        wgt = np.abs(k / s)
    r_char = float(np.sum(wgt * r) / np.sum(wgt))

    a_fin = a[fin]
    wv_fin = wv[fin]
    age_range = (float(a_fin.min()), float(a_fin.max()))
    s_r = ((1.0 - r_char**2) / r_char**2) * (
        (age_range[1] - age_range[0]) ** 2 / (12.0 * n_bm)
    )
    mu_age = _wmean(a_fin, wv_fin)
    age_sd = float(
        np.sqrt(np.sum(wv_fin * (a_fin - mu_age) ** 2) / (np.sum(wv_fin) - 1))
    )

    # uncalibrated by construction; _calibrate fills s2/s_ba2/n
    fit0 = KDMFit(
        mode=mode,
        biomarkers=tuple(biomarkers),
        age_col=age,
        allow_missing=allow_missing,
        q=pd.Series(q, biomarkers),
        k=pd.Series(k, biomarkers),
        s=pd.Series(s, biomarkers),
        r2=pd.Series(r2, biomarkers),
        r_char=r_char,
        s_r=float(s_r),
        s2=np.nan,
        s_ba2=np.nan,
        n=0,
        age_range=age_range,
        age_mean=mu_age,
        age_sd=age_sd,
    )
    return _calibrate(fit0, data, wv)


def _contributions(data: pd.DataFrame, fit: KDMFit) -> tuple[FloatArray, FloatArray]:
    """Per-row, per-marker terms (x-q)*k/s^2 and observed-marker denominators (k/s)^2."""
    _require_columns(data, [*fit.biomarkers, fit.age_col])
    X = data[list(fit.biomarkers)].to_numpy(float)
    q, k, s = (v.to_numpy() for v in (fit.q, fit.k, fit.s))
    with np.errstate(invalid="ignore"):
        # R's NA_real_ is a signaling NaN; pyreadr-loaded .rda data keeps those
        # bits, so plain arithmetic would emit RuntimeWarnings (values unchanged)
        C = (X - q) * (k / s**2)
    obs_den = np.where(np.isnan(C), 0.0, (k / s) ** 2).sum(axis=1)
    return C, obs_den


def _full_den(fit: KDMFit) -> float:
    return float(np.sum((fit.k.to_numpy() / fit.s.to_numpy()) ** 2))


def _ba_e(
    mode: str, allow_missing: bool, C: FloatArray, obs_den: FloatArray, full_den: float
) -> FloatArray:
    """BA_E under the mode's missing-marker policy (see module docstring).

    Single source for both the s^2 calibration and the kdm_uncorrected output,
    mirroring R's one ``BA_e`` feeding both.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        if mode == "bioage":  # prorated: raw/full_den * m/m_obs
            m = C.shape[1]
            m_obs = m - np.isnan(C).sum(axis=1)
            return np.asarray(
                (np.nansum(C, axis=1) / full_den) / m_obs * m, dtype=np.float64
            )
        if mode == "klemera2006" and allow_missing:
            ba_e = np.nansum(C, axis=1) / obs_den
            ba_e[obs_den == 0] = np.nan
            return np.asarray(ba_e, dtype=np.float64)
        return np.asarray(
            C.sum(axis=1) / full_den, dtype=np.float64
        )  # any missing -> NaN


def _s2(mode: str, ba_ca: FloatArray, w: FloatArray) -> tuple[float, int]:
    valid = np.isfinite(ba_ca)
    required = 2 if mode == "bioage2020" else 1
    if valid.sum() < required:
        raise KDMError(
            f"calibration needs at least {required} usable row(s), got {valid.sum()}"
        )
    d, wv = ba_ca[valid], w[valid]
    mu = _wmean(d, wv)
    if mode == "bioage2020":  # R: sd(BA_CA)^2, ddof=1
        s2 = np.sum((d - mu) ** 2) / (valid.sum() - 1)
    else:  # centered mean of squares, /n (paper Eq.; R master: mean((BA_CA - mean)^2))
        s2 = np.sum(wv * (d - mu) ** 2) / np.sum(wv)
    return float(s2), int(valid.sum())


def _check_s_ba2(mode: str, s_ba2: float) -> float:
    if s_ba2 <= 0:
        msg = (
            f"s_ba2 = {s_ba2:.6g} <= 0: estimated noise (s_r) exceeds the variance of "
            f"BA_E - CA; the biomarker panel is too weakly age-correlated to calibrate"
        )
        if mode == "klemera2006":
            raise CalibrationError(msg)
        warnings.warn(msg)
    return float(s_ba2)


def _predict_single(data: pd.DataFrame, fit: KDMFit) -> pd.DataFrame:
    a = data[fit.age_col].to_numpy(float)
    C, obs_den = _contributions(data, fit)
    n_miss = np.isnan(C).sum(axis=1)
    full_den = _full_den(fit)
    w0 = 1.0 / fit.s_ba2

    with np.errstate(invalid="ignore", divide="ignore"):
        if fit.mode == "bioage":
            kdm = (np.nansum(C, axis=1) + a * w0) / (full_den + w0)
            kdm[n_miss > 2] = np.nan
        elif fit.mode == "klemera2006" and fit.allow_missing:
            kdm = (np.nansum(C, axis=1) + a * w0) / (obs_den + w0)
            kdm[obs_den == 0] = np.nan
        else:  # klemera2006 strict and bioage2020: plain sums, any missing -> NaN
            kdm = (C.sum(axis=1) + a * w0) / (full_den + w0)
    uncorrected = _ba_e(fit.mode, fit.allow_missing, C, obs_den, full_den)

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
