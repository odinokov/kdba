"""Exception types for :mod:`kdba`.

Both subclass :class:`ValueError`, so pre-existing ``except ValueError``
handlers keep working.
"""


class KDMError(ValueError):
    """Invalid input or configuration for a KDM computation."""


class CalibrationError(KDMError):
    """The estimated ``s_BA^2`` is not positive.

    Raised (mode ``"klemera2006"``) when the estimated noise term ``s_r``
    exceeds the variance of ``BA_E - CA``: the biomarker panel is too weakly
    age-correlated to calibrate. The R-parity modes warn instead, as the R
    code computes silently.
    """
