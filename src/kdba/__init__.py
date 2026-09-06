"""Klemera-Doubal biological age estimation (see :mod:`kdba.core` for the math).

import kdba

fit = kdba.fit(ref, biomarkers, age="age", groups="gender")
out = kdba.predict(new_data, fit)
"""

from kdba.core import MODES, GroupedKDMFit, KDMFit, fit, predict, recalibrate
from kdba.errors import CalibrationError, KDMError

__version__ = "0.1.0"

__all__ = [
    "MODES",
    "CalibrationError",
    "GroupedKDMFit",
    "KDMError",
    "KDMFit",
    "__version__",
    "fit",
    "predict",
    "recalibrate",
]
