"""Shared test constants.

BIOMARKERS is the Levine-2013 NHANES panel the R golden fixtures are keyed to,
in the exact order validation/make_golden.R writes them.
"""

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
