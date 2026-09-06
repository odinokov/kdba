# Golden-data generator for validating the Python KDM port against BioAge.
#
# Two upstream lineages are vendored, both unmodified:
#   kdm_calc.R      - current master (svyglm/glm branch: s = sd(residuals) [n-1],
#                     r = 1 - deviance/null.deviance, missing-marker proration,
#                     >2-missing mask).  Python mode="bioage".
#   kdm_calc_2020.R - commit 08b13654, the version installed when the shipped
#                     kdm0/kdm_advance0 columns were generated (per-marker lm:
#                     s = summary()$sigma [n-2], r = r.squared, plain sums so any
#                     missing marker -> NA, s2 = var(BA_E - CA) [n-1], no mask).
#                     Python mode="bioage2020".
#
# Gate: the 2020 lineage must reproduce the shipped NHANES kdm0/kdm_advance0
# exactly (data-raw/nhanes_all.R L944-970 recipe); hard-fails otherwise.
# The current-master lineage does NOT reproduce kdm0 (max diff ~3y) - that is
# upstream drift, established empirically; its goldens are generated fresh here.
#
# Outputs:
#   validation/fixtures/  (committed)  small deterministic fixtures for pytest
#   validation/out/       (gitignored) full-NHANES goldens for validate.py
#   data/*_bridge.csv.gz  (gitignored) NHANES columns for Python without an .rda reader
#
# Run from the repo root:  Rscript validation/make_golden.R

library(dplyr)

source("validation/kdm_calc.R")
env2020 <- new.env()
sys.source("validation/kdm_calc_2020.R", envir = env2020)
kdm_calc_2020 <- get("kdm_calc", envir = env2020)

load("data/NHANES3.rda")
load("data/NHANES4.rda")

biomarkers <- c("fev", "sbp", "totchol", "hba1c", "albumin", "creat", "lncrp", "alp", "bun")

num17 <- function(df) {
  df[] <- lapply(df, function(x) if (is.numeric(x)) ifelse(is.na(x), "NA", sprintf("%.17g", x)) else x)
  df
}
export <- function(df, path) write.csv(num17(as.data.frame(df)), path, row.names = FALSE, quote = FALSE)

params_frame <- function(fit) {
  a <- fit$lm_age
  if ("bm" %in% names(a)) data.frame(bm = a$bm, q = a$q, k = a$k, s = a$s, r = a$r)
  else data.frame(bm = rownames(a), q = a$B_intercept, k = a$B_age, s = a$RMSE, r = a$r_squared)
}
scalars_frame <- function(fit, dat) {
  a <- fit$lm_age
  ks <- abs(if ("k" %in% names(a)) a$k / a$s else a$B_age / a$RMSE)
  r <- if ("r" %in% names(a)) a$r else a$r_squared
  data.frame(
    rchar = sum(ks * sqrt(r)) / sum(ks), s_r = fit$s_r, s2 = fit$s2, s_ba2 = fit$s_ba2,
    nobs = fit$nobs, age_min = min(dat$age, na.rm = TRUE), age_max = max(dat$age, na.rm = TRUE)
  )
}
out_frame <- function(res) bind_rows(lapply(res, function(x) x$data))[, c("sampleID", "kdm", "kdm_advance")]

run_recipe <- function(calc) {
  tr_dat <- list(f = NHANES3 %>% filter(gender == 2 & age >= 30 & age <= 75 & pregnant == 0),
                 m = NHANES3 %>% filter(gender == 1 & age >= 30 & age <= 75 & pregnant == 0))
  tr <- lapply(tr_dat, calc, biomarkers = biomarkers, fit = NULL, s_ba2 = NULL)
  te <- list(f = calc(NHANES4 %>% filter(gender == 2), biomarkers, fit = tr$f$fit, s_ba2 = tr$f$fit$s_ba2),
             m = calc(NHANES4 %>% filter(gender == 1), biomarkers, fit = tr$m$fit, s_ba2 = tr$m$fit$s_ba2))
  list(tr_dat = tr_dat, tr = tr, te = te)
}

# --- Gate: 2020 lineage reproduces the shipped kdm0 columns ------------------
r2020 <- run_recipe(kdm_calc_2020)
gate <- function(got, shipped, lab) {
  cmp <- inner_join(got, shipped[, c("sampleID", "kdm0", "kdm_advance0")], by = "sampleID")
  d <- max(abs(cmp$kdm - cmp$kdm0), na.rm = TRUE)
  nm <- sum(is.na(cmp$kdm) != is.na(cmp$kdm0))
  cat(sprintf("%s: n=%d max|kdm-kdm0|=%.3e NA-mismatch=%d\n", lab, nrow(cmp), d, nm))
  stopifnot(d < 1e-8, nm == 0)
}
gate(out_frame(r2020$tr), NHANES3, "kdm0 gate NHANES3 (2020 lineage)")
gate(out_frame(r2020$te), NHANES4, "kdm0 gate NHANES4 (2020 lineage)")

# --- Full-NHANES goldens for validate.py -------------------------------------
rmast <- run_recipe(kdm_calc)
for (g in c("f", "m")) {
  export(params_frame(rmast$tr[[g]]$fit), sprintf("validation/out/nhanes_params_%s.csv", g))
  export(scalars_frame(rmast$tr[[g]]$fit, rmast$tr_dat[[g]]), sprintf("validation/out/nhanes_scalars_%s.csv", g))
}
export(out_frame(rmast$tr), "validation/out/nhanes3_kdm_master.csv")
export(out_frame(rmast$te), "validation/out/nhanes4_kdm_master.csv")

bridge_cols <- c("sampleID", "gender", "age", "pregnant", biomarkers, "kdm0", "kdm_advance0")
write.csv(NHANES3[, bridge_cols], gzfile("data/nhanes3_bridge.csv.gz"), row.names = FALSE)
write.csv(NHANES4[, bridge_cols], gzfile("data/nhanes4_bridge.csv.gz"), row.names = FALSE)

# --- Committed pytest fixtures (both lineages, same deterministic subsets) ---
fx_tr_dat <- lapply(list(f = 2, m = 1), function(g)
  NHANES3 %>% filter(gender == g & age >= 30 & age <= 75 & pregnant == 0) %>% arrange(sampleID) %>% slice(1:400))
fx_te_dat <- lapply(list(f = 2, m = 1), function(g)
  NHANES4 %>% filter(gender == g) %>% arrange(sampleID) %>% slice(1:400))

keep <- c("sampleID", "gender", "age", biomarkers)
export(bind_rows(fx_tr_dat$f[, keep], fx_tr_dat$m[, keep]), "validation/fixtures/fixture_train.csv")
export(bind_rows(fx_te_dat$f[, keep], fx_te_dat$m[, keep]), "validation/fixtures/fixture_test.csv")

for (lineage in c("master", "v2020")) {
  calc <- if (lineage == "master") kdm_calc else kdm_calc_2020
  tag <- if (lineage == "master") "" else "_2020"
  fx_tr <- lapply(fx_tr_dat, calc, biomarkers = biomarkers, fit = NULL, s_ba2 = NULL)
  fx_te <- list(f = calc(fx_te_dat$f, biomarkers, fit = fx_tr$f$fit, s_ba2 = fx_tr$f$fit$s_ba2),
                m = calc(fx_te_dat$m, biomarkers, fit = fx_tr$m$fit, s_ba2 = fx_tr$m$fit$s_ba2))
  export(bind_rows(cbind(gender = 2, params_frame(fx_tr$f$fit)), cbind(gender = 1, params_frame(fx_tr$m$fit))),
         sprintf("validation/fixtures/fixture_params%s.csv", tag))
  sc <- bind_rows(cbind(gender = 2, scalars_frame(fx_tr$f$fit, fx_tr_dat$f)),
                  cbind(gender = 1, scalars_frame(fx_tr$m$fit, fx_tr_dat$m)))
  if (lineage == "master") {
    # BioAge quirk: fit reused with s_ba2=NULL -> s_ba2 = s2(new data) - s_r(train)
    fx_qk <- list(f = calc(fx_te_dat$f, biomarkers, fit = fx_tr$f$fit, s_ba2 = NULL),
                  m = calc(fx_te_dat$m, biomarkers, fit = fx_tr$m$fit, s_ba2 = NULL))
    sc$s_ba2_quirk <- c(fx_qk$f$fit$s_ba2, fx_qk$m$fit$s_ba2)
    export(out_frame(fx_qk), "validation/fixtures/fixture_test_out_quirk.csv")
  }
  export(sc, sprintf("validation/fixtures/fixture_scalars%s.csv", tag))
  export(out_frame(fx_tr), sprintf("validation/fixtures/fixture_train_out%s.csv", tag))
  export(out_frame(fx_te), sprintf("validation/fixtures/fixture_test_out%s.csv", tag))
}

nmiss <- rowSums(is.na(bind_rows(fx_te_dat)[, biomarkers]))
cat("fixture_test rows with missing markers:", sum(nmiss > 0), " (>2:", sum(nmiss > 2), ")\n")
cat("GOLDEN_OK\n")
