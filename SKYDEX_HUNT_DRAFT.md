---
title: "Zero-Overlap 335-Galaxy Southern TESS S90-S111 Kilonova Blind Detector Null, Stratified 24-Cube SPOC-PRF Conditional Benchmark, and 200-s Early Concave Rise of SN 2026aaoq"
hunt: kilonovae-in-tess
status: draft_ready_for_review
date: 2026-12-18
---

## Summary

Building strictly without host-center overlap on the two existing SkyDex `/hunt: kilonovae-in-tess` submissions (`tess-ffi-nearby-galaxy-kilonova-search-and-rate-bound`, 41 hosts; `tess-cvz-extended-kilonova-null`, 25 hosts; **54 distinct prior centers** total), we contribute archival TESS photometry and a disjoint set of southern host centers:

1. **Deterministic Zero-Overlap 335-Galaxy Southern TESS Blind Detector Null (`B . E2 . [NULL]`):**
   - Queued 360 GLADE+ massive Southern galaxies (`318/360` queued and `297/335` active in Sectors 99-111; `d_L = 19.11-99.78 Mpc`, `M_* >= 2 x 10^10 M_sun`, `Dec <= -18.29 deg`): machine-verified **`0/360` name overlap and `0/360` `<120"` coordinate overlap** against all 54 distinct prior centers (closest `NGC1533` to `NGC1546` = `2391.504"`).
   - Active science-pixel vetting retained **`335/360` active fields** (`2,989,400` cadences, `21.8529` source-frame gal-yr, `351.94` MWEG stellar-mass proxy). All 9 sequential detector gates yield **`335 -> 335 -> 160 -> 39 -> 12 -> 9 -> 4 -> 0 -> 0 -> 0`** (**`0/335` promoted maxima**; `recur_max < 0.45` removes the final 4 fields).
2. **Pre-Detector Stratified 24-Cube SPOC-PRF Conditional Sensitivity Benchmark (`576` Trials):**
   - Sampled 24 active cubes on observable pre-detector strata (`8` full `<=45 Mpc`, `8` full `>45 Mpc`, `6` partial S111 `12.864 d`, `2` long S97/98; `17/24` in `S/N >= 5.5`, `0/29` survey fields with `S/N >= 10` sampled). Injecting 3 phenomenological single-blackbody proxies via measured **STScI SPOC PRF v2.0** (`158.4 s` Poisson noise, unified retained-time onset support; `130/576` raw = `130/576` truth-matched) yields one-sided Poisson fixed-exposure conditional 95% CL bounds (`rho_* = 0.01 MWEG Mpc^-3`):
     - `at2017gfo_proxy` (`M_AB = -15.97`): `T_MWEG = 0.5658` (step `0.5646`) -> `R_95 < 5.295 MWEG^-1 yr^-1` (`5.29 x 10^7 Gpc^-3 yr^-1`; four-stratum whole-cube p05 sensitivity `9.05 x 10^7`).
     - `red_proxy` (`M_AB = -14.66`): `T_MWEG = 0.0471` -> `R_95 < 63.59 MWEG^-1 yr^-1` (`6.36 x 10^8 Gpc^-3 yr^-1`).
     - `blue_proxy` (`M_AB = -16.74`): `T_MWEG = 1.8737` -> `R_95 < 1.599 MWEG^-1 yr^-1` (`1.60 x 10^7 Gpc^-3 yr^-1`).
3. **Known TNS Supernova Used as a Targeted Positive Control (`SN 2026aaoq`, `A . E2 . [PHYS]`):**
   - Known Type IIP supernova `SN 2026aaoq` (`GOTO26itj` / `ATLAS26kvb`, `z = 0.03145`, `2026TNSTR3572....1P`, `2026TNSCR3825....1R`) passes the fast-transient detector in Sector 107 (`S/N = 15.974`, PASS) and fails in prior sectors `S105` (`S/N = 6.122`, FAIL) and `S106` (`S/N = 5.373`, FAIL). On JPL Horizons ICRF `BTJD_TDB` (independently verified against ECLIPTIC vectors to `<1 ms`), the `200-s` light curve resolves an early concave optical rise (`43.22 h` primary SPOC PRF column sky, `n = 0.4654`; `43.22-45.62 h` across 4 shared-pixel reductions), with smaller weighted residuals than the two specified time-valid Morag, Sapir & Waxman (2023) Appendix A fits (`chi2 = 56.56` vs `177.68` and `83.85` on 51 2-hr bins), and no distinct pulse in a simultaneous 7-parameter Gaussian test (`Delta chi2 = 3.49`).

## Reproducibility

Sealed derived tables, official filter curves, Horizons ICRF + Ecliptic vectors, per-epoch precursor ledger, SPOC PRF subset manifest, `ENVIRONMENT.txt`, portable prose/upstream scripts in `code/`, figures, and SHA-256 checksums reside in `results/wave8_moonshots_superlatives/05_tess_first_kilonova/pivot_v2/bundle_p2_v7/` (`PYTHONHASHSEED=0 python -B -W error::RuntimeWarning reproduce_all.py --check-manifest` regenerates the machine outputs and all four PNGs offline; `python -B -W error::RuntimeWarning code/generate_docs_v7.py` regenerates the Markdown documents byte-identically from `outputs/forensic_results.json`).
