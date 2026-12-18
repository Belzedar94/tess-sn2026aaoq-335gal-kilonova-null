# SN 2026aaoq Early 200-s TESS Optical Rise and Zero-Overlap 335-Galaxy Southern TESS Kilonova Null (v1.0.0)

Independent archival TESS analysis by **David Jimenez Alba** (ORCID: `0009-0007-2264-3540`) targeting the SkyDex `/hunt: kilonovae-in-tess` open challenge and certified through independent hostile astrophysical review (`A . E2 . [PHYS]` for SN 2026aaoq; `B . E2 . [NULL]` for the 335-galaxy Southern TESS detector null and stratified 24-cube benchmark).

## Summary of Certified Results

1. **SN 2026aaoq Early Concave 200-s TESS Optical Rise (`A . E2 . [PHYS]`):**
   - Known Type IIP supernova `SN 2026aaoq` (`GOTO26itj` / `ATLAS26kvb`, `z = 0.03145`, discovered by M. Pursiainen et al. / GOTO-S, `2026TNSTR3572....1P`; follow-up by J. Tonry et al. / ATLAS; classified by L. Rauf et al. / Supernova Alliance, `2026TNSCR3825....1R`) is detected in TESS Sector 107 (`S/N = 15.974`, PASS) and absent in prior sectors S105 (`S/N = 6.122`, FAIL) and S106 (`S/N = 5.373`, FAIL).
   - On JPL Horizons `ICRF` / `FRAME` source-vector `BTJD_TDB` (independently verified against ECLIPTIC vectors to `< 1 ms` across all 28,779 FFI-keyed cadences), the 200-s light curve resolves a concave optical rise starting `43.22 h` before GOTO-S discovery (`n = 0.4654`, `43.22-45.62 h` across 4 shared-pixel reductions; block-bootstrap `SD(lead) = 0.396-0.453 h`, `SD(n) = 0.0147-0.0189`), with smaller weighted residuals than two specified time-valid Morag, Sapir & Waxman (2023) Appendix A shock-cooling fits (`chi2 = 56.56` vs `177.68` and `83.85` on 51 2-hr bins) and no distinct breakout pulse (`Delta chi2 = 3.49`).
2. **Zero-Overlap 335-Galaxy Southern TESS S90-S111 Blind Detector Null & 24-Cube Benchmark (`B . E2 . [NULL]`):**
   - Disjoint from all 54 distinct prior `/hunt: kilonovae-in-tess` host centers (`0/360` name matches, `0/360` within `120"`, closest separation `2,391.504"`): `335/360` active fields (`297/335` in Sectors 99-111, `2,989,400` cadences, `21.8529` source-frame gal-yr, `351.94` MWEG stellar-mass proxy) yield `0/335` promoted maxima (`335 -> 335 -> 160 -> 39 -> 12 -> 9 -> 4 -> 0 -> 0 -> 0`).
   - Pre-detector stratified 24-cube real-SPOC-PRF (`576` trials, `130/576` raw = `130/576` truth-matched) conditional fixed-exposure 95% CL bounds (`rho_* = 0.01 MWEG Mpc^-3`): `at2017gfo_proxy < 5.295 MWEG^-1 yr^-1` (`5.29e7 Gpc^-3 yr^-1`), `red_proxy < 63.59 MWEG^-1 yr^-1`, `blue_proxy < 1.599 MWEG^-1 yr^-1`.

## Offline Reproduction

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -W error::RuntimeWarning reproduce_all.py --check-manifest
PYTHONHASHSEED=0 python -B -W error::RuntimeWarning code/generate_docs_v7.py
```

See `REPORT.md`, `RED_TEAM_AUDIT.md`, `ENVIRONMENT.txt`, and `manifest.sha256` for full documentation and provenance.

## License

Code and data released under **CC BY 4.0**.
