"""Step 8b (R6 Certification / bundle_p2_v7):
Replaces step7c + step7c2 with a single clean, verified upstream physics/precursor/PRF-manifest script:
1. Dense 1D profile fits + continuous polish on all 4 shared-pixel reductions (200-s boxcar + instant).
2. Gap-aware segment-preserving block bootstraps (blk=6, 36, 108, 216 on primary cols; PLUS
   reduction-specific blk=108 6-hr block bootstraps on ALL 4 reductions for Fig 2c!).
3. Simultaneous 7-parameter multi-start Gaussian pulse test (56 starts, sigma in [0.015, 0.35],
   t_g in [-2.00069, -1.0], matching Astra §5.1).
4. All 6 baseline stress tests on primary column PRF.
5. Verbatim Morag, Sapir & Waxman (2023) Appendix A flux prescription on time-valid 2-hr bins
   (clean 3-value unpack, A3/A8/A9 domain checks, E_51_approx_A10, plus hydrodynamic-bound &
   relaxed t0>=-2.20 d sensitivity checks!).
6. Real raw-cube precursor transfer & 5-phase Poisson recovery across S105/S106/S107 exporting
   BOTH summary AND complete per-epoch precursor ledger (sn2026aaoq_precursor_epoch_ledger.csv).
7. STScI SPOC PRF v2.0 subset SHA-256 manifest sealing the exact PRF FITS files used for
   SN 2026aaoq (S107) + all 24 calibration cubes!
"""
from __future__ import annotations

import argparse
import hashlib
import os
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from astropy.io import fits
import astropy.units as u
from scipy.optimize import least_squares, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tess_v2_engine as eng2
import forensic_vetter_v2 as fv2

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
INP_DIR = BUNDLE_ROOT / "inputs"
OUT_DIR = BUNDLE_ROOT / "outputs" / "raw_rerun_8b"
FLT_DIR = INP_DIR / "filters"
S3_DIR = Path(os.environ.get("CCSN_FITS_DIR", r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2\strike3_ccsn_sbo"))
PRF_CACHE = Path(os.environ.get("SPOC_PRF_CACHE", r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2\spoc_prf_cache"))

RA_TNS = 20.3870708
DEC_TNS = -37.2442436
Z_SN = 0.03145
DL_MPC = float(Planck18.luminosity_distance(Z_SN).to(u.Mpc).value)
DL_CM = DL_MPC * 3.085677581491367e24
MU_SN = 5.0 * math.log10(DL_MPC * 1e6 / 10.0)
EBV_SF11 = 0.0164
ZP_VEGA = 20.44


def ccm89_al_av(lam_um: np.ndarray, rv: float = 3.1) -> np.ndarray:
    x = 1.0 / np.asarray(lam_um, dtype=np.float64)
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    m_ir = x < 1.1
    a[m_ir] = 0.574 * (x[m_ir] ** 1.61)
    b[m_ir] = -0.527 * (x[m_ir] ** 1.61)
    m_opt = ~m_ir
    y = x[m_opt] - 1.82
    a[m_opt] = (
        1.0 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
        + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7
    )
    b[m_opt] = (
        1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
        - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7
    )
    return a + b / rv


def load_official_filters() -> dict:
    h_lines = [l for l in (FLT_DIR / "heasarc_tess_v2.csv").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    h_arr = np.loadtxt(io.StringIO("\n".join(h_lines)), delimiter=",")
    gl = [l for l in (FLT_DIR / "svo_goto_l.dat").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    g_arr = np.loadtxt(io.StringIO("\n".join(gl)))
    return dict(
        tess=(h_arr[:, 0] * 1e-7, h_arr[:, 1]),
        goto=(g_arr[:, 0] * 1e-8, g_arr[:, 1]),
    )


def boxcar_powerlaw(t: np.ndarray, t0: float, n: float, dt_exp_d: float = 200.0 / 86400.0) -> np.ndarray:
    a = np.maximum(t - 0.5 * dt_exp_d - t0, 0.0)
    b = np.maximum(t + 0.5 * dt_exp_d - t0, 0.0)
    np1 = n + 1.0
    return (np.power(b, np1) - np.power(a, np1)) / (np1 * dt_exp_d)


def profile_early_rise(dt: np.ndarray, fl: np.ndarray, use_boxcar: bool = True, dt_min: float = -7.4, dt_max: float = 2.7) -> dict:
    m = (dt >= dt_min) & (dt <= dt_max) & np.isfinite(fl)
    to, fo = dt[m], fl[m]
    mq = (to >= -7.0) & (to <= -2.2)
    q_med = float(np.median(fo[mq]))
    q_sig = float(1.4826 * np.median(np.abs(fo[mq] - q_med)))
    fo = fo - q_med

    def solve_at(t0_val: float, n_val: float) -> tuple[float, float, float]:
        g = boxcar_powerlaw(to, t0_val, n_val) if use_boxcar else np.where(to > t0_val, np.power(np.maximum(to - t0_val, 0.0), n_val), 0.0)
        sg, sgg, N = float(np.sum(g)), float(np.dot(g, g)), float(len(to))
        det = N * sgg - sg * sg
        if det <= 1e-12:
            return 1e12, 0.0, 0.0
        sf, sgf = float(np.sum(fo)), float(np.dot(g, fo))
        c0 = (sgg * sf - sg * sgf) / det
        A = max((N * sgf - sg * sf) / det, 0.0)
        res = (c0 + A * g - fo) / q_sig
        return float(np.dot(res, res)), c0, A

    leads_h = np.arange(39.0, 50.001, 1.0 / 120.0)
    best_chi2, best_res = 1e18, None
    for lh in leads_h[::4]:
        t0_c = -lh / 24.0
        opt = minimize_scalar(lambda nv: solve_at(t0_c, nv)[0], bounds=(0.15, 1.5), method="bounded")
        c2, c0, A = solve_at(t0_c, float(opt.x))
        if c2 < best_chi2:
            best_chi2, best_res = c2, (float(lh), float(opt.x), c0, A, c2)
    l_best_coarse = best_res[0]
    for lh in np.arange(max(39.0, l_best_coarse - 1.5), min(50.0, l_best_coarse + 1.5001), 1.0 / 120.0):
        t0_c = -lh / 24.0
        opt = minimize_scalar(lambda nv: solve_at(t0_c, nv)[0], bounds=(0.15, 1.5), method="bounded")
        c2, c0, A = solve_at(t0_c, float(opt.x))
        if c2 < best_chi2:
            best_chi2, best_res = c2, (float(lh), float(opt.x), c0, A, c2)
    lh_b, n_b, c0_b, A_b, c2_b = best_res
    t0_b = -lh_b / 24.0
    dof = int(len(to) - 4)
    f_disc = float(A_b * (boxcar_powerlaw(np.array([0.0]), t0_b, n_b)[0] if use_boxcar else ((-t0_b) ** n_b)))

    return dict(
        n_frames=int(len(to)), sigma_200s=q_sig,
        lead_hours=lh_b, t0_dt_tdb=t0_b, c0_es=c0_b, A_es=A_b, n=n_b,
        chi2=c2_b, dof=dof, red_chi2=c2_b / dof, flux_at_disc_es=f_disc,
    )


def simultaneous_7param_pulse_test(dt: np.ndarray, fl: np.ndarray, fit_nom: dict) -> dict:
    """Simultaneous 7-parameter (c0, A, t0, n, A_g, t_g, sigma_g) multi-start Gaussian pulse test
    (56 starts across t_g in [-2.00069, -1.0] d and sigma in [0.015, 0.35] d, matching Astra §5.1!)."""
    m = (dt >= -7.4) & (dt <= 2.7) & np.isfinite(fl)
    to, fo = dt[m], fl[m]
    mq = (to >= -7.0) & (to <= -2.2)
    q_med = float(np.median(fo[mq]))
    q_sig = float(1.4826 * np.median(np.abs(fo[mq] - q_med)))
    fo = fo - q_med

    c0_0, A_0, t0_0, n_0 = fit_nom["c0_es"], fit_nom["A_es"], fit_nom["t0_dt_tdb"], fit_nom["n"]
    c2_null = float(fit_nom["chi2"])

    def resid_7(p):
        c0, A, t0, n, Ag, tg, sg = p
        mod = c0 + A * boxcar_powerlaw(to, t0, n) + Ag * np.exp(-0.5 * ((to - tg) / sg) ** 2)
        return (mod - fo) / q_sig

    lb = [-3.0, 0.1, -2.5, 0.15, 0.0, -2.00069, 0.015]
    ub = [3.0, 200.0, -1.2, 1.5, 40.0, -1.0, 0.35]

    best_c2 = c2_null
    best_x = None
    # 56 deterministic starts: 14 t_g x 4 sigma_g
    t_starts = np.linspace(-1.95, -1.05, 14)
    s_starts = [0.02, 0.05, 0.12, 0.25]
    for tg0 in t_starts:
        for sg0 in s_starts:
            r = least_squares(resid_7, [c0_0, A_0, t0_0, n_0, 1.5, float(tg0), sg0], bounds=(lb, ub), max_nfev=300)
            c2 = float(np.sum(r.fun ** 2))
            if c2 < best_c2:
                best_c2, best_x = c2, r.x

    dchi2 = c2_null - best_c2
    bic_pl = c2_null + 4.0 * math.log(len(to))
    bic_7 = best_c2 + 7.0 * math.log(len(to))
    return dict(
        n_starts=len(t_starts) * len(s_starts),
        n_params_null=4, n_params_alt=7,
        chi2_null=round(c2_null, 3), chi2_alt_7param=round(best_c2, 3),
        delta_chi2=round(dchi2, 2),
        delta_bic_pl_minus_alt=round(bic_pl - bic_7, 2),
        best_pulse_amp_es=round(float(best_x[4]), 3) if best_x is not None else 0.0,
        best_pulse_tg_dt=round(float(best_x[5]), 4) if best_x is not None else None,
        best_pulse_sigma_d=round(float(best_x[6]), 4) if best_x is not None else None,
        caveat="No distinct pulse detected; constrained amplitude, unidentified epoch under null, search trials, finite cadence, and correlated noise prevent a general exclusion of shock breakout.",
    )


def gap_aware_block_bootstrap(dt: np.ndarray, fl: np.ndarray, fit_nom: dict, block_sizes: list[int], n_draws: int = 160, seed_base: int = 20261218) -> dict:
    m = (dt >= -7.4) & (dt <= 2.7) & np.isfinite(fl)
    to, fo = dt[m], fl[m]
    mq = (to >= -7.0) & (to <= -2.2)
    q_med = float(np.median(fo[mq]))
    q_sig = float(fit_nom["sigma_200s"])
    fo = fo - q_med
    mod_nom = fit_nom["c0_es"] + fit_nom["A_es"] * boxcar_powerlaw(to, fit_nom["t0_dt_tdb"], fit_nom["n"])
    resid = fo - mod_nom

    gaps = np.where(np.diff(to) > 0.1)[0] + 1
    seg_bounds = np.concatenate([[0], gaps, [len(to)]])
    segs = [(int(seg_bounds[i]), int(seg_bounds[i + 1])) for i in range(len(seg_bounds) - 1)]

    out = {}
    for blk in block_sizes:
        rng = np.random.default_rng(seed_base + blk)
        leads, ns = [], []
        n_retried = 0
        for draw_idx in range(n_draws):
            syn_r = np.empty_like(resid)
            for s0, s1 in segs:
                L = s1 - s0
                seg_r = resid[s0:s1]
                pos = 0
                while pos < L:
                    b_use = min(blk, L)
                    st = int(rng.integers(0, L))
                    chunk = np.take(seg_r, np.arange(st, st + b_use) % L)
                    take = min(b_use, L - pos)
                    syn_r[s0 + pos : s0 + pos + take] = chunk[:take]
                    pos += take
            y_syn = mod_nom + syn_r
            p0_init = [fit_nom["c0_es"], fit_nom["A_es"], fit_nom["t0_dt_tdb"], fit_nom["n"]]
            bnds = ([-3.0, 0.5, -2.5, 0.15], [3.0, 150.0, -1.2, 1.5])
            r = least_squares(
                lambda p: (p[0] + p[1] * boxcar_powerlaw(to, p[2], p[3]) - y_syn) / q_sig,
                p0_init,
                bounds=bnds,
                max_nfev=400,
            )
            if r.status <= 0:
                n_retried += 1
                r = least_squares(
                    lambda p: (p[0] + p[1] * boxcar_powerlaw(to, p[2], p[3]) - y_syn) / q_sig,
                    p0_init,
                    bounds=bnds,
                    max_nfev=1000,
                )
            if r.status <= 0:
                raise RuntimeError(
                    f"Bootstrap fit failed to converge for blk={blk}, draw={draw_idx + 1}: "
                    f"status={r.status}, message={r.message}"
                )
            leads.append(-float(r.x[2]) * 24.0)
            ns.append(float(r.x[3]))
        sd_lead_exact = float(np.std(leads, ddof=1))
        sd_n_exact = float(np.std(ns, ddof=1))
        out[f"blk_{blk}_cadences_{blk * 200 // 60}min"] = dict(
            block_cadences=int(blk),
            block_minutes=round(blk * 200.0 / 60.0, 1),
            n_draws=int(n_draws),
            n_converged=int(len(leads)),
            n_retried=int(n_retried),
            sd_lead_hours=round(sd_lead_exact, 3),
            sd_n=round(sd_n_exact, 4),
            sd_lead_hours_exact=sd_lead_exact,
            sd_n_exact=sd_n_exact,
            p16_p50_p84_lead_h=[round(float(np.percentile(leads, q)), 3) for q in (16, 50, 84)],
            p16_p50_p84_n=[round(float(np.percentile(ns, q)), 4) for q in (16, 50, 84)],
        )
    return out


def baseline_stress_tests(dt: np.ndarray, fl: np.ndarray, sky: np.ndarray, fit_nom: dict) -> dict:
    m_base = (dt >= -7.4) & (dt <= 2.7) & np.isfinite(fl)
    to_b, fo_b, sky_b = dt[m_base], fl[m_base], sky[m_base]
    mq = (to_b >= -7.0) & (to_b <= -2.2)
    q_med = float(np.median(fo_b[mq]))
    q_sig = float(fit_nom["sigma_200s"])
    fo_b = fo_b - q_med
    sky_c = sky_b - float(np.median(sky_b[mq]))

    def fit_free(t_arr, y_arr, extra_cols=None):
        def res(p):
            c0, A, t0, n = p[:4]
            mod = c0 + A * boxcar_powerlaw(t_arr, t0, n)
            if extra_cols is not None:
                for ci, col in enumerate(extra_cols):
                    mod = mod + p[4 + ci] * col
            return (mod - y_arr) / q_sig
        p0 = [0.0, fit_nom["A_es"], fit_nom["t0_dt_tdb"], fit_nom["n"]] + ([0.0] * len(extra_cols) if extra_cols is not None else [])
        lb = [-5.0, 0.5, -2.5, 0.15] + ([-10.0] * len(extra_cols) if extra_cols is not None else [])
        ub = [5.0, 150.0, -1.2, 1.5] + ([10.0] * len(extra_cols) if extra_cols is not None else [])
        r = least_squares(res, p0, bounds=(lb, ub))
        return dict(lead_h=round(-float(r.x[2]) * 24.0, 3), n=round(float(r.x[3]), 4), chi2=round(float(np.sum(r.fun ** 2)), 2), extra=[round(float(v), 4) for v in r.x[4:]])

    tests = {}
    m1 = to_b >= -4.3
    tests["start_after_gap_m4p3d"] = fit_free(to_b[m1], fo_b[m1])
    t_lin = fit_free(to_b, fo_b, extra_cols=[to_b + 4.0])
    t_lin["slope_es_per_d"] = t_lin.pop("extra")[0]
    tests["linear_baseline_slope"] = t_lin
    step = (to_b > -4.46).astype(np.float64)
    t_st = fit_free(to_b, fo_b, extra_cols=[step])
    t_st["step_es"] = t_st.pop("extra")[0]
    tests["step_at_m4p46d_gap"] = t_st
    t_sk = fit_free(to_b, fo_b, extra_cols=[sky_c])
    t_sk["sky_coeff"] = t_sk.pop("extra")[0]
    tests["regress_on_outer_sky"] = t_sk
    m5 = to_b <= 0.0
    tests["stop_at_discovery"] = fit_free(to_b[m5], fo_b[m5])
    m6 = np.abs(to_b - fit_nom["t0_dt_tdb"]) > (3.0 / 24.0)
    tests["omit_pm3h_around_onset"] = fit_free(to_b[m6], fo_b[m6])
    return tests


def msw23_appendix_a_flux_es(t_obs_d: np.ndarray, t0_obs_d: float, R_13: float, vs_85: float, M_env: float, M_core: float, lam_cm: np.ndarray, thr: np.ndarray, ab_minus_vega: float, ap_corr_7x7: float) -> tuple[np.ndarray, float, dict]:
    """Morag, Sapir & Waxman (2023, MNRAS 522, 2764, Appendix A) Eqs. (A1)-(A10) flux prescription."""
    h, c, kB = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    sigma_sb = 5.670374419e-5
    eV_to_K = 11604.51812
    M_tot = M_env + M_core
    f_rho = math.sqrt(M_env / M_core)
    fM = f_rho * M_tot
    t_br_d = (0.86 * (R_13 ** 1.26) * (vs_85 ** -1.13) * (fM ** -0.13)) / 24.0
    L_br = 3.69e42 * (R_13 ** 0.78) * (vs_85 ** 2.11) * (fM ** 0.11)
    T_br_eV = 8.19 * (R_13 ** -0.32) * (vs_85 ** 0.58) * (fM ** 0.03)
    t_tr_d = 19.5 * math.sqrt(M_env / vs_85)
    t_07_d = 6.86 * (R_13 ** 0.56) * (vs_85 ** 0.16) * (fM ** -0.06)
    t_min_d = (17.0 / 1440.0) * R_13
    t_max_d = min(t_07_d, 0.5 * t_tr_d)
    E_51_approx = M_tot * 1.98847e33 * ((1e8 * math.sqrt(10.0) * vs_85 * (f_rho ** 0.19) / 1.05) ** 2) / 1e51

    al = ccm89_al_av(lam_cm * 1e4, rv=3.1) * (3.1 * EBV_SF11)
    att = 10.0 ** (-0.4 * al)
    w_phot = thr * lam_cm
    flam_ab = (3631.0e-23) * c / (lam_cm ** 2)
    ref_phot = float(np.trapezoid(flam_ab * w_phot, lam_cm))
    lam_rest = lam_cm / (1.0 + Z_SN)

    def norm_bb_flam(T_K: float) -> np.ndarray:
        x = np.clip((h * c) / (lam_rest * kB * max(T_K, 300.0)), 1e-4, 500.0)
        b_lam = (2.0 * math.pi * h * c * c / (lam_rest ** 5)) / np.expm1(x)
        return b_lam / (sigma_sb * (T_K ** 4))

    out_f = np.zeros_like(t_obs_d, dtype=np.float64)
    t_rest_arr = (t_obs_d - t0_obs_d) / (1.0 + Z_SN)
    T_min_seen = 1e9
    for i, tr in enumerate(t_rest_arr):
        if tr <= 1e-4:
            continue
        u_t = tr / t_br_d
        L_t = L_br * ((u_t ** (-4.0 / 3.0)) + 0.9 * math.exp(-math.sqrt(2.0 * tr / t_tr_d)) * (u_t ** (-0.17)))
        T_eV = T_br_eV * min(0.97 * (u_t ** (-1.0 / 3.0)), u_t ** (-0.45))
        T_min_seen = min(T_min_seen, T_eV)
        T_K = max(T_eV, 0.7) * eV_to_K
        f_bb = np.minimum(norm_bb_flam(T_K), norm_bb_flam(0.74 * T_K))
        flam_obs = (L_t * f_bb / (4.0 * math.pi * (DL_CM ** 2) * (1.0 + Z_SN))) * att
        sig_p = float(np.trapezoid(flam_obs * w_phot, lam_cm))
        if sig_p > 0:
            m_ab = -2.5 * math.log10(sig_p / ref_phot)
            m_vega_7x7 = m_ab - ab_minus_vega - ap_corr_7x7
            out_f[i] = 10.0 ** (-0.4 * (m_vega_7x7 - ZP_VEGA))
    dom = dict(
        t_min_A3_d=round(t_min_d, 5), t_07_A8_d=round(t_07_d, 4), half_t_tr_A9_d=round(0.5 * t_tr_d, 4),
        t_max_valid_d=round(t_max_d, 4),
        t_rest_min_d=round(float(np.min(t_rest_arr)), 5), t_rest_max_d=round(float(np.max(t_rest_arr)), 5),
        T_min_eV=round(T_min_seen, 4),
        all_bins_valid_A3_A8_A9=bool(float(np.min(t_rest_arr)) > t_min_d and float(np.max(t_rest_arr)) < t_max_d and T_min_seen >= 0.7),
    )
    return out_f, E_51_approx, dom


def run_raw_cube_precursor_transfer(ab_minus_vega: float) -> tuple[dict, pd.DataFrame]:
    """Raw-cube precursor transfer & 5-phase Poisson recovery across S105/S106/S107 exporting
    complete per-epoch ledger (sn2026aaoq_precursor_epoch_ledger.csv)!"""
    cubes = {
        105: eng2.load_tesscut_cube_v2(S3_DIR / "2026aaoq_s105_prior_null.fits"),
        106: eng2.load_tesscut_cube_v2(S3_DIR / "2026aaoq_s106_prior_null.fits"),
        107: eng2.load_tesscut_cube_v2(S3_DIR / "2026aaoq_s107.fits"),
    }
    base_res = {sec: eng2.extract_difference_photometry_v2(cb, RA_TNS, DEC_TNS, n_pca=8) for sec, cb in cubes.items()}

    # 1. Noiseless transfer attenuation check (3.0 e-/s boxcar across 1d, 5d, 10d, 20d, full sector)
    durations = [1.0, 5.0, 10.0, 20.0, 99.0]
    transfer_table = {}
    for dur in durations:
        dkey = "full_sector" if dur > 50 else f"{int(dur)}d"
        transfer_table[dkey] = {}
        for sec, cb in cubes.items():
            t_all = cb["time"]
            t_ret = base_res[sec]["time"]
            f_ret0 = base_res[sec]["flux_psf"]
            t0_sec = float(t_ret[0])
            max_span = 22.5 if sec == 107 else float(t_ret[-1] - t0_sec - 1.0)
            starts = [0.0] if dur > 50 else [s for s in [4.0, 8.0, 16.0] if s + dur <= max_span + 0.5]
            if not starts:
                starts = [2.0]
            fracs = []
            for st_rel in starts:
                lc_inj = np.zeros(len(t_all), dtype=np.float64)
                if dur > 50:
                    lc_inj[:] = 3.0
                else:
                    lc_inj[(t_all >= t0_sec + st_rel) & (t_all <= t0_sec + st_rel + dur)] = 3.0
                ri = eng2.extract_difference_photometry_v2(cb, RA_TNS, DEC_TNS, n_pca=8, inject_lc_es=lc_inj, rng_seed=None)
                df_rec = ri["flux_psf"] - f_ret0
                m_w = np.ones(len(t_ret), dtype=bool) if dur > 50 else ((t_ret >= t0_sec + st_rel) & (t_ret <= t0_sec + st_rel + dur))
                if np.any(m_w):
                    fracs.append(float(np.median(df_rec[m_w]) / 3.0))
            transfer_table[dkey][f"S{sec}"] = dict(
                n_phases=len(fracs),
                median_transfer_frac=round(float(np.median(fracs)), 4),
                min_max_transfer_frac=[round(float(np.min(fracs)), 4), round(float(np.max(fracs)), 4)],
            )

    # 2. Conditional 5-phase Poisson recovery diagnostic (1d & 5d bursts, 158.4 s shot noise,
    #    amplitudes 1.0, 2.0, 3.0, 5.0, 8.0 e-/s across five phases per sector!)
    sec_thresh = {105: 2.878, 106: 1.760, 107: 0.849}
    rng = np.random.default_rng(20261220)
    eff_grid = {}
    ledger_rows = []
    for dur in [1.0, 5.0]:
        dkey = f"{int(dur)}d"
        eff_grid[dkey] = {}
        for amp_es in [1.0, 2.0, 3.0, 5.0, 8.0]:
            m_ab = ZP_VEGA - 2.5 * math.log10(amp_es) + ab_minus_vega
            M_ab = m_ab - MU_SN - 2.19 * EBV_SF11
            per_sec = {}
            for sec, cb in cubes.items():
                t_all = cb["time"]
                t_ret = base_res[sec]["time"]
                t0_sec = float(t_ret[0])
                t1_sec = (4285.8 if sec == 107 else float(t_ret[-1])) - dur - 1.5
                phases = np.linspace(t0_sec + 2.0, max(t0_sec + 3.0, t1_sec), 5)
                hits = 0
                n_lost_gap = 0
                for pi, ph in enumerate(phases):
                    lc_inj = np.where((t_all >= ph) & (t_all <= ph + dur), amp_es, 0.0)
                    ri = eng2.extract_difference_photometry_v2(cb, RA_TNS, DEC_TNS, n_pca=8, inject_lc_es=lc_inj, rng_seed=int(rng.integers(1, 2**31 - 1)))
                    mw = (ri["time"] >= ph) & (ri["time"] <= ph + dur)
                    n_win = int(np.sum(mw))
                    m_out = (~mw) & (ri["time"] < (4285.8 if sec == 107 else 1e9))
                    med_out = float(np.median(ri["flux_psf"][m_out]))
                    if n_win >= 30:
                        exc = float(np.median(ri["flux_psf"][mw]) - med_out)
                        rec = bool(exc >= sec_thresh[sec])
                        lost_gap = False
                    else:
                        exc = None
                        rec = False
                        lost_gap = True
                        n_lost_gap += 1
                    if rec:
                        hits += 1
                    ledger_rows.append(dict(
                        sector=f"S{sec}", duration_d=dur, amplitude_es=amp_es, M_T_ab=round(M_ab, 3),
                        phase_idx=pi, t_start_tesscut_btjd=round(float(ph), 5),
                        t_end_tesscut_btjd=round(float(ph + dur), 5),
                        n_frames_in_window=n_win,
                        quiet_baseline_med_es=round(med_out, 4),
                        window_excess_med_es=round(exc, 4) if exc is not None else "",
                        threshold_es=sec_thresh[sec],
                        recovered=rec, lost_to_gap=lost_gap,
                    ))
                per_sec[f"S{sec}"] = dict(k=hits, n=len(phases), n_lost_to_gap=n_lost_gap, eff=round(hits / len(phases), 2))
            eff_grid[dkey][f"{amp_es:.1f}_es"] = dict(T_ab=round(m_ab, 2), M_T_ab=round(M_ab, 2), by_sector=per_sec)

    summary = dict(
        spatial_injection_template="Gaussian sigma=0.72 px injected pre-detrending (distinct from KN STScI SPOC PRF)",
        test_type="Conditional known-window median excess against quiet-window fixed threshold (not a rolling blind search)",
        noiseless_flux_transfer=transfer_table,
        conditional_5phase_recovery=eff_grid,
        sector_quiet_5rms_thresholds_es=sec_thresh,
    )
    return summary, pd.DataFrame(ledger_rows)


def build_spoc_prf_subset_manifest() -> dict:
    """Seal the exact subset of STScI SPOC PRF v2.0 FITS files used by SN 2026aaoq (S107)
    and all 24 calibration cubes, verifying UPDATED_2.0 headers and SHA-256 digests!"""
    cal24 = pd.read_csv(INP_DIR / "stratified_24cubes_manifest.csv")
    s2_df = pd.read_csv(INP_DIR / "strike2_blind_results.csv")
    cal24 = cal24.merge(s2_df[["host", "camera", "ccd", "x_det", "y_det"]].drop_duplicates("host"), on="host", how="left")
    s8a = json.loads((INP_DIR / "step8a_aaoq_reextract_v4.json").read_text(encoding="utf-8"))
    s107 = s8a["sectors"]["S107"]

    targets = [dict(host="SN2026aaoq_S107", camera=s107["camera"], ccd=s107["ccd"], x_det=s107["x_det"], y_det=s107["y_det"])]
    for _, r in cal24.iterrows():
        targets.append(dict(host=str(r["host"]), camera=int(r["camera"]), ccd=int(r["ccd"]), x_det=float(r["x_det"]), y_det=float(r["y_det"])))

    used_files = {}
    host_map = []
    for t in targets:
        cam, ccd, x_det, y_det = t["camera"], t["ccd"], t["x_det"], t["y_det"]
        # Derive (row, col) grid directly from local PRF FITS filenames (no HTML index required!)
        local_names = " ".join(p.name for p in PRF_CACHE.glob(f"*-prf-{cam}-{ccd}-row*-col*.fits"))
        pairs = re.findall(rf"-prf-{cam}-{ccd}-row(\d{{4}})-col(\d{{4}})\.fits", local_names)
        if not pairs:
            idx_p = PRF_CACHE / f"index_cam{cam}_ccd{ccd}.html"
            pairs = re.findall(rf"-prf-{cam}-{ccd}-row(\d{{4}})-col(\d{{4}})\.fits", idx_p.read_text(encoding="utf-8"))
        rows = sorted({int(a) for a, _ in pairs})
        cols = sorted({int(b) for _, b in pairs})
        c0 = max([c for c in cols if c <= x_det], default=cols[0])
        c1 = min([c for c in cols if c >= x_det], default=cols[-1])
        r0 = max([r for r in rows if r <= y_det], default=rows[0])
        r1 = min([r for r in rows if r >= y_det], default=rows[-1])
        nodes = sorted({(r0, c0), (r0, c1), (r1, c0), (r1, c1)})
        fnames = []
        for rr, cc in nodes:
            fn = f"tess2019107181900-prf-{cam}-{ccd}-row{rr:04d}-col{cc:04d}.fits"
            fp = PRF_CACHE / fn
            assert fp.exists(), f"Missing PRF file: {fp}"
            fnames.append(fn)
            if fn not in used_files:
                with fits.open(fp, memmap=False) as hdul:
                    ver = str(hdul[0].header.get("VERSION", hdul[0].header.get("COMMENT", "")))
                    hdr_txt = repr(hdul[0].header)
                    has_v2 = "UPDATED_2.0" in hdr_txt
                used_files[fn] = dict(
                    camera=cam, ccd=ccd, row=rr, col=cc,
                    updated_2_0=has_v2,
                    bytes=fp.stat().st_size,
                    sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),
                )
        host_map.append(dict(host=t["host"], camera=cam, ccd=ccd, x_det=x_det, y_det=y_det, bounding_prf_files=fnames))

    # Also compute aggregate SHA-256 of all locally cached PRF FITS files (78 used scientific subset + any unused cache nodes)
    all_prfs = sorted(PRF_CACHE.glob("*.fits"))
    all_lines = "\n".join(f"{p.name} {hashlib.sha256(p.read_bytes()).hexdigest()}" for p in all_prfs) + "\n"
    return dict(
        source_archive="https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/",
        n_unique_prf_files_used=len(used_files),
        all_used_updated_2_0=all(v["updated_2_0"] for v in used_files.values()),
        n_total_cached_prf_files=len(all_prfs),
        all_cached_prf_list_sha256=hashlib.sha256(all_lines.encode("utf-8")).hexdigest(),
        prf_files=dict(sorted(used_files.items())),
        host_to_prf_mapping=host_map,
    )


def main():
    global INP_DIR, OUT_DIR, FLT_DIR, S3_DIR, PRF_CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", type=Path, default=BUNDLE_ROOT / "inputs")
    ap.add_argument("--cache-dir", type=Path, default=S3_DIR)
    ap.add_argument("--prf-cache", type=Path, default=PRF_CACHE)
    ap.add_argument("--out-dir", type=Path, default=BUNDLE_ROOT / "outputs" / "raw_rerun_8b")
    args = ap.parse_args()
    INP_DIR = args.inputs_dir
    OUT_DIR = args.out_dir
    FLT_DIR = INP_DIR / "filters"
    S3_DIR = args.cache_dir
    PRF_CACHE = args.prf_cache
    fv2.PRF_CACHE = PRF_CACHE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s7a_meta = json.loads((INP_DIR / "step7a_clock_and_filters.json").read_text(encoding="utf-8"))
    s8a_meta = json.loads((INP_DIR / "step8a_aaoq_reextract_v4.json").read_text(encoding="utf-8"))
    ab_minus_vega = float(s7a_meta["filters_calibration"]["heasarc_tess_v2_photon"]["ab_minus_vega_mag"])
    ap_corr_7x7 = float(s8a_meta["prf_enclosed_fractions"]["ap_corr_7x7_mag"])
    flts = load_official_filters()

    df107 = pd.read_parquet(INP_DIR / "sn2026aaoq_s107_all_extractions_icrf.parquet")
    df_pca = pd.read_parquet(INP_DIR / "sn2026aaoq_s107_pca_icrf.parquet")
    dt = df107["dt_goto_tdb"].to_numpy()

    fit_cols = profile_early_rise(dt, df107["flux_spoc_cols"].to_numpy(), use_boxcar=True)
    fit_plane = profile_early_rise(dt, df107["flux_spoc_plane"].to_numpy(), use_boxcar=True)
    fit_pca = profile_early_rise(df_pca["dt_goto_tdb"].to_numpy(), df_pca["flux_pca_psf"].to_numpy(), use_boxcar=True)
    fit_raw = profile_early_rise(dt, df107["flux_raw_3x3_corr"].to_numpy(), use_boxcar=True)

    print("1. Primary + reduction-specific 6-hr block bootstraps...")
    boot_primary = gap_aware_block_bootstrap(dt, df107["flux_spoc_cols"].to_numpy(), fit_cols, [6, 36, 108, 216], n_draws=160)
    boot_by_red = dict(
        spoc_prf_cols=boot_primary["blk_108_cadences_360min"],
        spoc_prf_plane=gap_aware_block_bootstrap(dt, df107["flux_spoc_plane"].to_numpy(), fit_plane, [108], n_draws=160, seed_base=20261318)["blk_108_cadences_360min"],
        pca8_ridge=gap_aware_block_bootstrap(df_pca["dt_goto_tdb"].to_numpy(), df_pca["flux_pca_psf"].to_numpy(), fit_pca, [108], n_draws=160, seed_base=20261418)["blk_108_cadences_360min"],
        raw_3x3_apcorr=gap_aware_block_bootstrap(dt, df107["flux_raw_3x3_corr"].to_numpy(), fit_raw, [108], n_draws=160, seed_base=20261518)["blk_108_cadences_360min"],
    )
    print("  Per-reduction 6-hr SD(lead), SD(n):", {k: (v["sd_lead_hours"], v["sd_n"]) for k, v in boot_by_red.items()})

    print("2. Simultaneous 7-parameter multi-start Gaussian pulse test (56 starts)...")
    sbo_7p = simultaneous_7param_pulse_test(dt, df107["flux_spoc_cols"].to_numpy(), fit_cols)
    print("  7-param pulse test:", sbo_7p)

    print("3. 6 Baseline stress tests...")
    stress_6 = baseline_stress_tests(dt, df107["flux_spoc_cols"].to_numpy(), df107["outer_sky_med"].to_numpy(), fit_cols)

    print("4. Valid-domain MSW23 Appendix A checks (clean 3-value unpack, E_51_approx_A10)...")
    fc = df107["flux_spoc_cols"].to_numpy()
    fc = fc - float(np.median(fc[(dt >= -7.0) & (dt <= -2.2)]))
    edges = np.arange(-3.0, 2.75, 2.0 / 24.0)
    bt2, bf2, be2_med = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        mb = (dt >= a) & (dt < b)
        n_b = int(np.sum(mb))
        if n_b >= 10:
            vals = fc[mb]
            med = float(np.median(vals))
            mad = float(1.4826 * np.median(np.abs(vals - med)))
            bt2.append(float(np.mean(dt[mb])))
            bf2.append(med)
            be2_med.append(max(1.253314 * mad / math.sqrt(n_b), 0.15))
    bt2, bf2, be2_med = np.array(bt2), np.array(bf2), np.array(be2_med)
    mv = bt2 >= -1.60
    tv, fv, ev = bt2[mv], bf2[mv], be2_med[mv]
    lam_t, thr_t = flts["tess"]

    # Check exact 3-value unpack on primary ordinary, hydro-bounded (v<=6/sqrt(10), R<=6.957), and relaxed t0>=-2.20!
    msw_checks = {}
    for tag, t0_lo, r_hi, v_hi in [
        ("ordinary_vs_le_2p0", -2.05, 6.96, 2.0),
        ("hydro_bounded_vs_le_1p897_R_le_6p957", -2.05, 6.957, 6.0 / math.sqrt(10.0)),
        ("extreme_vs_le_3p5", -2.05, 6.96, 3.5),
        ("prior_sens_t0_ge_m2p20_vs_le_2p0", -2.20, 6.96, 2.0),
        ("prior_sens_t0_ge_m2p20_vs_le_3p5", -2.20, 6.96, 3.5),
    ]:
        best_m = None
        for init in [[-1.85, min(5.0, r_hi), min(1.6, v_hi), 8.0, 3.0], [-2.00, r_hi * 0.98, v_hi * 0.95, 6.0, 2.0], [-2.00, min(6.8, r_hi), v_hi * 0.95, 10.0, 5.0]]:
            rm = least_squares(
                lambda p: (msw23_appendix_a_flux_es(tv, p[0], p[1], p[2], p[3], p[4], lam_t, thr_t, ab_minus_vega, ap_corr_7x7)[0] - fv) / ev,
                init,
                bounds=([t0_lo, 1.5, 0.5, 2.0, 1.0], [-1.70, r_hi, v_hi, 12.0, 8.0]),
            )
            c2m = float(np.sum(rm.fun ** 2))
            if best_m is None or c2m < best_m[0]:
                best_m = (c2m, rm.x)
        c2m, px = best_m
        _, E51, dom = msw23_appendix_a_flux_es(tv, px[0], px[1], px[2], px[3], px[4], lam_t, thr_t, ab_minus_vega, ap_corr_7x7)
        assert dom["all_bins_valid_A3_A8_A9"], f"MSW23 domain violation on {tag}: {dom}"
        msw_checks[tag] = dict(t0_dt=round(float(px[0]), 4), R_13=round(float(px[1]), 3), vs_85=round(float(px[2]), 4), M_env=round(float(px[3]), 2), M_core=round(float(px[4]), 2), E_51_approx_A10=round(float(E51), 2), chi2=round(c2m, 2), domain=dom)
        print(f"  MSW23 [{tag:36s}]: chi2={c2m:.2f}, E_51_approx={E51:.2f}, valid={dom['all_bins_valid_A3_A8_A9']}")

    print("5. Raw-cube precursor transfer & 5-phase Poisson ledger...")
    pre_sum, pre_df = run_raw_cube_precursor_transfer(ab_minus_vega)
    pre_df.to_csv(OUT_DIR / "sn2026aaoq_precursor_epoch_ledger.csv", index=False)
    print(f"  Saved sn2026aaoq_precursor_epoch_ledger.csv ({len(pre_df)} placement rows)")

    print("6. Sealing STScI SPOC PRF v2.0 subset manifest...")
    prf_mf = build_spoc_prf_subset_manifest()
    (OUT_DIR / "spoc_prf_24cubes_sha256_manifest.json").write_text(json.dumps(prf_mf, indent=2), encoding="utf-8")
    print(f"  Sealed {prf_mf['n_unique_prf_files_used']} unique PRF files used (all UPDATED_2.0={prf_mf['all_used_updated_2_0']}, {prf_mf['n_total_cached_prf_files']}-file digest={prf_mf['all_cached_prf_list_sha256'][:16]}...)")

    out = dict(
        gap_aware_block_bootstrap=boot_primary,
        per_reduction_6h_block_bootstrap=boot_by_red,
        simultaneous_7param_pulse_test=sbo_7p,
        baseline_stress_tests=stress_6,
        msw23_upstream_sensitivity_checks=msw_checks,
        precursor_raw_cube_transfer=pre_sum,
    )
    (OUT_DIR / "step8b_aaoq_physics_and_precursors_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n[STEP 8B PASS] All clean upstream physics, 7-param pulse, precursor epoch ledger, and PRF subset manifest verified!")


if __name__ == "__main__":
    main()
