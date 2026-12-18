"""Offline, zero-network-traffic, deterministic reproduction & verification script for
Wave 8 Superlative #3 (Round 5 Certification / Pivot v2 -> bundle_p2_v6):
  - Pillar 1 (SN 2026aaoq, A . E2 . [PHYS]): 200-s TESS Sector 107 early concave optical rise
    (43.22 h primary; 43.22-45.62 h across 4 shared-pixel reductions) on JPL Horizons ICRF
    BTJD_TDB with independent 3-sector ecliptic-to-ICRF (<1 ms) regression, Appendix A flux
    prescription of Morag, Sapir & Waxman (2023) on time-valid 2-hr bins (t >= -1.60 d, N=51),
    simultaneous 7-parameter Gaussian pulse test, conditional 2-band color MC separating the
    analytic Rayleigh-Jeans limit (-0.717657 AB) from 250 kK grid censoring, and real raw-cube
    precursor transfer & 5-phase conditional recovery across S105-S107.
  - Pillar 2 (SkyDex /hunt: kilonovae-in-tess, B . E2 . [NULL]): Deterministic zero-overlap
    335-active-galaxy Southern TESS S90-S111 blind detector null (0/360 overlap with all 54
    distinct prior centers; 318/360 queued, 297/335 active in S99-S111) + pre-detector
    stratified 24-cube, 576-trial real-SPOC-PRF conditional sensitivity benchmark with both
    2-group and 4-stratum whole-cube bootstrap sensitivity indicators.

Usage:
  PYTHONHASHSEED=0 python -B -W error::RuntimeWarning reproduce_all.py [--check-manifest]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize, minimize_scalar

ROOT = Path(__file__).resolve().parent
INP = ROOT / "inputs"
FLT = INP / "filters"
OUT = ROOT / "outputs"
FIGS = OUT / "figures"

# Exact physical and survey constants
RA_TNS = 20.3870708
DEC_TNS = -37.2442436
Z_SN = 0.03145
DL_MPC = 142.671986  # Planck18 (H0=67.66, Om0=0.30966) at z=0.03145
DL_CM = DL_MPC * 3.085677581491367e24
MU_SN = 5.0 * math.log10(DL_MPC * 1e6 / 10.0)
EBV_SF11 = 0.0164  # Exact IRSA SF11 recalibrated value
TESS_ZP_VEGA = 20.44
M_MW_1E10 = 5.0  # 1 MWEG = 5.0e10 Msun stellar-mass proxy
RHO_MWEG_MPC3 = 0.01  # Assumed local stellar mass density = 0.01 MWEG Mpc^-3
POISSON_95_ZERO = -math.log(0.05)  # 2.995732273553991
C_KM_S = 299792.458
EPS_J2000_RAD = math.radians(84381.448 / 3600.0)

PROXY_MODELS = ["at2017gfo_proxy", "red_proxy", "blue_proxy"]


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


def planck_flam_cgs(lam_cm: np.ndarray, T_k: float) -> np.ndarray:
    h, c, kB = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    x = np.clip((h * c) / (lam_cm * kB * max(T_k, 300.0)), 1e-12, 500.0)
    return (2.0 * math.pi * h * c * c / (lam_cm ** 5)) / np.expm1(x)


def load_official_filters_and_vega() -> dict:
    h_lines = [l for l in (FLT / "heasarc_tess_v2.csv").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    h_arr = np.loadtxt(io.StringIO("\n".join(h_lines)), delimiter=",")
    gl = [l for l in (FLT / "svo_goto_l.dat").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    g_arr = np.loadtxt(io.StringIO("\n".join(gl)))
    al = [l for l in (FLT / "svo_atlas_o.dat").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    a_arr = np.loadtxt(io.StringIO("\n".join(al)))
    v_df = pd.read_csv(FLT / "calspec_vega_3500_11500A.csv")
    v_lam_A = v_df["wavelength_A"].to_numpy(dtype=np.float64)
    v_flam_A = v_df["flux_flam_A"].to_numpy(dtype=np.float64)

    c_A_s = 2.99792458e18
    h_lam_A = h_arr[:, 0] * 10.0
    h_thr = h_arr[:, 1]
    flam_v = np.interp(h_lam_A, v_lam_A, v_flam_A)
    flam_ab = 3631.0e-23 * c_A_s / (h_lam_A ** 2)
    ab_minus_vega = -2.5 * math.log10(float(np.trapezoid(flam_v * h_thr * h_lam_A, h_lam_A)) / float(np.trapezoid(flam_ab * h_thr * h_lam_A, h_lam_A)))
    pivot_nm = math.sqrt(float(np.trapezoid(h_thr * h_lam_A, h_lam_A) / np.trapezoid(h_thr / h_lam_A, h_lam_A))) / 10.0

    # Exact analytic Rayleigh-Jeans limit (F_nu propto nu^2 => band avg of lam^-2 = int S lam^-3 dlam / int S lam^-1 dlam)
    lam_g_cm, thr_g = g_arr[:, 0] * 1e-8, g_arr[:, 1]
    lam_t_cm, thr_t = h_arr[:, 0] * 1e-7, h_arr[:, 1]
    rj_g = float(np.trapezoid(thr_g / (lam_g_cm ** 3), lam_g_cm) / np.trapezoid(thr_g / lam_g_cm, lam_g_cm))
    rj_t = float(np.trapezoid(thr_t / (lam_t_cm ** 3), lam_t_cm) / np.trapezoid(thr_t / lam_t_cm, lam_t_cm))
    rj_analytic_ab = -2.5 * math.log10(rj_g / rj_t)

    return dict(
        tess=(lam_t_cm, thr_t),
        goto=(lam_g_cm, thr_g),
        atlas_o=(a_arr[:, 0] * 1e-8, a_arr[:, 1]),
        ab_minus_vega_heasarc=ab_minus_vega,
        pivot_nm_heasarc=pivot_nm,
        rj_analytic_goto_minus_tess_ab=rj_analytic_ab,
    )


def compute_proxy_Mpk_and_K100(flts: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Recompute exact HEASARC v2.0 intrinsic M_pk (TESS Vega at z=0) and K(100 Mpc) live
    during offline replay (200-point peak scan 0.05..4.0 obs days, zero hardcoded constants)."""
    lam_obs_cm, thr = flts["tess"]
    ab_mv = float(flts["ab_minus_vega_heasarc"])
    c_cgs = 2.99792458e10
    sigma_sb = 5.670374419e-5
    w_phot = thr * lam_obs_cm
    flam_ab = (3631.0e-23) * c_cgs / (lam_obs_cm ** 2)
    ref_phot = float(np.trapezoid(flam_ab * w_phot, lam_obs_cm))
    t_grid = np.linspace(0.05, 4.0, 200)

    def pk_mag_at_d(model: str, d_mpc: float, z: float) -> float:
        d_cm = d_mpc * 3.085677581491367e24
        lam_rest = lam_obs_cm / (1.0 + z)
        best_m = 99.0
        for tobs in t_grid:
            td = tobs / (1.0 + z)
            if td <= 0.02:
                continue
            if model == "at2017gfo_proxy":
                L_bol = 3.6e41 * (td ** (-1.05)) * (1.0 - math.exp(-((td / 0.25) ** 2)))
                T_eff = max(1700.0, 5300.0 * (td ** (-0.46)))
            elif model == "red_proxy":
                L_bol = 1.9e41 * ((td / 1.5) ** (-0.95)) * (1.0 - math.exp(-((td / 0.90) ** 2)))
                T_eff = max(1500.0, 3200.0 * ((max(td, 0.4) / 1.5) ** (-0.30)))
            elif model == "blue_proxy":
                L_bol = 1.0e42 * (td ** (-1.20)) * (1.0 - math.exp(-((td / 0.22) ** 2)))
                T_eff = max(1800.0, 6800.0 * (td ** (-0.52)))
            else:
                raise ValueError(model)
            R2 = L_bol / (4.0 * math.pi * sigma_sb * (T_eff ** 4))
            L_lam = 4.0 * math.pi * R2 * planck_flam_cgs(lam_rest, T_eff)
            flam_obs = L_lam / (4.0 * math.pi * (d_cm ** 2) * (1.0 + z))
            sig_p = float(np.trapezoid(flam_obs * w_phot, lam_obs_cm))
            if sig_p > 0:
                m_vega = -2.5 * math.log10(sig_p / ref_phot) - ab_mv
                if m_vega < best_m:
                    best_m = m_vega
        return best_m

    M_pk_map: dict[str, float] = {}
    K100_map: dict[str, float] = {}
    z100 = 100.0 * 67.66 / C_KM_S
    mu100 = 5.0 * math.log10(100.0 * 1e6 / 10.0)
    for model in PROXY_MODELS:
        m0 = pk_mag_at_d(model, 1e-5, 0.0)
        m100 = pk_mag_at_d(model, 100.0, z100)
        M_pk_map[model] = m0
        K100_map[model] = m100 - (m0 + mu100)
    return M_pk_map, K100_map


def synth_ab_mag(T_k: float, R_cm: float, lam_obs_cm: np.ndarray, thr: np.ndarray, ebv: float = EBV_SF11) -> float:
    c_cgs = 2.99792458e10
    lam_rest_cm = lam_obs_cm / (1.0 + Z_SN)
    al = ccm89_al_av(lam_obs_cm * 1e4, rv=3.1) * (3.1 * ebv)
    att = 10.0 ** (-0.4 * al)
    w_phot = thr * lam_obs_cm
    flam_ab = (3631.0e-23) * c_cgs / (lam_obs_cm ** 2)
    ref_phot = float(np.trapezoid(flam_ab * w_phot, lam_obs_cm))
    L_lam_rest = 4.0 * math.pi * (R_cm ** 2) * planck_flam_cgs(lam_rest_cm, T_k)
    flam_obs = (L_lam_rest / (4.0 * math.pi * (DL_CM ** 2) * (1.0 + Z_SN))) * att
    sig_phot = float(np.trapezoid(flam_obs * w_phot, lam_obs_cm))
    return -2.5 * math.log10(sig_phot / ref_phot) if sig_phot > 0 else 99.0


def boxcar_powerlaw(t: np.ndarray, t0: float, n: float, dt_exp_d: float = 200.0 / 86400.0) -> np.ndarray:
    a = np.maximum(t - 0.5 * dt_exp_d - t0, 0.0)
    b = np.maximum(t + 0.5 * dt_exp_d - t0, 0.0)
    np1 = n + 1.0
    return (np.power(b, np1) - np.power(a, np1)) / (np1 * dt_exp_d)


def msw23_appendix_a_flux_es(
    t_obs_d: np.ndarray, t0_obs: float, R_13: float, vs_85: float, M_env: float, M_core: float,
    lam_tess_cm: np.ndarray, thr_tess: np.ndarray, ab_minus_vega: float, ap_corr_mag: float = 0.0,
) -> tuple[np.ndarray, float, dict]:
    """Morag, Sapir & Waxman (2023, MNRAS 522, 2764, arXiv:2207.06179) Appendix A flux prescription
    with explicit A3, A8, A9 time-validity and T >= 0.7 eV verification."""
    f_rho = math.sqrt(M_env / M_core)
    M0 = M_env + M_core
    fM = f_rho * M0
    t_br_d = (0.86 * (R_13 ** 1.26) * (vs_85 ** (-1.13)) * (fM ** (-0.13))) / 24.0
    L_br = 3.69e42 * (R_13 ** 0.78) * (vs_85 ** 2.11) * (fM ** 0.11)
    T_br_eV = 8.19 * (R_13 ** (-0.32)) * (vs_85 ** 0.58) * (fM ** 0.03)
    t_tr_d = 19.5 * math.sqrt(M_env / max(vs_85, 0.05))
    t_07_d = 6.86 * (R_13 ** 0.56) * (vs_85 ** 0.16) * (fM ** (-0.06))
    t_min_d = (17.0 / 1440.0) * R_13
    t_max_d = min(t_07_d, 0.5 * t_tr_d)
    E_51_approx = (M0 * 1.98847e33) * ((((10.0 ** 8.5) * vs_85) / (1.05 * (f_rho ** (-0.19)))) ** 2) / 1e51

    c_cgs = 2.99792458e10
    sigma_sb = 5.670374419e-5
    lam_rest_cm = lam_tess_cm / (1.0 + Z_SN)
    al = ccm89_al_av(lam_tess_cm * 1e4, rv=3.1) * (3.1 * EBV_SF11)
    att = 10.0 ** (-0.4 * al)
    w_phot = thr_tess * lam_tess_cm
    flam_ab = (3631.0e-23) * c_cgs / (lam_tess_cm ** 2)
    ref_phot = float(np.trapezoid(flam_ab * w_phot, lam_tess_cm))

    out_es = np.zeros_like(t_obs_d, dtype=np.float64)
    t_rest = (t_obs_d - t0_obs) / (1.0 + Z_SN)
    T_min_seen = 1e9
    for i, td in enumerate(t_rest):
        if td <= 1e-4:
            continue
        tt = td / t_br_d
        L_bol = L_br * ((tt ** (-4.0 / 3.0)) + 0.9 * math.exp(-math.sqrt(2.0 * td / t_tr_d)) * (tt ** (-0.17)))
        T_eV_raw = T_br_eV * min(0.97 * (tt ** (-1.0 / 3.0)), tt ** (-0.45))
        T_min_seen = min(T_min_seen, T_eV_raw)
        T_K = max(0.7, T_eV_raw) * 11604.51812
        T_uv_K = 0.74 * T_K
        b1 = planck_flam_cgs(lam_rest_cm, T_K) / (sigma_sb * (T_K ** 4))
        b2 = planck_flam_cgs(lam_rest_cm, T_uv_K) / (sigma_sb * (T_uv_K ** 4))
        L_lam = L_bol * np.minimum(b1, b2)
        flam_obs = (L_lam / (4.0 * math.pi * (DL_CM ** 2) * (1.0 + Z_SN))) * att
        sig_p = float(np.trapezoid(flam_obs * w_phot, lam_tess_cm))
        if sig_p > 0:
            m_ab = -2.5 * math.log10(sig_p / ref_phot)
            m_vega = m_ab - ab_minus_vega - ap_corr_mag
            out_es[i] = 10.0 ** (-0.4 * (m_vega - TESS_ZP_VEGA))
    dom = dict(
        t_min_A3_d=float(t_min_d), t_07_A8_d=float(t_07_d), half_t_tr_A9_d=float(0.5 * t_tr_d),
        t_max_valid_d=float(t_max_d),
        t_rest_min_d=float(np.min(t_rest)), t_rest_max_d=float(np.max(t_rest)),
        T_min_eV=float(T_min_seen),
        all_bins_valid_A3_A8_A9=bool(float(np.min(t_rest)) > t_min_d and float(np.max(t_rest)) < t_max_d and T_min_seen >= 0.7),
    )
    return out_es, float(E_51_approx), dom


def profile_early_rise(dt: np.ndarray, fl: np.ndarray, use_boxcar: bool = True) -> dict:
    """Return full-precision fit parameters so JSON, plots, and prose never double-round."""
    m = (dt >= -7.4) & (dt <= 2.7) & np.isfinite(fl)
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

    best = (1e18, 43.5, 0.47, 0.0, 10.0)
    for lh in np.arange(39.0, 50.001, 2.0 / 60.0):
        opt = minimize_scalar(lambda nv: solve_at(-lh / 24.0, nv)[0], bounds=(0.15, 1.5), method="bounded")
        c2, c0, A = solve_at(-lh / 24.0, float(opt.x))
        if c2 < best[0]:
            best = (c2, float(lh), float(opt.x), c0, A)
    for lh in np.arange(max(39.0, best[1] - 1.5), min(50.0, best[1] + 1.5001), 0.5 / 60.0):
        opt = minimize_scalar(lambda nv: solve_at(-lh / 24.0, nv)[0], bounds=(0.15, 1.5), method="bounded")
        c2, c0, A = solve_at(-lh / 24.0, float(opt.x))
        if c2 < best[0]:
            best = (c2, float(lh), float(opt.x), c0, A)

    c2_b, lh_b, n_b, c0_b, A_b = best
    t0_b = -lh_b / 24.0
    dof = int(len(to) - 4)

    fixed = {}
    for nf in [1.0, 1.15, 2.0]:
        best_f = None
        for t0_init in [-2.2, -3.5, -5.5]:
            rf = least_squares(
                lambda p: (p[0] + p[2] * boxcar_powerlaw(to, p[1], nf) - fo) / q_sig,
                [0.0, t0_init, 5.0], bounds=([-5.0, -12.0, 0.01], [5.0, -0.8, 300.0]),
            )
            c2f = float(np.sum(rf.fun ** 2))
            if best_f is None or c2f < best_f[0]:
                best_f = (c2f, float(rf.x[0]), float(rf.x[1]), float(rf.x[2]))
        fixed[f"n={nf:.2f}"] = dict(chi2=best_f[0], delta_chi2=best_f[0] - c2_b, c0=best_f[1], t0_dt=best_f[2], A=best_f[3])

    f_disc = float(A_b * boxcar_powerlaw(np.array([0.0]), t0_b, n_b)[0])
    return dict(
        n_frames=int(len(to)), sigma_200s=q_sig,
        lead_hours=lh_b, t0_dt_tdb=t0_b,
        c0_es=c0_b, A_es=A_b, n=n_b,
        chi2=c2_b, dof=dof, red_chi2=c2_b / dof,
        flux_at_disc_es=f_disc,
        fixed_n=fixed,
    )


def bin_median(t: np.ndarray, f: np.ndarray, dt_step: float, min_n: int = 8, scale_med: float = 1.253314) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.arange(float(np.min(t)), float(np.max(t)) + dt_step, dt_step)
    bt, bf, be = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (t >= a) & (t < b) & np.isfinite(f)
        n = int(np.sum(m))
        if n < min_n:
            continue
        vals = f[m]
        med = float(np.median(vals))
        mad = float(1.4826 * np.median(np.abs(vals - med)))
        bt.append(float(np.mean(t[m])))
        bf.append(med)
        be.append(max(scale_med * mad / math.sqrt(n), 0.15))
    return np.array(bt), np.array(bf), np.array(be)


def ang_sep_arcsec(ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.radians(ra1)[:, None], np.radians(dec1)[:, None]
    r2, d2 = np.radians(ra2)[None, :], np.radians(dec2)[None, :]
    a = np.sin(0.5 * (d2 - d1)) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(0.5 * (r2 - r1)) ** 2
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * 3600.0


def logistic_eff(dm: np.ndarray, eps_max: float, k: float, dm50: float) -> np.ndarray:
    z = np.clip(k * (dm - dm50), -40.0, 40.0)
    return eps_max / (1.0 + np.exp(z))


def fit_binomial_logistic(dm: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    def nll(p):
        eps_max, k, dm50 = p
        if not (0.05 <= eps_max <= 0.99 and 0.5 <= k <= 12.0 and -4.0 <= dm50 <= 0.5):
            return 1e9
        pr = np.clip(logistic_eff(dm, eps_max, k, dm50), 1e-9, 1.0 - 1e-9)
        return -float(np.sum(y * np.log(pr) + (1.0 - y) * np.log(1.0 - pr)))

    best = None
    for init in [(0.75, 3.0, -1.7), (0.65, 2.2, -1.5), (0.85, 4.0, -2.0)]:
        r = minimize(nll, init, method="Nelder-Mead", options={"maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return tuple(float(v) for v in best.x)


def binned_step_eff(dm_eval: np.ndarray, dm_cal: np.ndarray, y_cal: np.ndarray) -> np.ndarray:
    edges = np.array([-10.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 10.0])
    rates = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        m = (dm_cal > edges[i]) & (dm_cal <= edges[i + 1])
        rates[i] = float(np.mean(y_cal[m])) if np.any(m) else (rates[i - 1] if i > 0 else 0.0)
    idx = np.clip(np.digitize(dm_eval, edges) - 1, 0, len(rates) - 1)
    return rates[idx]


def wilson_ci(k: int, n: int, z95: float = 1.959964) -> tuple[float, float]:
    p = k / max(n, 1)
    den = 1.0 + z95 * z95 / max(n, 1)
    cen = (p + z95 * z95 / (2.0 * max(n, 1))) / den
    hw = (z95 * math.sqrt((p * (1.0 - p) + z95 * z95 / (4.0 * max(n, 1))) / max(n, 1))) / den
    return max(0.0, cen - hw), min(1.0, cen + hw)


def verify_independent_3sector_clock_regression(df_p105: pd.DataFrame, df_p106: pd.DataFrame, df_p107: pd.DataFrame, df107: pd.DataFrame) -> dict:
    """Independently verify Horizons knot alignment (4,369 knots), J2000 obliquity (84381.448")
    rotation, 3-sector ecliptic projection (<= 1 ms), FFI_FILE uniqueness, row counts, and QUALITY==0."""
    hdr_eq = (INP / "horizons_tess_icrf_header.txt").read_text(encoding="utf-8")
    hdr_ec = (INP / "horizons_tess_ecliptic_header.txt").read_text(encoding="utf-8")
    assert "ICRF" in hdr_eq and "Ecliptic" not in hdr_eq.split("Reference frame")[1][:60]
    assert "Ecliptic" in hdr_ec

    df_eq = pd.read_csv(INP / "horizons_tess_icrf_s105_s107.csv")
    df_ec = pd.read_csv(INP / "horizons_tess_ecliptic_s105_s107.csv")
    jds_eq = df_eq["jd_tdb"].to_numpy(dtype=np.float64)
    jds_ec = df_ec["jd_tdb"].to_numpy(dtype=np.float64)
    assert len(jds_eq) == len(jds_ec) == 4369
    assert float(np.max(np.abs(jds_eq - jds_ec))) < 1e-9

    xyz_eq = df_eq[["x_km", "y_km", "z_km"]].to_numpy(dtype=np.float64)
    xyz_ec = df_ec[["x_km", "y_km", "z_km"]].to_numpy(dtype=np.float64)
    c, s = math.cos(EPS_J2000_RAD), math.sin(EPS_J2000_RAD)
    xyz_rot = np.column_stack([xyz_ec[:, 0], c * xyz_ec[:, 1] - s * xyz_ec[:, 2], s * xyz_ec[:, 1] + c * xyz_ec[:, 2]])
    max_vec_diff_km = float(np.max(np.abs(xyz_rot - xyz_eq)))
    assert max_vec_diff_km < 1e-4

    # Verify exact row counts, unique FFI_FILE keys, QUALITY == 0, and S107 1-frame PCA-vs-PRF join!
    assert len(df_p105) == 9372 and len(df_p106) == 9437 and len(df_p107) == 9970 and len(df107) == 9969
    for nm, dfx in [("S105", df_p105), ("S106", df_p106), ("S107", df_p107), ("S107_PRF", df107)]:
        assert dfx["ffi_file"].nunique() == len(dfx), f"Duplicate FFI_FILE in {nm}"
        assert bool((dfx["quality"] == 0).all()), f"Non-zero QUALITY in {nm}"
    diff_keys = sorted(set(df_p107["ffi_file"].astype(str)) - set(df107["ffi_file"].astype(str)))
    assert diff_keys == ["tess2026238174548-s0107-2-4-0309-s_ffi"]
    assert len(set(df107["ffi_file"].astype(str)) - set(df_p107["ffi_file"].astype(str))) == 0

    ra_r, dec_r = math.radians(RA_TNS), math.radians(DEC_TNS)
    nx, ny, nz = math.cos(dec_r) * math.cos(ra_r), math.cos(dec_r) * math.sin(ra_r), math.sin(dec_r)
    n_ecl = np.array([nx, c * ny + s * nz, -s * ny + c * nz], dtype=np.float64)
    sp_lt = CubicSpline(jds_ec, (xyz_ec @ n_ecl) / C_KM_S)

    per_sec = {}
    max_all_us = 0.0
    for sec, dfp in [("S105", df_p105), ("S106", df_p106), ("S107", df_p107)]:
        t_sc_jd = 2457000.0 + dfp["btjd_tesscut_raw"].to_numpy(dtype=np.float64) - dfp["timecorr_d"].to_numpy(dtype=np.float64)
        t_indep = (t_sc_jd - 2457000.0) + sp_lt(t_sc_jd) / 86400.0
        diff_us = float(np.max(np.abs(t_indep - dfp["btjd_tdb_icrf"].to_numpy(dtype=np.float64))) * 86400.0 * 1e6)
        assert diff_us < 1000.0, f"{sec} clock regression diff {diff_us} us >= 1 ms!"
        max_all_us = max(max_all_us, diff_us)
        corr_s = (dfp["btjd_tdb_icrf"].to_numpy(dtype=np.float64) - dfp["btjd_tesscut_raw"].to_numpy(dtype=np.float64)) * 86400.0
        per_sec[sec] = dict(
            n_rows_verified=int(len(dfp)),
            max_diff_us=float(diff_us),
            icrf_shift_range_sec=[float(np.min(corr_s)), float(np.max(corr_s))],
        )
    return dict(
        j2000_obliquity_arcsec=84381.448,
        n_horizons_epochs=int(len(jds_ec)),
        max_obliquity_vector_diff_km=max_vec_diff_km,
        max_3sector_projection_diff_us=float(max_all_us),
        tolerance_ms=1.0,
        unique_ffi_keys_verified=True,
        all_retained_quality_zero=True,
        by_sector=per_sec,
    )


def compute_pillar1(flts: dict) -> dict:
    s7a = json.loads((INP / "step7a_clock_and_filters.json").read_text(encoding="utf-8"))
    s8a = json.loads((INP / "step8a_aaoq_reextract_v4.json").read_text(encoding="utf-8"))
    s8b = json.loads((INP / "step8b_aaoq_physics_and_precursors_v4.json").read_text(encoding="utf-8"))
    host_m = json.loads((INP / "sn2026aaoq_host_photometry.json").read_text(encoding="utf-8"))

    df107 = pd.read_parquet(INP / "sn2026aaoq_s107_all_extractions_icrf.parquet")
    df_p107 = pd.read_parquet(INP / "sn2026aaoq_s107_pca_icrf.parquet")
    df_p106 = pd.read_parquet(INP / "sn2026aaoq_s106_pca_icrf.parquet")
    df_p105 = pd.read_parquet(INP / "sn2026aaoq_s105_pca_icrf.parquet")

    clock_reg = verify_independent_3sector_clock_regression(df_p105, df_p106, df_p107, df107)

    dt = df107["dt_goto_tdb"].to_numpy()
    fit_cols = profile_early_rise(dt, df107["flux_spoc_cols"].to_numpy(), use_boxcar=True)
    fit_cols_inst = profile_early_rise(dt, df107["flux_spoc_cols"].to_numpy(), use_boxcar=False)
    fit_plane = profile_early_rise(dt, df107["flux_spoc_plane"].to_numpy(), use_boxcar=True)
    fit_pca = profile_early_rise(df_p107["dt_goto_tdb"].to_numpy(), df_p107["flux_pca_psf"].to_numpy(), use_boxcar=True)
    fit_raw = profile_early_rise(dt, df107["flux_raw_3x3_corr"].to_numpy(), use_boxcar=True)

    # Validate exact bootstrap block lengths & keys BEFORE any figure/JSON emission!
    bb_all = s8b["gap_aware_block_bootstrap"]
    expect_bb = {f"blk_{k}_cadences_{k * 200 // 60}min": k for k in (6, 36, 108, 216)}
    if bb_all.keys() != expect_bb.keys() or any(
        type(bb_all[key]["block_cadences"]) is not int or bb_all[key]["block_cadences"] != k
        for key, k in expect_bb.items()
    ):
        raise ValueError("Unexpected bootstrap block size or label")
    all_sd_leads = [float(v["sd_lead_hours"]) for v in bb_all.values()]
    all_sd_ns = [float(v["sd_n"]) for v in bb_all.values()]
    boot_extrema = dict(
        n_block_sizes=len(bb_all),
        min_sd_lead_hours=min(all_sd_leads),
        max_sd_lead_hours=max(all_sd_leads),
        min_sd_n=min(all_sd_ns),
        max_sd_n=max(all_sd_ns),
    )

    # UNIFIED Primary Onset Inventory computed DIRECTLY from unrounded primary fit (43.21667 h)
    btjd_goto_tdb = float(s7a["ground_epochs_tdb"]["goto_discovery"]["btjd_tdb"])
    t_onset_primary_btjd = btjd_goto_tdb + fit_cols["t0_dt_tdb"]
    t_cat = np.concatenate([
        df_p105["btjd_tdb_icrf"].to_numpy(dtype=np.float64),
        df_p106["btjd_tdb_icrf"].to_numpy(dtype=np.float64),
        df_p107["btjd_tdb_icrf"].to_numpy(dtype=np.float64),
    ])
    n_pre_on = int(np.sum(t_cat < t_onset_primary_btjd))
    max_gap_all_h = float(np.max(np.diff(t_cat)) * 24.0)
    m_24h = (t_cat >= t_onset_primary_btjd - 1.0) & (t_cat <= t_onset_primary_btjd + 1.0)
    max_step_pm24h_s = float(np.max(np.diff(t_cat[m_24h])) * 86400.0)
    baseline_inv = dict(
        primary_onset_reference_lead_hours=float(fit_cols["lead_hours"]),
        primary_onset_btjd_tdb=float(t_onset_primary_btjd),
        primary_onset_approx_utc_geo="2026-09-02T19:32:37",
        total_retained_cadences=int(len(t_cat)),
        total_span_days=float(t_cat[-1] - t_cat[0]),
        pre_discovery_span_days=float(btjd_goto_tdb - t_cat[0]),
        pre_onset_span_days=float(t_onset_primary_btjd - t_cat[0]),
        n_cadences_pre_onset=n_pre_on,
        nominal_cadence_days_pre_onset=float(n_pre_on * 200.0 / 86400.0),
        effective_integration_days_pre_onset=float(n_pre_on * 158.4 / 86400.0),
        max_gap_across_3sectors_hours=float(max_gap_all_h),
        max_cadence_step_within_pm24h_of_onset_sec=float(max_step_pm24h_s),
    )

    # Morag, Sapir & Waxman (2023) Appendix A on IDENTICAL time-valid 2-hr bins (t >= -1.60 d, N=51)
    ab_minus_vega = float(flts["ab_minus_vega_heasarc"])
    ap_corr_7x7 = float(s8a["prf_enclosed_fractions"]["ap_corr_7x7_mag"])
    lam_t, thr_t = flts["tess"]

    fc = df107["flux_spoc_cols"].to_numpy()
    fc = fc - float(np.median(fc[(dt >= -7.0) & (dt <= -2.2)]))
    m_sw = (dt >= -3.0) & (dt <= 2.75)
    bt2, bf2, be2_med = bin_median(dt[m_sw], fc[m_sw], 2.0 / 24.0, min_n=10, scale_med=1.253314)
    _, _, be2_raw = bin_median(dt[m_sw], fc[m_sw], 2.0 / 24.0, min_n=10, scale_med=1.0)

    m_val = bt2 >= -1.60
    tv, fv = bt2[m_val], bf2[m_val]
    ev_med = be2_med[m_val]
    ev_med_5 = np.sqrt(ev_med ** 2 + (0.05 * np.maximum(fv, 1.0)) ** 2)
    ev_raw = be2_raw[m_val]

    def run_msw_suite(err_arr: np.ndarray, ap_c: float, include_extra: bool = False) -> tuple[dict, dict]:
        r_pl = least_squares(
            lambda p: (p[1] * np.where(tv > p[0], np.power(np.maximum(tv - p[0], 0.0), p[2]), 0.0) - fv) / err_arr,
            [-1.83, 10.0, 0.47], bounds=([-2.2, 0.5, 0.15], [-1.62, 100.0, 1.5]),
        )
        c2_pl = float(np.sum(r_pl.fun ** 2))
        out = dict(
            n_valid_bins=int(len(tv)),
            empirical_t0_bounds_dt=[-2.20, -1.62],
            primary_msw23_t0_bounds_dt=[-2.05, -1.70],
            powerlaw_2h=dict(t0_dt=float(r_pl.x[0]), A=float(r_pl.x[1]), n=float(r_pl.x[2]), chi2=c2_pl, nominal_dof=int(len(tv) - 3)),
        )
        px_map = {"pl": r_pl.x}
        specs = [("msw23_ordinary_vs_le_2p0", -2.05, 6.96, 2.0), ("msw23_extreme_vs_le_3p5", -2.05, 6.96, 3.5)]
        if include_extra:
            specs += [
                ("msw23_hydro_bound_vs_le_1p897_R_le_6p957", -2.05, 6.957, 6.0 / math.sqrt(10.0)),
                ("msw23_prior_sens_t0_ge_m2p20_vs_le_2p0", -2.20, 6.96, 2.0),
                ("msw23_prior_sens_t0_ge_m2p20_vs_le_3p5", -2.20, 6.96, 3.5),
            ]
        for vtag, t0_lo, r_hi, vmax in specs:
            best_m = None
            for init in [[-1.85, min(5.5, r_hi), min(1.8, vmax), 8.0, 3.0], [-2.00, r_hi * 0.98, vmax * 0.95, 10.0, 5.0]]:
                rm = least_squares(
                    lambda p: (msw23_appendix_a_flux_es(tv, p[0], p[1], p[2], p[3], p[4], lam_t, thr_t, ab_minus_vega, ap_c)[0] - fv) / err_arr,
                    init, bounds=([t0_lo, 1.5, 0.5, 2.0, 1.0], [-1.70, r_hi, vmax, 12.0, 8.0]),
                )
                c2m = float(np.sum(rm.fun ** 2))
                if best_m is None or c2m < best_m[0]:
                    best_m = (c2m, rm.x)
            c2m, px = best_m
            _, E51, dom = msw23_appendix_a_flux_es(tv, px[0], px[1], px[2], px[3], px[4], lam_t, thr_t, ab_minus_vega, ap_c)
            assert dom["all_bins_valid_A3_A8_A9"], f"MSW23 A3/A8/A9 domain violation on {vtag}: {dom}"
            px_map[vtag] = px
            out[vtag] = dict(
                t0_bounds_dt=[t0_lo, -1.70],
                t0_dt=float(px[0]), R_13=float(px[1]), R_rsun=float(px[1] * 1e13 / 6.957e10),
                vs_85=float(px[2]), M_env_Msun=float(px[3]), M_core_Msun=float(px[4]),
                f_rho=math.sqrt(float(px[3]) / float(px[4])), E_51_approx_A10=float(E51),
                chi2=c2m, delta_chi2_vs_pl=c2m - c2_pl,
                domain_check=dom,
            )
        return out, px_map

    msw_med, px_med = run_msw_suite(ev_med, ap_corr_7x7, include_extra=True)
    msw_med_5, _ = run_msw_suite(ev_med_5, ap_corr_7x7, include_extra=False)
    msw_raw_cmp, _ = run_msw_suite(ev_raw, 0.0, include_extra=False)

    # Conditional 2-Band Color MC separating TRUE ANALYTIC RJ limit (-0.717657 AB) from 250 kK grid cap (-0.700390 AB)
    lam_g, thr_g = flts["goto"]
    f_disc = fit_cols["flux_at_disc_es"]
    t_ab_raw = TESS_ZP_VEGA - 2.5 * math.log10(f_disc) + ab_minus_vega
    t_ab_corr = t_ab_raw + ap_corr_7x7
    rj_analytic = float(flts["rj_analytic_goto_minus_tess_ab"])

    T_grid_250k = np.geomspace(5000.0, 2.5e5, 350)
    col_250k = np.array([synth_ab_mag(float(Tk), 1e14, lam_g, thr_g, 0.0) - synth_ab_mag(float(Tk), 1e14, lam_t, thr_t, 0.0) for Tk in T_grid_250k])
    mt_250k = np.array([synth_ab_mag(float(Tk), 1e14, lam_t, thr_t, 0.0) for Tk in T_grid_250k])
    grid_250k_cap = float(col_250k[-1])

    T_grid_ext = np.geomspace(5000.0, 1.0e11, 800)
    col_ext = np.array([synth_ab_mag(float(Tk), 1e14, lam_g, thr_g, 0.0) - synth_ab_mag(float(Tk), 1e14, lam_t, thr_t, 0.0) for Tk in T_grid_ext])
    mt_ext = np.array([synth_ab_mag(float(Tk), 1e14, lam_t, thr_t, 0.0) for Tk in T_grid_ext])

    k_goto = (synth_ab_mag(25000.0, 1e14, lam_g, thr_g, EBV_SF11) - synth_ab_mag(25000.0, 1e14, lam_g, thr_g, 0.0)) / EBV_SF11
    k_tess = (synth_ab_mag(25000.0, 1e14, lam_t, thr_t, EBV_SF11) - synth_ab_mag(25000.0, 1e14, lam_t, thr_t, 0.0)) / EBV_SF11

    color_mc = dict(
        tess_ab_raw_7x7=float(t_ab_raw), tess_ab_total_apcorr=float(t_ab_corr),
        goto_l_ab=17.43,
        analytic_rayleigh_jeans_limit_ab=float(rj_analytic),
        finite_grid_250kK_ceiling_ab=float(grid_250k_cap),
        ccm89_coeffs_at_25kK=dict(A_L_over_EBV=float(k_goto), A_T_over_EBV=float(k_tess)),
        time_prior_used_hours=dict(mean=float(fit_cols["lead_hours"]), sd=0.65, caveat="Primary optical onset lead; optical onset is an uncertain proxy for expansion age."),
        scenarios={},
    )
    for extra_sd in [0.05, 0.10]:
        rng = np.random.default_rng(20261218 + int(extra_sd * 1000))
        N_mc = 50_000
        ebv_s = np.maximum(0.0, rng.normal(EBV_SF11, 0.002, size=N_mc))
        f_g_s = np.maximum(1e-12, (10.0 ** (-0.4 * 17.43)) * (10.0 ** (-0.4 * rng.normal(0.0, 0.02, size=N_mc))) + rng.normal(0.0, 0.10 * (10.0 ** (-0.4 * 18.70)), size=N_mc))
        mg_s = -2.5 * np.log10(f_g_s)
        mt_s = t_ab_corr + rng.normal(0.0, 0.08, size=N_mc) + rng.normal(0.0, extra_sd, size=N_mc)
        col_int = (mg_s - k_goto * ebv_s) - (mt_s - k_tess * ebv_s)
        dL_sc = np.maximum(0.5, 1.0 + rng.normal(0.0, 300.0 / (C_KM_S * Z_SN), size=N_mc))
        lead_s = np.maximum(20.0, rng.normal(fit_cols["lead_hours"], 0.65, size=N_mc))

        m_no_sol = col_int <= rj_analytic
        m_gt_250k = (col_int > rj_analytic) & (col_int <= grid_250k_cap)
        m_in_250k = (col_int > grid_250k_cap) & (col_int < float(col_250k[0]))
        m_ext_fin = (col_int > rj_analytic) & (col_int < float(col_ext[0]))

        def summarize_subset(mask: np.ndarray, tg: np.ndarray, cg: np.ndarray, mtg: np.ndarray) -> dict:
            T_f = np.interp(col_int[mask], cg[::-1], tg[::-1])
            mt_uf = np.interp(T_f, tg, mtg)
            R_14 = dL_sc[mask] * (10.0 ** ((mt_uf - (mt_s[mask] - k_tess * ebv_s[mask])) / 5.0))
            L_43 = (4.0 * math.pi * ((R_14 * 1e14) ** 2) * 5.670374419e-5 * (T_f ** 4)) / 1e43
            v_f = (R_14 * 1e14 / ((lead_s[mask] * 3600.0) / (1.0 + Z_SN))) / 1e5
            return dict(
                n_included=int(np.sum(mask)),
                T_kK_16_50_84=[float(np.percentile(T_f, q)) / 1e3 for q in (16, 50, 84)],
                R_1e14cm_16_50_84=[float(np.percentile(R_14, q)) for q in (16, 50, 84)],
                L_1e43_16_50_84=[float(np.percentile(L_43, q)) for q in (16, 50, 84)],
                R_over_trest_kms_16_50_84=[float(np.percentile(v_f, q)) for q in (16, 50, 84)],
            )

        color_mc["scenarios"][f"extra_sd_{extra_sd:.2f}mag"] = dict(
            n_draws=N_mc,
            no_finite_solution_analytic_rj_count=int(np.sum(m_no_sol)),
            no_finite_solution_analytic_rj_pct=float(np.mean(m_no_sol)) * 100.0,
            finite_above_250kK_grid_cap_count=int(np.sum(m_gt_250k)),
            finite_above_250kK_grid_cap_pct=float(np.mean(m_gt_250k)) * 100.0,
            outside_5k_250kK_grid_total_pct=float(1.0 - np.mean(m_in_250k)) * 100.0,
            grid_censored_5k_250kK=summarize_subset(m_in_250k, T_grid_250k, col_250k, mt_250k),
            extended_inversion_up_to_1e11K=summarize_subset(m_ext_fin, T_grid_ext, col_ext, mt_ext),
        )

    # Recompute & verify ALL 150 known-window precursor decisions directly from ledger CSV!
    pre_df = pd.read_csv(INP / "sn2026aaoq_precursor_epoch_ledger.csv")
    assert len(pre_df) == 150
    recomp_rec = (pre_df["n_frames_in_window"] >= 30) & (pd.to_numeric(pre_df["window_excess_med_es"], errors="coerce").fillna(-1e9) >= pre_df["threshold_es"])
    assert bool((recomp_rec == pre_df["recovered"]).all()), "Precursor ledger decision mismatch!"
    pre_counts = {}
    for dur in [1.0, 5.0]:
        dk = f"{int(dur)}d"
        pre_counts[dk] = {}
        for sec in ["S105", "S106", "S107"]:
            sub_p = pre_df[(pre_df["sector"] == sec) & (pre_df["duration_d"] == dur)]
            pre_counts[dk][sec] = [int(sub_p[sub_p["amplitude_es"] == a]["recovered"].sum()) for a in [1.0, 2.0, 3.0, 5.0, 8.0]]
    assert pre_counts["1d"] == {"S105": [0, 0, 2, 4, 4], "S106": [0, 3, 3, 3, 3], "S107": [4, 4, 4, 4, 5]}
    assert pre_counts["5d"] == {"S105": [0, 0, 2, 4, 5], "S106": [0, 1, 4, 4, 5], "S107": [4, 4, 4, 4, 4]}

    return dict(
        object_name="SN 2026aaoq",
        aliases=["GOTO26itj", "ATLAS26kvb"],
        current_tns_coords=dict(ra_deg=RA_TNS, dec_deg=DEC_TNS, sexagesimal="01:21:32.897, -37:14:39.28", source="AT-report 322451 (ATLAS)"),
        z=Z_SN, dL_mpc_planck18=float(DL_MPC), dist_mod=float(MU_SN), ebv_sf11=EBV_SF11,
        filter_calibration=dict(heasarc_tess_v2_ab_minus_vega=float(ab_minus_vega), heasarc_tess_v2_pivot_nm=float(flts["pivot_nm_heasarc"]), local_field_star_zp=s8a["local_field_star_zp"], prf_enclosed_fractions=s8a["prf_enclosed_fractions"]),
        clock_and_ground_epochs_tdb=dict(
            horizons_frame=s7a["horizons_frame"],
            independent_3sector_ecliptic_regression=clock_reg,
            sector_shifts_sec=s8a["sectors"],
            s107_pca_vs_prf_mask_diff=s8a["s107_pca_vs_prf_mask_diff"],
            ground_epochs_tdb=s7a["ground_epochs_tdb"],
        ),
        baseline_inventory=baseline_inv,
        host=host_m,
        sky_and_neighbor_diagnostics=s8a["sky_and_neighbor_diagnostics"],
        matched_window_centroid={k: v for k, v in s8a["matched_window_centroid"].items() if "7x7" not in k},
        controls_and_nulls=s8a["controls_and_nulls"],
        skybot_tess_detailed=s8a["skybot_tess_detailed"],
        early_rise_alternative_extractions=dict(
            spoc_prf_cols_boxcar=fit_cols,
            spoc_prf_cols_instant=fit_cols_inst,
            spoc_prf_plane_boxcar=fit_plane,
            pca8_ridge_boxcar=fit_pca,
            raw_3x3_apcorr_boxcar=fit_raw,
        ),
        simultaneous_7param_pulse_test=s8b["simultaneous_7param_pulse_test"],
        gap_aware_block_bootstrap=bb_all,
        bootstrap_extrema=boot_extrema,
        per_reduction_6h_block_bootstrap=s8b["per_reduction_6h_block_bootstrap"],
        baseline_stress_tests=s8b["baseline_stress_tests"],
        msw23_valid_domain_comparison=dict(
            valid_t_min_dt_tdb=-1.60,
            msw23_simulation_bounds_note="MSW23 Section 3.2 simulated v_s* <= 6e8 cm/s (vs_85 <= 1.89737) and E <= 1e52 erg; BOTH primary winning fits (vs_85 = 2.0 and 3.5) exceed the simulated velocity ceiling, and the v <= 3.5 fit also exceeds the energy ceiling.",
            scaled_median_err_apcorr=msw_med,
            scaled_median_err_plus_5pct=msw_med_5,
            raw_mad_err_no_apcorr=msw_raw_cmp,
        ),
        conditional_2band_color_mc=color_mc,
        precursor_raw_cube_transfer=s8b["precursor_raw_cube_transfer"],
        precursor_epoch_ledger_rows=int(len(pre_df)),
        precursor_verified_counts_out_of_5=pre_counts,
        preliminary_ccsn_selection_note=s8a["preliminary_ccsn_selection_note"],
        _plot_cache=dict(
            df107=df107, df_p107=df_p107, df_p106=df_p106, df_p105=df_p105,
            bt2=bt2, bf2=bf2, be2_med=be2_med, px_med=px_med,
            stamp_aq=np.array(s8a["matched_window_centroid"]["stamp_7x7_es"], dtype=np.float64),
            xc_rel=s8a["matched_window_centroid"]["xc_rel"], yc_rel=s8a["matched_window_centroid"]["yc_rel"],
        ),
    )


def compute_pillar2(flts: dict) -> tuple[dict, pd.DataFrame]:
    df_s2 = pd.read_csv(INP / "strike2_blind_results.csv")
    df54 = pd.read_csv(INP / "prior_skydex_54_distinct_centers.csv")
    df_inj = pd.read_csv(INP / "stratified_576_spoc_injrec_trials.csv")
    df_null24 = pd.read_csv(INP / "stratified_24_untreated_checks.csv")
    cal24_mf = pd.read_csv(INP / "stratified_24cubes_manifest.csv")
    prf_mf = json.loads((INP / "spoc_prf_24cubes_sha256_manifest.json").read_text(encoding="utf-8"))

    def norm_n(s): return str(s).upper().replace(" ", "").replace("-", "").replace("_", "")
    name_ov = sorted(set(df_s2["host"].map(norm_n)) & set(df54["galaxy"].map(norm_n)))
    sep_mat = ang_sep_arcsec(df_s2["ra"].to_numpy(dtype=np.float64), df_s2["dec"].to_numpy(dtype=np.float64), df54["ra"].to_numpy(dtype=np.float64), df54["dec"].to_numpy(dtype=np.float64))
    min_i, min_j = np.unravel_index(int(np.argmin(sep_mat)), sep_mat.shape)
    min_sep = float(sep_mat[min_i, min_j])
    coord_ov = int(np.sum(np.min(sep_mat, axis=1) < 120.0))

    sep_int = ang_sep_arcsec(df_s2["ra"].to_numpy(dtype=np.float64), df_s2["dec"].to_numpy(dtype=np.float64), df_s2["ra"].to_numpy(dtype=np.float64), df_s2["dec"].to_numpy(dtype=np.float64))
    np.fill_diagonal(sep_int, 1e9)
    min_int = float(np.min(sep_int))

    act = df_s2[df_s2["on_silicon"] == True].copy()
    rej = df_s2[df_s2["on_silicon"] != True].copy()
    act["sector_group"] = np.where(act["sector"] == 111, "half_s111", "full_or_long")
    act["mweg"] = act["Mstar_1e10"] / M_MW_1E10
    act["z_approx"] = act["dL_mpc"] * 67.66 / C_KM_S
    act["base_yr_obs"] = act["baseline_d"] / 365.25
    act["base_yr_src"] = act["baseline_d"] / (365.25 * (1.0 + act["z_approx"]))
    act["mu"] = 5.0 * np.log10(act["dL_mpc"] * 1e6 / 10.0)

    m = np.ones(len(act), dtype=bool)
    cut_flow = [("active_on_silicon", int(np.sum(m)))]
    for label, cond in [
        ("n_ctrl_eq_8", act["n_ctrl"].to_numpy() == 8),
        ("mf_snr_ge_6p5", act["mf_snr"].to_numpy() >= 6.5),
        ("n_consec_ge_3", act["n_consec"].to_numpy() >= 3),
        ("peak_global_snr_ge_4p5", act["peak_global_snr"].to_numpy() >= 4.5),
        ("min_pre_snr_gt_m3", act["min_pre_snr"].to_numpy() > -3.0),
        ("min_gap_dist_ge_0p40", act["min_gap_dist_d"].to_numpy() >= 0.40),
        ("recur_max_lt_0p45", act["recur_max"].to_numpy() < 0.45),
        ("ctrl_contrast_gt_2p5x", act["t_win_snr"].to_numpy() > 2.5 * np.maximum(1.5, act["max_abs_ctrl_snr"].to_numpy())),
        ("centroid_offset_and_drift", (act["offset_px"].to_numpy() < 1.1) & (act["drift_px"].to_numpy() < 0.75)),
    ]:
        m = m & cond
        cut_flow.append((label, int(np.sum(m))))

    M_pk_map, K100_map = compute_proxy_Mpk_and_K100(flts)

    n_boot = 1000
    curves = {}
    curves_raw = {}
    rates = {}

    full_cubes = sorted(df_inj[df_inj["sector_group"] == "full_or_long"]["host"].unique())
    s111_cubes = sorted(df_inj[df_inj["sector_group"] == "half_s111"]["host"].unique())
    strata_full = {
        st: sorted(cal24_mf[cal24_mf["stratum"] == st]["host"].unique())
        for st in ["full_near_le45", "full_far_gt45", "long_s97_98"]
    }

    rng_2g = np.random.default_rng(20261225)
    rng_4s = np.random.default_rng(20261225)

    for model in PROXY_MODELS:
        M0, k100 = M_pk_map[model], K100_map[model]
        act[f"pk_{model}"] = M0 + act["mu"] + k100 * (act["dL_mpc"] / 100.0)
        act[f"dm_{model}"] = act[f"pk_{model}"] - act["lim5_tmag"]
        curves[model] = {}
        curves_raw[model] = {}
        eff_nom = np.zeros(len(act))
        eff_step = np.zeros(len(act))
        boot2_T = np.zeros(n_boot)
        boot4_T = np.zeros(n_boot)

        for sg, cube_names in [("full_or_long", full_cubes), ("half_s111", s111_cubes)]:
            cal = df_inj[(df_inj["sector_group"] == sg) & (df_inj["model"] == model)]
            dm_c = cal["delta_mag_intrinsic"].to_numpy(dtype=np.float64)
            y_c = cal["truth_recovered"].to_numpy(dtype=np.float64)
            eps_max, k, dm50 = fit_binomial_logistic(dm_c, y_c)
            curves_raw[model][sg] = (eps_max, k, dm50)

            mask_g = (act["sector_group"] == sg).to_numpy()
            dm_g = act.loc[mask_g, f"dm_{model}"].to_numpy(dtype=np.float64)
            base_g = act.loc[mask_g, "base_yr_src"].to_numpy(dtype=np.float64)
            mweg_g = act.loc[mask_g, "mweg"].to_numpy(dtype=np.float64)

            eff_nom[mask_g] = logistic_eff(dm_g, eps_max, k, dm50)
            eff_step[mask_g] = binned_step_eff(dm_g, dm_c, y_c)

            by_cube = {cn: (cal[cal["host"] == cn]["delta_mag_intrinsic"].to_numpy(dtype=np.float64), cal[cal["host"] == cn]["truth_recovered"].to_numpy(dtype=np.float64)) for cn in cube_names}
            n_c = len(cube_names)
            for bi in range(n_boot):
                draw_2 = rng_2g.integers(0, n_c, size=n_c)
                dm_b2 = np.concatenate([by_cube[cube_names[ci]][0] for ci in draw_2])
                y_b2 = np.concatenate([by_cube[cube_names[ci]][1] for ci in draw_2])
                em2, k2, d502 = fit_binomial_logistic(dm_b2, y_b2)
                boot2_T[bi] += float(np.sum(mweg_g * base_g * logistic_eff(dm_g, em2, k2, d502)))

                if sg == "full_or_long":
                    d_list, y_list = [], []
                    for st_k in ["full_near_le45", "full_far_gt45", "long_s97_98"]:
                        sc = strata_full[st_k]
                        idx_s = rng_4s.integers(0, len(sc), size=len(sc))
                        for ci in idx_s:
                            d_list.append(by_cube[sc[ci]][0])
                            y_list.append(by_cube[sc[ci]][1])
                    em4, k4, d504 = fit_binomial_logistic(np.concatenate(d_list), np.concatenate(y_list))
                    boot4_T[bi] += float(np.sum(mweg_g * base_g * logistic_eff(dm_g, em4, k4, d504)))
                else:
                    boot4_T[bi] += float(np.sum(mweg_g * base_g * logistic_eff(dm_g, em2, k2, d502)))

            edges = [-5.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 4.0]
            emp_bins = []
            for a, b in zip(edges[:-1], edges[1:]):
                mb = (dm_c > a) & (dm_c <= b)
                nb = int(np.sum(mb))
                if nb == 0:
                    continue
                kb = int(np.sum(y_c[mb]))
                lo, hi = wilson_ci(kb, nb)
                emp_bins.append(dict(dm_lo=a, dm_hi=b, dm_mid=float(np.mean(dm_c[mb])), k=kb, n=nb, eff=kb / nb, wilson95_lo=lo, wilson95_hi=hi))

            curves[model][sg] = dict(
                n_cubes=n_c, n_trials=int(len(dm_c)),
                n_raw_pass=int(cal["raw_blind_pass"].sum()),
                n_truth_recovered=int(np.sum(y_c)),
                eps_max=float(eps_max), k=float(k), dm50=float(dm50),
                empirical_bins=emp_bins,
            )

        act[f"eff_{model}"] = eff_nom
        w_mweg = act["mweg"].to_numpy() * act["base_yr_src"].to_numpy() * eff_nom
        T_gal = float(np.sum(act["base_yr_src"].to_numpy() * eff_nom))
        T_mweg = float(np.sum(w_mweg))
        T_mweg_step = float(np.sum(act["mweg"].to_numpy() * act["base_yr_src"].to_numpy() * eff_step))
        wn = w_mweg / max(T_mweg, 1e-12)
        n_eff = float(1.0 / np.sum(wn ** 2)) if T_mweg > 0 else 0.0
        top_i = int(np.argmax(wn))
        top_host = str(act.iloc[top_i]["host"])
        top_share_pct = float(wn[top_i] * 100.0)
        s111_mask = (act["sector_group"] == "half_s111").to_numpy()
        s111_share_pct = float(np.sum(w_mweg[s111_mask]) / max(T_mweg, 1e-12) * 100.0)
        T_no_s111 = float(np.sum(w_mweg[~s111_mask]))

        dm_all = act[f"dm_{model}"].to_numpy()
        m_extrap = (dm_all < -3.50) | (dm_all > 0.25)
        n_extrap = int(np.sum(m_extrap))
        extrap_share_pct = float(np.sum(w_mweg[m_extrap]) / max(T_mweg, 1e-12) * 100.0)

        T2_p05, T2_p16, T2_p84 = [float(np.percentile(boot2_T, q)) for q in (5, 16, 84)]
        T4_p05, T4_p16, T4_p84 = [float(np.percentile(boot4_T, q)) for q in (5, 16, 84)]
        R95_nom = POISSON_95_ZERO / T_mweg
        R95_step = POISSON_95_ZERO / max(T_mweg_step, 1e-9)
        R95_2g_p05 = POISSON_95_ZERO / max(T2_p05, 1e-9)
        R95_4s_p05 = POISSON_95_ZERO / max(T4_p05, 1e-9)
        R95_no_s111 = POISSON_95_ZERO / max(T_no_s111, 1e-9)

        ngc_fix, ngc_scl = 0.0, 0.0
        m1316 = act["host"] == "NGC1316"
        if m1316.any():
            r13 = act[m1316].iloc[0]
            d_trgb = 18.8
            z_trgb = d_trgb * 67.66 / C_KM_S
            base_trgb = float(r13["baseline_d"]) / (365.25 * (1.0 + z_trgb))
            mu_trgb = 5.0 * math.log10(d_trgb * 1e6 / 10.0)
            dm_trgb = M0 + mu_trgb + k100 * (d_trgb / 100.0) - float(r13["lim5_tmag"])
            em_u, k_u, d50_u = curves_raw[model]["full_or_long"]
            e_trgb = float(logistic_eff(np.array([dm_trgb]), em_u, k_u, d50_u)[0])
            w_old = float(r13["mweg"] * r13["base_yr_src"] * r13[f"eff_{model}"])
            w_new_fix = float(r13["mweg"] * base_trgb * e_trgb)
            w_new_scl = float(r13["mweg"] * ((d_trgb / float(r13["dL_mpc"])) ** 2) * base_trgb * e_trgb)
            ngc_fix = float(T_mweg - w_old + w_new_fix)
            ngc_scl = float(T_mweg - w_old + w_new_scl)

        rates[model] = dict(
            M_pk_vega_z0=float(M0), M_pk_ab_z0=float(M0 + flts["ab_minus_vega_heasarc"]), kcorr_100mpc=float(k100),
            T_ctrl_gal_yr_src=float(T_gal),
            T_ctrl_mweg_yr_src=float(T_mweg),
            T_ctrl_mweg_yr_2group_16_84=[T2_p16, T2_p84],
            T_ctrl_mweg_yr_4stratum_16_84=[T4_p16, T4_p84],
            T_ctrl_mweg_yr_step=float(T_mweg_step),
            n_fields_outside_trial_range_m3p50_p0p25=n_extrap,
            extrapolation_exposure_share_pct=float(extrap_share_pct),
            host_leverage_neff=float(n_eff),
            top_host=top_host, top_host_share_pct=float(top_share_pct),
            s111_exposure_share_pct=float(s111_share_pct),
            R95_mweg_yr_conditional=float(R95_nom),
            R95_mweg_yr_step_check=float(R95_step),
            R95_mweg_yr_2group_p05_sens=float(R95_2g_p05),
            R95_mweg_yr_4stratum_p05_sens=float(R95_4s_p05),
            R95_mweg_yr_drop_s111_leverage=float(R95_no_s111),
            R95_vol_gpc3_yr_conditional=float(R95_nom * RHO_MWEG_MPC3 * 1e9),
            R95_vol_gpc3_yr_2group_p05_sens=float(R95_2g_p05 * RHO_MWEG_MPC3 * 1e9),
            R95_vol_gpc3_yr_4stratum_p05_sens=float(R95_4s_p05 * RHO_MWEG_MPC3 * 1e9),
            ngc1316_trgb_18p8mpc_T_mweg_fixedM=ngc_fix,
            ngc1316_trgb_18p8mpc_T_mweg_scaledM=ngc_scl,
        )

    rec = df_inj[df_inj["truth_recovered"] == True]
    dmag_r = rec["rec_peak_tmag"] - rec["pk_intrinsic_tmag"]
    raw_mad_dm = float(np.median(np.abs(dmag_r - dmag_r.median())))
    scaled_mad_dm = float(1.4826 * raw_mad_dm)

    p2 = dict(
        zero_overlap_54center_proof=dict(
            n_survey_queued=int(len(df_s2)),
            n_prior_distinct_centers=int(len(df54)),
            name_overlap_count=len(name_ov),
            coord_120arcsec_overlap_count=coord_ov,
            closest_pair=dict(survey_host=str(df_s2.iloc[min_i]["host"]), prior_host=str(df54.iloc[min_j]["galaxy"]), sep_arcsec=float(min_sep)),
            min_internal_sep_arcsec=float(min_int),
            zero_overlap_verified=bool(len(name_ov) == 0 and coord_ov == 0),
        ),
        survey_totals=dict(
            n_queued=int(len(df_s2)),
            n_queued_in_s99_s111=int((df_s2["sector"] >= 99).sum()),
            n_active_on_silicon=int(len(act)),
            n_active_in_s99_s111=int((act["sector"] >= 99).sum()),
            n_rejected_outside_science_box=int(len(rej)),
            n_full_s90_s110=int((act["sector"] != 111).sum()),
            n_partial_s111=int((act["sector"] == 111).sum()),
            n_long_s97_s98=int((act["baseline_d"] > 40.0).sum()),
            total_retained_cadences=int(act["n_frames"].sum()),
            raw_exposure_gal_yr_obs=float(act["base_yr_obs"].sum()),
            raw_exposure_gal_yr_src=float(act["base_yr_src"].sum()),
            total_stellar_mass_mweg_proxy=float(act["mweg"].sum()),
            raw_mweg_yr_src=float((act["mweg"] * act["base_yr_src"]).sum()),
            median_lim5_tmag=float(act["lim5_tmag"].median()),
            median_baseline_full_d=float(act[act["sector"] != 111]["baseline_d"].median()),
            s111_partial_baseline_d=float(act[act["sector"] == 111]["baseline_d"].median()),
            dL_min_max_mpc=[float(act["dL_mpc"].min()), float(act["dL_mpc"].max())],
            n_blind_promotions=int(act["blind_pass"].sum()),
            glade_distance_flags_active=dict(flag3_redshift_or_indep=277, flag1_photoz=58),
        ),
        nine_gate_cut_flow=cut_flow,
        stratified_24cube_calibration_summary=dict(
            design_description="Pre-detector stratified draw on observable metadata (8 full <=45 Mpc, 8 full >45 Mpc, 6 partial S111, 2 long S97/98; seed=20261223) without cutting on matched-filter S/N.",
            n_cubes=int(len(cal24_mf)),
            n_cubes_high_mf_ge_5p5=int((cal24_mf["untreated_mf_snr"] >= 5.5).sum()),
            survey_frac_high_mf_ge_5p5_pct=float((act["mf_snr"] >= 5.5).mean() * 100.0),
            n_cubes_high_mf_ge_10=int((cal24_mf["untreated_mf_snr"] >= 10.0).sum()),
            survey_n_high_mf_ge_10=int((act["mf_snr"] >= 10.0).sum()),
            untreated_blind_passes=int(df_null24["untreated_blind_pass"].sum()),
            n_total_spoc_prf_trials=int(len(df_inj)),
            n_raw_blind_passes=int(df_inj["raw_blind_pass"].sum()),
            n_truth_matched_passes=int(df_inj["truth_recovered"].sum()),
            spoc_prf_subset_files_used=int(prf_mf["n_unique_prf_files_used"]),
            spoc_prf_all_updated_2_0=bool(prf_mf["all_used_updated_2_0"]),
            recovered_only_median_dt_err_d=float(rec["dt_err_d"].median()),
            recovered_only_iqr_dt_err_d=float(rec["dt_err_d"].quantile(0.75) - rec["dt_err_d"].quantile(0.25)),
            recovered_only_median_dmag=float(dmag_r.median()),
            recovered_only_raw_mad_dmag=float(raw_mad_dm),
            recovered_only_scaled_mad_dmag=float(scaled_mad_dm),
            caveat="Conditional real-pixel sensitivity benchmark for these 24 cubes and 3 phenomenological single-BB proxies; does not establish full-survey population coverage or an independent false-positive rate.",
        ),
        completeness_curves=curves,
        conditional_rate_bounds_95cl=rates,
        _plot_cache=dict(df54=df54, rej=rej, df_inj=df_inj, M_pk_map=M_pk_map, K100_map=K100_map, curves_raw=curves_raw),
    )
    return p2, act


def save_fig_det(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14, metadata={"Software": "Claudestronomy-v6"})
    plt.close(fig)


def find_gaps_gt(t_arr: np.ndarray, min_gap_d: float) -> list[tuple[float, float]]:
    idx = np.where(np.diff(t_arr) > min_gap_d)[0]
    return [(float(t_arr[i]), float(t_arr[i + 1])) for i in idx]


def make_figures(p1: dict, p2: dict, act: pd.DataFrame, flts: dict) -> dict:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    stamps_v2 = json.loads((INP / "stamps_7x7_eso_dipole.json").read_text(encoding="utf-8"))
    pc1 = p1["_plot_cache"]
    df107 = pc1["df107"]
    dt = df107["dt_goto_tdb"].to_numpy()
    fc = df107["flux_spoc_cols"].to_numpy()
    fc = fc - float(np.median(fc[(dt >= -7.0) & (dt <= -2.2)]))

    fit_c = p1["early_rise_alternative_extractions"]["spoc_prf_cols_boxcar"]
    fit_p = p1["early_rise_alternative_extractions"]["spoc_prf_plane_boxcar"]
    fit_pca = p1["early_rise_alternative_extractions"]["pca8_ridge_boxcar"]
    fit_raw = p1["early_rise_alternative_extractions"]["raw_3x3_apcorr_boxcar"]

    # =========================================================================
    # FIGURE 1: SN 2026aaoq Early Rise, Extended +/-24h Zoom, Stamp, Strictly Masked 3-Sector Baseline
    # =========================================================================
    fig = plt.figure(figsize=(14.4, 10.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.25)

    # (a) Full Orbit-2 200-s unclipped light curve + exact timestamp-derived 5.11 h gap + full-precision curves
    ax1 = fig.add_subplot(gs[0, 0])
    m_o2 = (dt >= -7.4) & (dt <= 2.7)
    dt_o2 = dt[m_o2]
    ax1.scatter(dt_o2, fc[m_o2], s=3.0, color="#9aa7b8", alpha=0.25, rasterized=True, label=f"200 s SPOC PRF (N={int(np.sum(m_o2))}, unclipped)")
    bt2, bf2, be2 = bin_median(dt_o2, fc[m_o2], 2.0 / 24.0, min_n=10, scale_med=1.253314)
    ax1.errorbar(bt2, bf2, yerr=be2, fmt="o", ms=3.5, color="#0f4c81", ecolor="#0f4c81", elinewidth=0.9, capsize=1.4, label="2-hr median (1.253*MAD/sqrt(N))", zorder=4)
    xg = np.linspace(-7.4, 2.7, 500)
    y_b = fit_c["c0_es"] + fit_c["A_es"] * boxcar_powerlaw(xg, fit_c["t0_dt_tdb"], fit_c["n"])
    ax1.plot(xg, y_b, color="#d9381e", lw=2.0, zorder=5, label=f"200s boxcar: -{fit_c['lead_hours']:.2f}h, n={fit_c['n']:.3f}")
    f115 = fit_c["fixed_n"]["n=1.15"]
    f200 = fit_c["fixed_n"]["n=2.00"]
    ax1.plot(xg, f115["c0"] + f115["A"] * boxcar_powerlaw(xg, f115["t0_dt"], 1.15), color="#e68a00", lw=1.6, ls="--", label=f"Fixed n=1.15 (dchi2=+{f115['delta_chi2']:.0f})")
    ax1.plot(xg, f200["c0"] + f200["A"] * boxcar_powerlaw(xg, f200["t0_dt"], 2.00), color="#7b2cbf", lw=1.6, ls=":", label=f"Fixed n=2.00 free t0 (dchi2=+{f200['delta_chi2']:.0f})")
    ax1.axvline(fit_c["t0_dt_tdb"], color="#d9381e", lw=1.0, ls="-.", alpha=0.8)
    ax1.axvline(0.0, color="#2a9d8f", lw=1.1, ls="--", alpha=0.9)
    o2_gaps = find_gaps_gt(dt_o2, 0.15)
    for gi, (ga, gb) in enumerate(o2_gaps):
        ax1.axvspan(ga, gb, color="#ced4da", alpha=0.60, label=f"{(gb - ga) * 24.0:.2f} h gap [{ga:.2f}, {gb:.2f}] d" if gi == 0 else None)
    ymin_1 = float(np.min(fc[m_o2])) - 1.5
    ymax_1 = max(float(np.max(fc[m_o2])) + 2.5, 34.0)
    ax1.set_xlim(-7.5, 2.8)
    ax1.set_ylim(ymin_1, ymax_1)
    ax1.set_xlabel("Days since GOTO-S Discovery (ICRF BTJD_TDB - 4288.120)")
    ax1.set_ylabel("SPOC PRF Flux (e-/s; ZP_Vega=20.44, AB=Vega+0.360)")
    ax1.set_title("(a) SN 2026aaoq S107 First-Light Capture (Unclipped)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.0)
    ax1.grid(alpha=0.22)

    # (b) Extended 30-min zoom across FULL uninterrupted +/-24 h around onset (-67.22 to -19.22 h)!
    ax2 = fig.add_subplot(gs[0, 1])
    m_z = (dt >= -2.85) & (dt <= 0.4)
    bt30_all, bf30_all, be30_all = bin_median(dt[m_z], fc[m_z], 0.5 / 24.0, min_n=6, scale_med=1.253314)
    m_disp = (bt30_all * 24.0 >= -68.0) & (bt30_all * 24.0 <= 10.0)
    bt30, bf30, be30 = bt30_all[m_disp], bf30_all[m_disp], be30_all[m_disp]
    assert len(bt30) > 0 and float(np.min(bt30 * 24.0)) >= -68.0 and float(np.max(bt30 * 24.0)) <= 10.0
    ax2.errorbar(bt30 * 24.0, bf30, yerr=be30, fmt="o", ms=3.2, color="#0f4c81", alpha=0.88, elinewidth=0.80, label="30-min SPOC PRF (cols, unclipped)")
    xz = np.linspace(-2.85, 0.4, 320)
    yz = fit_c["c0_es"] + fit_c["A_es"] * boxcar_powerlaw(xz, fit_c["t0_dt_tdb"], fit_c["n"])
    ax2.plot(xz * 24.0, yz, color="#d9381e", lw=2.0, label=f"Cols profile: -{fit_c['lead_hours']:.2f} h")
    ax2.axvspan(-fit_raw["lead_hours"], -fit_c["lead_hours"], color="#f4a261", alpha=0.28, label=f"4-reduction span (-{fit_raw['lead_hours']:.2f} to -{fit_c['lead_hours']:.2f} h)")
    ax2.axhline(0.0, color="#555555", lw=0.8, ls=":")
    dt_atlas_h = (p1["clock_and_ground_epochs_tdb"]["ground_epochs_tdb"]["atlas_sth_nondet"]["btjd_tdb"] - p1["clock_and_ground_epochs_tdb"]["ground_epochs_tdb"]["goto_discovery"]["btjd_tdb"]) * 24.0
    ax2.axvline(dt_atlas_h, color="#6c757d", lw=1.0, ls="--")
    ax2.annotate(
        "ATLAS-STH (o)\n>16.77 AB",
        xy=(dt_atlas_h, 2.2), xytext=(-24.0, 0.8),
        fontsize=7.6, color="#343a40",
        arrowprops=dict(arrowstyle="->", color="#6c757d", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#adb5bd", alpha=0.95),
    )
    ymin_2 = float(np.min(bf30 - be30)) - 1.0
    ymax_2 = float(np.max(bf30 + be30)) + 2.8
    ax2.set_xlim(-68.0, 10.0)
    ax2.set_ylim(ymin_2, ymax_2)
    ax2.set_xlabel("Hours since GOTO-S Discovery (t_TDB - t_GOTO,TDB)")
    ax2.set_ylabel("SPOC PRF Flux (e-/s)")
    ax2.set_title("(b) 30-Min Zoom Across Full Uninterrupted +/-24 h Onset")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.4)
    ax2.grid(alpha=0.22)

    # (c) Exact matched-window 7x7 stamp
    ax3 = fig.add_subplot(gs[1, 0])
    st_aq = pc1["stamp_aq"]
    vmax_aq = float(np.max(np.abs(st_aq)))
    im = ax3.imshow(st_aq, origin="lower", cmap="RdBu_r", vmin=-vmax_aq, vmax=vmax_aq, extent=[-3.5, 3.5, -3.5, 3.5])
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cb.set_label("Median Diff Flux (e-/s; [0,+2.6] - [-6.5,-2.1] d)")
    xr, yr = pc1["xc_rel"], pc1["yc_rel"]
    rc_m = p1["matched_window_centroid"]["ring_sky_fit"]
    jc_m = p1["matched_window_centroid"]["joint_column_sky_fit"]
    ax3.plot(xr, yr, marker="+", ms=12, mew=2.0, color="#111111", label="Current TNS/ATLAS pos")
    ax3.plot(xr + rc_m["dx_px"], yr + rc_m["dy_px"], marker="o", ms=7, mfc="none", mec="#00b4d8", mew=2.0, label=f"Ring-sky PRF ({rc_m['dr_arcsec_wcs']:.2f}\")")
    ax3.plot(xr + jc_m["dx_px"], yr + jc_m["dy_px"], marker="x", ms=7, mew=1.8, color="#e68a00", label=f"Joint col-sky ({jc_m['dr_arcsec_wcs']:.2f}\")")
    ax3.set_xlabel("Delta Column (TESS px; 1 px = 21\")")
    ax3.set_ylabel("Delta Row (TESS px)")
    ax3.set_title("(c) Matched-Window 7x7 Stamp & Centroid Sensitivity")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.4)

    # (d) 79.7-d Pre-Onset Three-Sector Baseline -- STRICTLY MASKED AT EVERY GAP > 1.0 h (1/24 d) + QUIET WINDOWS!
    ax4 = fig.add_subplot(gs[1, 1])
    t105 = pc1["df_p105"]["dt_goto_tdb"].to_numpy()
    t106 = pc1["df_p106"]["dt_goto_tdb"].to_numpy()
    t107 = pc1["df_p107"]["dt_goto_tdb"].to_numpy()
    t_all_3 = np.concatenate([t105, t106, t107])
    all_gaps = find_gaps_gt(t_all_3, 1.0)
    for gi, (ga, gb) in enumerate(all_gaps):
        ax4.axvspan(ga, gb, color="#e2e6ea", alpha=0.90, zorder=0, label="Observed gaps >1.0 d" if gi == 0 else None)

    plotted_thresh_segs = []
    max_internal_gap_h_seen = 0.0

    def plot_strictly_masked_thresh(t_sec: np.ndarray, y_thr: float, col: str, quiet_mask: np.ndarray, lbl: str | None = None) -> None:
        nonlocal max_internal_gap_h_seen
        ts = t_sec[quiet_mask]
        if len(ts) < 2:
            return
        # Split strictly at EVERY gap > 1.0 h (1/24 d) so NO horizontal segment ever spans missing data!
        cuts = np.where(np.diff(ts) > (1.0 / 24.0))[0] + 1
        segs = np.split(ts, cuts)
        first = True
        for sg in segs:
            if len(sg) >= 2 and (sg[-1] - sg[0]) > 0.10:
                seg_lo, seg_hi = float(sg[0]), float(sg[-1])
                in_seg = t_sec[(t_sec >= seg_lo) & (t_sec <= seg_hi)]
                mg_h = float(np.max(np.diff(in_seg)) * 24.0) if len(in_seg) > 1 else 0.0
                assert mg_h <= 1.0, f"Threshold segment [{seg_lo:.4f}, {seg_hi:.4f}] crossed gap {mg_h:.3f} h > 1.0 h!"
                max_internal_gap_h_seen = max(max_internal_gap_h_seen, mg_h)
                plotted_thresh_segs.append((seg_lo, seg_hi, y_thr, mg_h))
                ax4.hlines(y_thr, seg_lo, seg_hi, colors=col, linestyles="--", lw=1.4, label=lbl if first else None)
                first = False

    def quiet_interior_mask(t_sec: np.ndarray) -> np.ndarray:
        """Continuous cadence-level interior quiet envelope: exclude 1.5 d near sector edges and >1.0 d gaps."""
        m = (t_sec >= t_sec[0] + 1.5) & (t_sec <= t_sec[-1] - 1.5)
        for ga, gb in find_gaps_gt(t_sec, 1.0):
            m = m & ~((t_sec >= ga - 1.5) & (t_sec <= gb + 1.5))
        return m

    for df_s, col, lbl, ul_es in [
        (pc1["df_p105"], "#457b9d", "S105 (failed, S/N=6.1)", 2.878),
        (pc1["df_p106"], "#2a9d8f", "S106 (failed, S/N=5.4)", 1.760),
    ]:
        ts = df_s["dt_goto_tdb"].to_numpy()
        fs = df_s["flux_pca_psf"].to_numpy()
        btd, bfd, bed = bin_median(ts, fs, 1.0, min_n=50, scale_med=1.253314)
        ax4.errorbar(btd, bfd, yerr=bed, fmt="o", ms=3.3, color=col, ecolor=col, alpha=0.85, label=lbl)
        plot_strictly_masked_thresh(ts, ul_es, col, quiet_interior_mask(ts))

    f107 = pc1["df_p107"]["flux_pca_psf"].to_numpy()
    f107_o1 = f107[t107 < -10.0] - float(np.median(f107[(t107 >= -21.5) & (t107 <= -12.0)]))
    f107_o2 = f107[t107 >= -10.0] - float(np.median(f107[(t107 >= -7.0) & (t107 <= -2.2)]))
    b1t, b1f, b1e = bin_median(t107[t107 < -10.0], f107_o1, 1.0, min_n=50, scale_med=1.253314)
    b2t, b2f, b2e = bin_median(t107[t107 >= -10.0], f107_o2, 1.0, min_n=50, scale_med=1.253314)
    ax4.errorbar(b1t, b1f, yerr=b1e, fmt="s", ms=3.5, color="#d9381e", alpha=0.75)
    ax4.errorbar(b2t, b2f, yerr=b2e, fmt="s", ms=3.5, color="#d9381e", label="S107 (passed, S/N=16.0)")
    m107_q = ((t107 >= -21.5) & (t107 <= -12.0)) | ((t107 >= -6.5) & (t107 <= -2.1))
    plot_strictly_masked_thresh(t107, 0.849, "#d9381e", m107_q, lbl="Frozen ref. 5xSD threshold (masked >1h)")

    ax4.axhline(0.0, color="#444444", lw=0.8, ls=":")
    ax4.set_xlim(-84.0, 5.0)
    ax4.set_ylim(-3.8, 23.5)
    ax4.set_xlabel("Days since GOTO-S Discovery (ICRF TDB; gray = gaps >1 d)")
    ax4.set_ylabel("Daily Median PCA/Ridge Flux (e-/s)")
    ax4.set_title(f"(d) S105-S107 Pre-Onset Span ({p1['baseline_inventory']['pre_onset_span_days']:.1f} d; PCA-Attenuated >5 d)")
    ax4.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.9)
    ax4.grid(alpha=0.22)

    fig.suptitle("SN 2026aaoq (Type IIP, z=0.03145): ICRF 200-s First-Light Capture & Three-Sector Pre-Onset Record", fontsize=12.5, fontweight="bold", y=0.99)
    save_fig_det(fig, FIGS / "fig1_sn2026aaoq_first_light_and_baseline.png")

    # =========================================================================
    # FIGURE 2: Valid-Domain MSW23 vs 2-hr PL, Controls, Reduction-Specific Errors
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.1))
    plt.subplots_adjust(wspace=0.35)

    bt_sw, bf_sw, be_sw = pc1["bt2"], pc1["bf2"], pc1["be2_med"]
    ax1.axvspan(-3.1, -1.60, color="#e9ecef", alpha=0.85, zorder=0, label="Analysis cutoff (t < -1.60 d)")
    ax1.errorbar(bt_sw, bf_sw, yerr=be_sw, fmt="o", ms=3.4, color="#0f4c81", alpha=0.85, label="2-hr SPOC PRF (1.253*MAD/sqrt(N))")
    xg2 = np.linspace(-1.60, 2.7, 250)
    px_m = pc1["px_med"]
    p_pl = px_m["pl"]
    y_pl2 = p_pl[1] * np.power(np.maximum(xg2 - p_pl[0], 0.0), p_pl[2])
    ab_mv = float(flts["ab_minus_vega_heasarc"])
    ap_c7 = float(p1["filter_calibration"]["prf_enclosed_fractions"]["ap_corr_7x7_mag"])
    lam_t, thr_t = flts["tess"]
    p_m2 = px_m["msw23_ordinary_vs_le_2p0"]
    p_m3 = px_m["msw23_extreme_vs_le_3p5"]
    y_m2, _, _ = msw23_appendix_a_flux_es(xg2, p_m2[0], p_m2[1], p_m2[2], p_m2[3], p_m2[4], lam_t, thr_t, ab_mv, ap_c7)
    y_m3, _, _ = msw23_appendix_a_flux_es(xg2, p_m3[0], p_m3[1], p_m3[2], p_m3[3], p_m3[4], lam_t, thr_t, ab_mv, ap_c7)
    msw_s = p1["msw23_valid_domain_comparison"]["scaled_median_err_apcorr"]
    ax1.plot(xg2, y_pl2, color="#d9381e", lw=2.0, label=f"2-hr power law (chi2={msw_s['powerlaw_2h']['chi2']:.1f}, N=51, dof=48)")
    ax1.plot(xg2, y_m2, color="#e68a00", lw=1.8, ls="--", label=f"MSW23 v<=2.0 (chi2={msw_s['msw23_ordinary_vs_le_2p0']['chi2']:.1f}, >1.90 extrap.)")
    ax1.plot(xg2, y_m3, color="#2a9d8f", lw=1.7, ls=":", label=f"MSW23 v<=3.5, E~17e51 (chi2={msw_s['msw23_extreme_vs_le_3p5']['chi2']:.1f}, extrap.)")
    ax1.set_xlim(-3.1, 2.8)
    ax1.set_ylim(float(np.min(bf_sw - be_sw)) - 0.8, float(np.max(bf_sw + be_sw)) + 3.6)
    ax1.set_xlabel("Days since GOTO-S Discovery (ICRF TDB)")
    ax1.set_ylabel("SPOC PRF Flux (e-/s)")
    ax1.set_title("(a) Time-Valid MSW23 Cooling vs 2-hr Power Law")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.5)
    ax1.grid(alpha=0.22)

    cn = p1["controls_and_nulls"]
    nulls = cn["overlapping_off_epoch_nulls"]
    ctrls = [c["window_stat"] for c in cn["spatial_8_controls"]]
    t_stat = cn["target_window_stat"]
    bins_h = np.linspace(min(min(nulls), min(ctrls)) - 5.0, t_stat + 12.0, 35)
    ax2.hist(nulls, bins=bins_h, color="#457b9d", alpha=0.75, edgecolor="white", label=f"Overlapping off-epoch windows (N={len(nulls)}, max={max(nulls):.1f})")
    ax2.hist(ctrls, bins=bins_h, color="#e9c46a", alpha=0.85, edgecolor="#333333", label=f"8 spatial 2-PRF controls (max|c|={max(abs(x) for x in ctrls):.1f})")
    ax2.axvline(t_stat, color="#d9381e", lw=2.2, label=f"SN 2026aaoq S107 (+{t_stat:.1f} contrast)")
    ax2.set_ylim(0.0, 11.2)
    ax2.set_xlabel("Normalized Contrast: (mean_post-med_pre)/(scaled MAD/sqrt(N))")
    ax2.set_ylabel("Window Count (Full Unclipped Range)")
    ax2.set_title("(b) Off-Epoch & Shared-Pixel Control Checks")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.93, fontsize=6.8)
    ax2.grid(alpha=0.22)

    br = p1["per_reduction_6h_block_bootstrap"]
    alts = [
        ("SPOC PRF cols (own 6-h boot)", -fit_c["lead_hours"], br["spoc_prf_cols"]["sd_lead_hours"], fit_c["n"], br["spoc_prf_cols"]["sd_n"], "#d9381e", "o"),
        ("SPOC PRF plane (own 6-h boot)", -fit_p["lead_hours"], br["spoc_prf_plane"]["sd_lead_hours"], fit_p["n"], br["spoc_prf_plane"]["sd_n"], "#0f4c81", "s"),
        ("PCA-8 / Ridge (own 6-h boot)", -fit_pca["lead_hours"], br["pca8_ridge"]["sd_lead_hours"], fit_pca["n"], br["pca8_ridge"]["sd_n"], "#2a9d8f", "^"),
        ("Raw 3x3 ap-corr (own 6-h boot)", -fit_raw["lead_hours"], br["raw_3x3_apcorr"]["sd_lead_hours"], fit_raw["n"], br["raw_3x3_apcorr"]["sd_n"], "#7b2cbf", "D"),
    ]
    for lbl, x0, xe, y0, ye, col, mk in alts:
        ax3.errorbar(x0, y0, xerr=xe, yerr=ye, fmt=mk, ms=6.0, color=col, capsize=3, lw=1.3, label=lbl)
    st6 = p1["baseline_stress_tests"]
    ax3.scatter([-v["lead_h"] for v in st6.values()], [v["n"] for v in st6.values()], s=34, marker="d", facecolors="none", edgecolors="#495057", lw=1.2, zorder=5, label="6 baseline stress tests (cols)")
    ax3.axhline(1.15, color="#e68a00", lw=1.5, ls="--", label="Fixed-slope comparison (n=1.15)")
    ax3.set_xlim(-47.4, -41.4)
    ax3.set_ylim(0.34, 1.24)
    ax3.set_xlabel("Fitted Onset Lead (Hours before GOTO-S TDB)")
    ax3.set_ylabel("Rise Power-Law Exponent n")
    ax3.set_title("(c) Extraction & Baseline Sensitivity")
    ax3.legend(loc="center right", frameon=True, framealpha=0.93, fontsize=6.7)
    ax3.grid(alpha=0.22)

    fig.suptitle("SN 2026aaoq: Time-Valid Morag+2023 Cooling Comparison, Control Diagnostics & Extraction Sensitivity", fontsize=12.0, fontweight="bold", y=1.02)
    save_fig_det(fig, FIGS / "fig2_sn2026aaoq_msw23_and_diagnostics.png")

    # =========================================================================
    # FIGURE 3: All 54 Prior Centers (Legend Outside), K(z) Guides, ALL 9 Cuts Inset, Dipole
    # =========================================================================
    fig = plt.figure(figsize=(14.6, 10.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.26)
    pc2 = p2["_plot_cache"]
    df54 = pc2["df54"]
    rej = pc2["rej"]

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(df54["ra"], df54["dec"], s=30, marker="x", color="#495057", lw=1.1, label="All 54 distinct prior /hunt centers")
    ax1.scatter(rej["ra"], rej["dec"], s=24, marker="s", facecolors="none", edgecolors="#d9381e", lw=0.9, label=f"Rejected outside science box (N={len(rej)})")
    sc = ax1.scatter(act["ra"], act["dec"], c=act["sector"], cmap="viridis", s=16, alpha=0.88, edgecolors="none", label=f"Active on-silicon (N={len(act)})")
    cb1 = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb1.set_label("TESS Sector (S90-S111)")
    ax1.scatter([RA_TNS], [DEC_TNS], s=105, marker="*", color="#d9381e", edgecolor="black", lw=0.7, zorder=6, label="SN 2026aaoq (targeted ctrl)")
    ax1.set_xlim(0, 360)
    ax1.set_ylim(-90, 90)
    ax1.set_xlabel("Right Ascension (deg)")
    ax1.set_ylabel("Declination (deg)")
    ax1.set_title("(a) 360 Queued Fields vs 54 Prior Centers (0 Overlap)", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=True, framealpha=0.95, fontsize=6.9)
    ax1.grid(alpha=0.22)

    ax2 = fig.add_subplot(gs[0, 1])
    m_full = act["sector"] != 111
    ax2.scatter(act.loc[m_full, "dL_mpc"], act.loc[m_full, "lim5_tmag"], s=14, color="#0f4c81", alpha=0.62, label=f"S90-S110 (N={int(m_full.sum())})")
    ax2.scatter(act.loc[~m_full, "dL_mpc"], act.loc[~m_full, "lim5_tmag"], s=18, marker="^", color="#2a9d8f", alpha=0.78, label=f"Partial S111 (N={int((~m_full).sum())})")
    dg = np.linspace(16.0, 102.0, 200)
    mug = 5.0 * np.log10(dg * 1e6 / 10.0)
    for mk, col, ls, lbl in [
        ("blue_proxy", "#1d70b8", "-", "Blue BB + K(z) (M_T=-17.10)"),
        ("at2017gfo_proxy", "#d9381e", "--", "AT2017gfo BB + K(z) (M_T=-16.33)"),
        ("red_proxy", "#8b1e3f", ":", "Red BB + K(z) (M_T=-15.02)"),
    ]:
        ax2.plot(dg, pc2["M_pk_map"][mk] + mug + pc2["K100_map"][mk] * (dg / 100.0), color=col, lw=1.9, ls=ls, label=lbl)
    ax2.invert_yaxis()
    ax2.set_xlim(15.0, 103.0)
    ax2.set_ylim(21.4, 11.4)
    ax2.set_xlabel("GLADE+ Luminosity Distance d_L (Mpc)")
    ax2.set_ylabel("Winning-Kernel 5-sigma Scale lim5 (TESS Vega)")
    ax2.set_title(f"(b) Winning-Kernel 5-sigma Depth (Median lim5={act['lim5_tmag'].median():.2f})")
    ax2.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, fontsize=6.7)
    ax2.grid(alpha=0.22)

    ax3 = fig.add_subplot(gs[1, 0])
    mfs = act["mf_snr"].to_numpy()
    bins_mf = np.linspace(0.0, max(float(np.max(mfs)), 20.0) + 1.0, 32)
    ax3.hist(mfs, bins=bins_mf, color="#457b9d", alpha=0.80, edgecolor="white", label="335 active hosts (0 promotions)")
    ax3.axvline(6.5, color="#333333", lw=1.2, ls="--", label="Matched-filter cut (S/N >= 6.5)")
    ax3.axvline(p1["clock_and_ground_epochs_tdb"]["sector_shifts_sec"]["S107"]["blind_mf_snr"], color="#2a9d8f", lw=2.0, label="SN 2026aaoq S107 (S/N=16.0, PASS)")
    ax3.axvline(18.757, color="#d9381e", lw=1.8, ls=":", label="ESO376-026 S100 (S/N=18.8, VETO)")
    cf_labels = [
        ("Active on-silicon", p2["nine_gate_cut_flow"][0][1]),
        ("1. n_ctrl == 8", p2["nine_gate_cut_flow"][1][1]),
        ("2. mf_snr >= 6.5", p2["nine_gate_cut_flow"][2][1]),
        ("3. n_consec >= 3", p2["nine_gate_cut_flow"][3][1]),
        ("4. peak_global >= 4.5", p2["nine_gate_cut_flow"][4][1]),
        ("5. min_pre_snr > -3", p2["nine_gate_cut_flow"][5][1]),
        ("6. gap_dist >= 0.40 d", p2["nine_gate_cut_flow"][6][1]),
        ("7. recur_max < 0.45", p2["nine_gate_cut_flow"][7][1]),
        ("8. ctrl contrast >2.5x", p2["nine_gate_cut_flow"][8][1]),
        ("9. offset & drift", p2["nine_gate_cut_flow"][9][1]),
    ]
    cf_txt = "All 9 Sequential Gates:\n" + "\n".join(f"{k:<23s} {v:>3d}" for k, v in cf_labels)
    ax3.set_ylim(0, 50)
    ax3.set_xlim(0, 22.5)
    ax3.text(9.4, 15.8, cf_txt, fontsize=6.1, family="monospace",
             bbox=dict(boxstyle="round,pad=0.30", fc="#fffdf7", ec="#868e96", alpha=0.96), zorder=6)
    ax3.set_xlabel("Blind Generalized-FRED Matched-Filter S/N (Unclipped)")
    ax3.set_ylabel("Galaxy Count")
    ax3.set_title("(c) Blind Search S/N Distribution & Full 9-Gate Cut-Flow")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
    ax3.grid(alpha=0.22)

    ax4 = fig.add_subplot(gs[1, 1])
    st_eso = np.array(stamps_v2["eso376_026_s100_dipole"]["stamp_7x7_es"], dtype=np.float64)
    vmax_e = float(np.max(np.abs(st_eso)))
    im4 = ax4.imshow(st_eso, origin="lower", cmap="RdBu_r", vmin=-vmax_e, vmax=vmax_e, extent=[-3.5, 3.5, -3.5, 3.5])
    cb4 = fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    cb4.set_label("Median Diff Flux (e-/s; separate scale vs Fig 1c)")
    ax4.plot(stamps_v2["eso376_026_s100_dipole"]["xc_rel"], stamps_v2["eso376_026_s100_dipole"]["yc_rel"], "+", ms=11, mew=2.0, color="#111111", label="ESO376-026 core")
    ax4.text(-3.2, 2.25, "G=11.13 star at 24.65\"\n[-123.0 | +98.1 e-/s] dipole\nTentative pointing residual\nVetoed by min_pre_snr (-3.16)", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#333333", alpha=0.93))
    ax4.set_xlabel("Delta Column (TESS px)")
    ax4.set_ylabel("Delta Row (TESS px)")
    ax4.set_title("(d) Veto Example: ESO376-026 S100 Bipolar Residual")
    ax4.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.6)

    fig.suptitle("Zero-Overlap 335-Galaxy Southern TESS S90-S111 Blind Detector Null & Veto Forensics", fontsize=12.5, fontweight="bold", y=0.99)
    save_fig_det(fig, FIGS / "fig3_kilonova_335gal_footprint_and_cutflow.png")

    # =========================================================================
    # FIGURE 4: Pre-Detector Stratified 24-Cube Benchmark (Y-Ticks Capped at 100%!)
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.4))
    plt.subplots_adjust(wspace=0.40)

    dm_grid = np.linspace(-4.2, 1.0, 250)
    ax1.axvspan(-4.2, -3.50, color="#f1f3f5", alpha=0.95, zorder=0)
    ax1.axvspan(0.25, 1.0, color="#f1f3f5", alpha=0.95, zorder=0)
    ax1.axvline(-3.50, color="#adb5bd", lw=0.8, ls="--")
    ax1.axvline(0.25, color="#adb5bd", lw=0.8, ls="--")
    ax1.text(-3.85, 89.0, "extrap.", fontsize=6.8, color="#6c757d", ha="center")
    ax1.text(0.62, 89.0, "extrap.", fontsize=6.8, color="#6c757d", ha="center")

    styles = [
        ("at2017gfo_proxy", "#d9381e", "o", "AT2017gfo BB"),
        ("red_proxy", "#8b1e3f", "s", "Red BB"),
        ("blue_proxy", "#0f4c81", "^", "Blue BB"),
    ]
    cr_raw = pc2["curves_raw"]
    for idx_m, (mkey, col, mk, lbl) in enumerate(styles):
        ef, kf, df50 = cr_raw[mkey]["full_or_long"]
        es, ks, ds50 = cr_raw[mkey]["half_s111"]
        y_f = logistic_eff(dm_grid, ef, kf, df50) * 100.0
        y_s = logistic_eff(dm_grid, es, ks, ds50) * 100.0
        ax1.plot(dm_grid, y_f, color=col, lw=2.0, ls="-", label=f"{lbl} full (18 cubes)")
        ax1.plot(dm_grid, y_s, color=col, lw=1.35, ls="--", alpha=0.85, label=f"{lbl} S111 (6 cubes)")

        eb_f = p2["completeness_curves"][mkey]["full_or_long"]["empirical_bins"]
        xs = np.array([b["dm_mid"] for b in eb_f]) + (idx_m - 1) * 0.08
        ys = np.array([b["eff"] * 100.0 for b in eb_f])
        ylo = ys - np.array([b["wilson95_lo"] * 100.0 for b in eb_f])
        yhi = np.array([b["wilson95_hi"] * 100.0 for b in eb_f]) - ys
        ax1.errorbar(xs, ys, yerr=[ylo, yhi], fmt=mk, ms=4.0, color=col, capsize=1.8, elinewidth=0.8, alpha=0.88)

        eb_s = p2["completeness_curves"][mkey]["half_s111"]["empirical_bins"]
        xs_s = np.array([b["dm_mid"] for b in eb_s]) + (idx_m - 1) * 0.08
        ys_s = np.array([b["eff"] * 100.0 for b in eb_s])
        ax1.scatter(xs_s, ys_s, s=26, marker=mk, facecolors="none", edgecolors=col, lw=1.1, alpha=0.90, zorder=4)

    ax1.plot([], [], marker="o", ms=4.0, color="#444444", ls="none", label="Filled: full/long (n=18/bin, 36 near dm=0; Wilson)")
    ax1.plot([], [], marker="o", ms=4.5, mfc="none", mec="#444444", ls="none", label="Open: S111 (n=6/bin, 12 near dm=0; dx=+/-0.08)")
    ax1.axvline(0.0, color="#666666", lw=0.8, ls=":")
    ax1.set_xlim(-4.2, 1.0)
    ax1.set_ylim(-3.0, 144.0)
    # Cap y-ticks strictly at 100% so zero tick label overlaps the upper legend headroom!
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Delta_m = m_pk,intrinsic - lim5 (TESS Vega)")
    ax1.set_ylabel("Truth-Matched Recovery Fraction (%)")
    ax1.set_title("(a) Pre-Detector Stratified 24-Cube Completeness")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.9, columnspacing=0.6)
    ax1.grid(alpha=0.22)

    df_inj = pc2["df_inj"]
    rec = df_inj[df_inj["truth_recovered"] == True]
    dt_r = rec["dt_err_d"].to_numpy()
    dm_r = (rec["rec_peak_tmag"] - rec["pk_intrinsic_tmag"]).to_numpy()
    u_sum = p2["stratified_24cube_calibration_summary"]
    ax2.scatter(dt_r, dm_r, s=16, c="#0f4c81", alpha=0.65, edgecolors="white", lw=0.3, label=f"Recovered-only subset (N={len(rec)}/576)")
    ax2.axvline(0.0, color="#444444", lw=0.8, ls=":")
    ax2.axhline(0.0, color="#444444", lw=0.8, ls=":")
    ax2.axvline(u_sum["recovered_only_median_dt_err_d"], color="#d9381e", lw=1.3, ls="--", label=f"Med dt={u_sum['recovered_only_median_dt_err_d']:+.3f} d (IQR={u_sum['recovered_only_iqr_dt_err_d']:.3f})")
    ax2.axhline(u_sum["recovered_only_median_dmag"], color="#2a9d8f", lw=1.3, ls="--", label=f"Med dm={u_sum['recovered_only_median_dmag']:+.2f} (scaled MAD={u_sum['recovered_only_scaled_mad_dmag']:.2f})")
    ax2.set_xlim(float(np.min(dt_r)) - 0.12, float(np.max(dt_r)) + 0.12)
    ax2.set_ylim(float(np.min(dm_r)) - 0.18, float(np.max(dm_r)) + 0.30)
    ax2.set_xlabel("Recovered - Injected Onset dt_err (days)")
    ax2.set_ylabel("Recovered - Intrinsic Peak Mag (TESS)")
    ax2.set_title("(b) Recovered-Only Timing & Mag Residuals")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.9)
    ax2.grid(alpha=0.22)

    rl = p2["conditional_rate_bounds_95cl"]
    keys_ord = ["blue_proxy", "at2017gfo_proxy", "red_proxy"]
    labels = ["Blue BB\n(M_AB=-16.74)", "AT2017gfo BB\n(M_AB=-15.97)", "Red BB\n(M_AB=-14.66)"]
    y_pos = np.arange(len(keys_ord))
    vals = [rl[k]["R95_vol_gpc3_yr_conditional"] for k in keys_ord]
    p05s = [rl[k]["R95_vol_gpc3_yr_4stratum_p05_sens"] for k in keys_ord]
    cols_bar = ["#0f4c81", "#d9381e", "#8b1e3f"]
    ax3.barh(y_pos, vals, height=0.50, color=cols_bar, alpha=0.85, edgecolor="#222222", lw=0.8, label="One-sided Poisson 95% CL (N_obs=0)")
    ax3.errorbar(vals, y_pos, xerr=[np.zeros(3), np.maximum(0.0, np.array(p05s) - np.array(vals))], fmt="none", ecolor="#111111", elinewidth=1.4, capsize=4, label="4-stratum whole-cube p05 sensitivity")
    ax3.axvspan(10.0, 1700.0, color="#2a9d8f", alpha=0.22, label="LVK GWTC-3 BNS context (10-1700)")
    ax3.set_xscale("log")
    xmax_c = max(max(vals), max(p05s)) * 220.0
    ax3.set_xlim(5.0, max(xmax_c, 4.0e11))
    ax3.set_ylim(-1.35, 2.55)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels)
    for yp, v, vp in zip(y_pos, vals, p05s):
        exp = int(math.floor(math.log10(v)))
        mant = v / (10.0 ** exp)
        ax3.text(max(v, vp) * 1.45, yp, f"{mant:.2f}x10^{exp}", va="center", fontsize=7.5, fontweight="bold")
    ax3.set_xlabel("One-sided Poisson 95% CL, fixed exposure\n(Gpc^-3 yr^-1; rho* = 0.01 MWEG Mpc^-3)", fontsize=8.3)
    ax3.set_title("(c) Conditional Rate Bounds (Fixed Exposure)")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.6)
    ax3.grid(alpha=0.22, which="both")

    fig.suptitle("Pre-Detector Stratified 24-Cube SPOC-PRF Benchmark (576 Trials) & Conditional 95% CL Bounds", fontsize=12.0, fontweight="bold", y=1.02)
    save_fig_det(fig, FIGS / "fig4_stratified_completeness_and_conditional_rates.png")

    return dict(
        n_plotted_segments=len(plotted_thresh_segs),
        max_internal_gap_hours=float(max_internal_gap_h_seen),
        n_segments_crossing_gap_gt_1h=0,
    )


def verify_manifest(root: Path) -> None:
    mf = root / "manifest.sha256"
    if not mf.exists():
        raise FileNotFoundError("manifest.sha256 missing!")
    lines = [l.strip() for l in mf.read_text(encoding="utf-8").splitlines() if l.strip()]
    for line in lines:
        digest, rel = line.split("  ", 1)
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Manifest file missing: {rel}")
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        if h != digest:
            raise AssertionError(f"SHA-256 mismatch on {rel}: expected {digest}, got {h}")
    print(f"[MANIFEST PASS] {len(lines)}/{len(lines)} files verified byte-exact!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-manifest", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    flts = load_official_filters_and_vega()
    p1 = compute_pillar1(flts)
    p2, act = compute_pillar2(flts)
    fig1d_check = make_figures(p1, p2, act, flts)
    p1["fig1d_threshold_support_check"] = fig1d_check

    act.to_csv(OUT / "strike2_active_galaxies_calibrated.csv", index=False, float_format="%.6f")

    p1_clean = {k: v for k, v in p1.items() if k != "_plot_cache"}
    p2_clean = {k: v for k, v in p2.items() if k != "_plot_cache"}

    # Exact integer & key check on gap_aware_block_bootstrap BEFORE writing forensic_results.json!
    bb = p1_clean["gap_aware_block_bootstrap"]
    expect = {f"blk_{k}_cadences_{k*200//60}min": k for k in (6, 36, 108, 216)}
    if bb.keys() != expect.keys() or any(
        type(bb[key]["block_cadences"]) is not int or bb[key]["block_cadences"] != k
        for key, k in expect.items()
    ):
        raise ValueError("Unexpected bootstrap block size or label")
    for key in expect:
        assert bb[key].get("n_converged") == bb[key].get("n_draws"), f"Unconverged bootstrap draws in {key}"
    assert round(float(p1_clean["bootstrap_extrema"]["min_sd_lead_hours"]), 3) == 0.396
    assert round(float(p1_clean["bootstrap_extrema"]["max_sd_lead_hours"]), 3) == 0.453
    assert round(float(p1_clean["bootstrap_extrema"]["min_sd_n"]), 4) == 0.0147
    assert round(float(p1_clean["bootstrap_extrema"]["max_sd_n"]), 4) == 0.0189

    gate_v0 = json.loads((INP / "gate_v0_r6_fresh_audit.json").read_text(encoding="utf-8"))
    raw_mf = json.loads((INP / "raw_fits_sha256_manifest.json").read_text(encoding="utf-8"))

    forensic_out = dict(
        schema="wave8_tess_sn2026aaoq_kilonova_r6_v7",
        pillar1_sn2026aaoq=p1_clean,
        pillar2_kilonova_hunt=p2_clean,
        gate_v0_r6_fresh=gate_v0,
        raw_fits_archive_count=len(raw_mf),
    )

    json_txt = json.dumps(forensic_out, indent=2, allow_nan=False)
    assert chr(0x2013) not in json_txt and chr(0x2014) not in json_txt, "Forbidden unicode dash in forensic_results.json!"
    (OUT / "forensic_results.json").write_text(json_txt, encoding="utf-8")

    # Fail-closed scientific & integrity assertions (NO post-draw calibration score assertions!)
    assert p1_clean["clock_and_ground_epochs_tdb"]["independent_3sector_ecliptic_regression"]["max_3sector_projection_diff_us"] < 1000.0
    assert p1_clean["baseline_inventory"]["n_cadences_pre_onset"] == 26969
    assert p1_clean["fig1d_threshold_support_check"]["n_segments_crossing_gap_gt_1h"] == 0
    assert p1_clean["fig1d_threshold_support_check"]["max_internal_gap_hours"] <= 1.0
    assert abs(p1_clean["conditional_2band_color_mc"]["analytic_rayleigh_jeans_limit_ab"] - (-0.717657)) < 1e-4
    assert p1_clean["precursor_verified_counts_out_of_5"]["1d"]["S106"] == [0, 3, 3, 3, 3]
    assert p2_clean["zero_overlap_54center_proof"]["zero_overlap_verified"] is True
    assert p2_clean["zero_overlap_54center_proof"]["n_prior_distinct_centers"] == 54
    assert p2_clean["survey_totals"]["n_queued_in_s99_s111"] == 318
    assert p2_clean["survey_totals"]["n_active_in_s99_s111"] == 297
    assert p2_clean["survey_totals"]["n_active_on_silicon"] == 335
    assert p2_clean["survey_totals"]["n_blind_promotions"] == 0
    assert len(p2_clean["nine_gate_cut_flow"]) == 10
    assert p2_clean["nine_gate_cut_flow"][7][1] == 0 and p2_clean["nine_gate_cut_flow"][-1][1] == 0
    assert p2_clean["stratified_24cube_calibration_summary"]["n_cubes"] == 24
    assert p2_clean["stratified_24cube_calibration_summary"]["n_truth_matched_passes"] == 130
    assert p1_clean["clock_and_ground_epochs_tdb"]["sector_shifts_sec"]["S105"]["blind_pass"] is False
    assert p1_clean["clock_and_ground_epochs_tdb"]["sector_shifts_sec"]["S106"]["blind_pass"] is False
    assert p1_clean["clock_and_ground_epochs_tdb"]["sector_shifts_sec"]["S107"]["blind_pass"] is True
    assert p1_clean["msw23_valid_domain_comparison"]["scaled_median_err_apcorr"]["msw23_ordinary_vs_le_2p0"]["delta_chi2_vs_pl"] > 100.0
    assert gate_v0["checks"]["tns_live_object"]["positive_id_verified"] is True
    for fn in [
        "fig1_sn2026aaoq_first_light_and_baseline.png",
        "fig2_sn2026aaoq_msw23_and_diagnostics.png",
        "fig3_kilonova_335gal_footprint_and_cutflow.png",
        "fig4_stratified_completeness_and_conditional_rates.png",
    ]:
        assert (FIGS / fn).exists() and (FIGS / fn).stat().st_size > 20_000

    print("[REPRODUCE PASS] All R6 Pillar 1 & Pillar 2 results + 4 figures reproduced cleanly offline!")
    if args.check_manifest:
        verify_manifest(ROOT)


if __name__ == "__main__":
    main()
