"""Step 8a (R3 Certification / v4_build):
1. Query JPL Horizons TESS (-95) ECLIPTIC vectors on the exact same 4,369 half-hour epochs
   (JD 2461201.5..2461292.5) and run an independent 3-sector ecliptic-to-ICRF (J2000 obliquity
   84381.448") vector & light-time projection regression (< 1 ms tolerance across all 28,779 cadences).
2. Re-extract S105, S106, S107 PCA/Ridge & S107 4-extraction parquets directly into v4_build/
   preserving FFI_FILE, QUALITY, TIME, TIMECORR, DATA_REL, and QUALITY rejection-bit summaries.
3. Add field-star pre-to-post centroid shifts, exact true RMS & SD of 7x7 ring residual,
   matched translated 2-PRF 8-offset spatial positive-rise control test (Delta chi2),
   and valid @tess SkyBoT queries at onset, onset+8h, discovery, +1d, +2d (explicitly marking
   out-of-range @tess epochs).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import math
import shutil
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tess_v2_engine as eng2
import forensic_vetter_v2 as fv2
import step7a_v3_clock_and_filters as s7a

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
V3_DIR = BUNDLE_ROOT / "inputs"
V4_DIR = BUNDLE_ROOT / "outputs" / "raw_rerun_8a"
S3_DIR = Path(os.environ.get("CCSN_FITS_DIR", r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2\strike3_ccsn_sbo"))

RA_TNS = 20.3870708
DEC_TNS = -37.2442436
C_KM_S = 299792.458
EPS_J2000_RAD = math.radians(84381.448 / 3600.0)


def fetch_horizons_ecliptic() -> tuple[np.ndarray, np.ndarray]:
    """Query JPL Horizons TESS (-95) SSB vectors in ECLIPTIC plane for independent obliquity test."""
    hdr_fp = V4_DIR / "horizons_tess_ecliptic_header.txt"
    vec_fp = V4_DIR / "horizons_tess_ecliptic_s105_s107.csv"
    if vec_fp.exists() and hdr_fp.exists():
        df = pd.read_csv(vec_fp)
        return df["jd_tdb"].to_numpy(), df[["x_km", "y_km", "z_km"]].to_numpy()

    url = "https://ssd.jpl.nasa.gov/api/horizons.api"
    params = {
        "format": "text",
        "COMMAND": "'-95'",
        "OBJ_DATA": "'YES'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'500@0'",
        "REF_SYSTEM": "'ICRF'",
        "REF_PLANE": "'ECLIPTIC'",
        "START_TIME": "'JD2461201.5'",
        "STOP_TIME": "'JD2461292.5'",
        "STEP_SIZE": "'30m'",
        "OUT_UNITS": "'KM-S'",
        "CSV_FORMAT": "'YES'",
        "VEC_TABLE": "'1'",
    }
    r = httpx.get(url, params=params, timeout=60)
    r.raise_for_status()
    txt = r.text
    assert "$$SOE" in txt and "$$EOE" in txt, f"Missing ephemeris block: {txt[:300]}"
    header = txt.split("$$SOE", 1)[0].strip()
    assert "Ecliptic" in header, "Horizons did NOT return ECLIPTIC frame!"
    hdr_fp.write_text(header + "\n", encoding="utf-8")

    body = txt.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip()
    rows = []
    for line in body.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            rows.append((float(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])))
    df = pd.DataFrame(rows, columns=["jd_tdb", "cal_tdb", "x_km", "y_km", "z_km"])
    df.to_csv(vec_fp, index=False)
    return df["jd_tdb"].to_numpy(), df[["x_km", "y_km", "z_km"]].to_numpy()


def rotate_ecl_to_eq(xyz_ecl: np.ndarray) -> np.ndarray:
    c, s = math.cos(EPS_J2000_RAD), math.sin(EPS_J2000_RAD)
    x = xyz_ecl[:, 0]
    y = c * xyz_ecl[:, 1] - s * xyz_ecl[:, 2]
    z = s * xyz_ecl[:, 1] + c * xyz_ecl[:, 2]
    return np.column_stack([x, y, z])


def eq_unit_to_ecl(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    nx = math.cos(dec_r) * math.cos(ra_r)
    ny = math.cos(dec_r) * math.sin(ra_r)
    nz = math.sin(dec_r)
    c, s = math.cos(EPS_J2000_RAD), math.sin(EPS_J2000_RAD)
    return np.array([nx, c * ny + s * nz, -s * ny + c * nz], dtype=np.float64)


def gaia_to_tess_mag_stassun19(g: float, bp_rp: float) -> float:
    x = float(np.clip(bp_rp, -0.5, 4.0))
    return float(g - 0.0052255 * x**3 + 0.0891337 * x**2 - 0.633923 * x + 0.0324473)


def check_local_zp_and_centroid_drift(cube: dict, gaia: pd.DataFrame, prf_117: np.ndarray, dt_tdb_q0: np.ndarray) -> dict:
    """Empirically verify local ZP_Vega (unrounded half-difference) AND pre-to-post centroid shifts
    on isolated Gaia DR3 field stars inside the S107 15x15 cutout."""
    q0 = cube["quality"] == 0
    fl_q0 = cube["flux"][q0].astype(np.float64)
    med_img = np.nanmedian(fl_q0, axis=0)
    med_pre = np.nanmedian(fl_q0[(dt_tdb_q0 >= -6.5) & (dt_tdb_q0 <= -2.1)], axis=0)
    med_post = np.nanmedian(fl_q0[(dt_tdb_q0 >= 0.0) & (dt_tdb_q0 <= 2.6)], axis=0)
    ny, nx = med_img.shape
    cands = []
    raw_zps = []
    for _, r in gaia.iterrows():
        if pd.isna(r["phot_g_mean_mag"]) or pd.isna(r["bp_rp"]):
            continue
        if not (11.5 <= float(r["phot_g_mean_mag"]) <= 17.2):
            continue
        sx, sy = cube["wcs"].world_to_pixel(SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg))
        sx, sy = float(sx), float(sy)
        if not (2.5 <= sx <= nx - 3.5 and 2.5 <= sy <= ny - 3.5):
            continue
        other = gaia[gaia["source_id"] != r["source_id"]]
        c_this = SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg)
        c_oth = SkyCoord(other["ra"].to_numpy() * u.deg, other["dec"].to_numpy() * u.deg)
        near = other[c_this.separation(c_oth).arcsec < 35.0]
        if len(near) and float(near["phot_g_mean_mag"].min()) < float(r["phot_g_mean_mag"]) + 2.0:
            continue
        ix, iy = int(round(sx)), int(round(sy))
        y0, y1 = max(0, iy - 2), min(ny, iy + 3)
        x0, x1 = max(0, ix - 2), min(nx, ix + 3)
        sub = med_img[y0:y1, x0:x1]
        y_g, x_g = np.mgrid[y0:y1, x0:x1]
        p_raw = fv2.sample_prf_on_stamp(prf_117, sx, sy, x_g, y_g)

        y13, x13 = np.mgrid[iy - 6 : iy + 7, ix - 6 : ix + 7]
        p_full = np.zeros_like(x13, dtype=np.float64)
        for j in range(x13.shape[0]):
            for k in range(x13.shape[1]):
                dxf = (x13[j, k] - sx) * 9.0 + 58.0
                dyf = (y13[j, k] - sy) * 9.0 + 58.0
                ixf, iyf = int(math.floor(dxf)), int(math.floor(dyf))
                if 0 <= ixf < 116 and 0 <= iyf < 116:
                    fx, fy = dxf - ixf, dyf - iyf
                    p_full[j, k] = (
                        (1 - fx) * (1 - fy) * prf_117[iyf, ixf]
                        + fx * (1 - fy) * prf_117[iyf, ixf + 1]
                        + (1 - fx) * fy * prf_117[iyf + 1, ixf]
                        + fx * fy * prf_117[iyf + 1, ixf + 1]
                    )
        m5 = (np.abs(x13 - ix) <= 2) & (np.abs(y13 - iy) <= 2)
        f_enc_5x5 = float(np.sum(p_full[m5]) / max(np.sum(p_full), 1e-12))
        D = np.column_stack([p_raw.ravel(), np.ones(sub.size), (x_g - ix).ravel(), (y_g - iy).ravel()])
        sol, _, _, _ = np.linalg.lstsq(D, sub.ravel(), rcond=None)
        flux_tot = float(sol[0]) / max(f_enc_5x5, 0.1)
        t_tic = gaia_to_tess_mag_stassun19(float(r["phot_g_mean_mag"]), float(r["bp_rp"]))

        # Measure pre-to-post centroid shift on 5x5 stamp via PRF + plane fit!
        def fit_star_pos(img_2d: np.ndarray) -> tuple[float, float]:
            st = img_2d[y0:y1, x0:x1]
            B = np.column_stack([np.ones(st.size), (x_g - ix).ravel(), (y_g - iy).ravel()])
            def res_fn(p):
                prf_v = fv2.sample_prf_on_stamp(prf_117, sx + p[1], sy + p[2], x_g, y_g).ravel()
                y_rem = st.ravel() - p[0] * prf_v
                c_b, _, _, _ = np.linalg.lstsq(B, y_rem, rcond=None)
                return y_rem - B @ c_b
            opt = least_squares(res_fn, [float(sol[0]), 0.0, 0.0], bounds=([0.0, -1.5, -1.5], [1e6, 1.5, 1.5]))
            return float(opt.x[1]), float(opt.x[2])

        dx_pre, dy_pre = fit_star_pos(med_pre)
        dx_post, dy_post = fit_star_pos(med_post)
        ddx, ddy = dx_post - dx_pre, dy_post - dy_pre

        if flux_tot > 5.0:
            zp_emp = t_tic + 2.5 * math.log10(flux_tot)
            raw_zps.append(zp_emp)
            cands.append(dict(
                source_id=str(r["source_id"]),
                gmag=round(float(r["phot_g_mean_mag"]), 3),
                bp_rp=round(float(r["bp_rp"]), 3),
                T_tic_vega=round(t_tic, 4),
                flux_tot_es=round(flux_tot, 2),
                f_enc_5x5=round(f_enc_5x5, 4),
                zp_emp_vega=round(zp_emp, 5),
                sep_from_sn_arcsec=round(float(r["sep_arcsec"]), 1),
                pre_to_post_centroid_shift_px=[round(ddx, 4), round(ddy, 4)],
            ))
    return dict(
        n_standards=len(cands),
        median_zp_emp_vega=round(float(np.median(raw_zps)), 4) if raw_zps else None,
        half_diff_unrounded_vega=round(float(0.5 * abs(raw_zps[1] - raw_zps[0])), 5) if len(raw_zps) == 2 else None,
        nominal_heasarc_zp_vega=20.44,
        delta_zp_emp_minus_nom=round(float(np.median(raw_zps) - 20.44), 4) if raw_zps else None,
        caveat="Local consistency check on 2 isolated field stars only; does not establish absolute uncertainty or transient color term.",
        standards=cands,
    )


def compute_prf_enclosed_fractions(prf_117: np.ndarray, xc: float, yc: float, ix: int, iy: int) -> dict:
    y13, x13 = np.mgrid[iy - 6 : iy + 7, ix - 6 : ix + 7]
    p13 = np.zeros_like(x13, dtype=np.float64)
    for j in range(x13.shape[0]):
        for k in range(x13.shape[1]):
            dxf = (x13[j, k] - xc) * 9.0 + 58.0
            dyf = (y13[j, k] - yc) * 9.0 + 58.0
            ixf, iyf = int(math.floor(dxf)), int(math.floor(dyf))
            if 0 <= ixf < 116 and 0 <= iyf < 116:
                fx, fy = dxf - ixf, dyf - iyf
                p13[j, k] = (
                    (1 - fx) * (1 - fy) * prf_117[iyf, ixf]
                    + fx * (1 - fy) * prf_117[iyf, ixf + 1]
                    + (1 - fx) * fy * prf_117[iyf + 1, ixf]
                    + fx * fy * prf_117[iyf + 1, ixf + 1]
                )
    tot = float(np.sum(p13))
    m7 = (np.abs(x13 - ix) <= 3) & (np.abs(y13 - iy) <= 3)
    m3 = (np.abs(x13 - ix) <= 1) & (np.abs(y13 - iy) <= 1)
    f7 = float(np.sum(p13[m7]) / tot)
    f3 = float(np.sum(p13[m3]) / tot)
    return dict(
        f_enc_7x7=round(f7, 6),
        f_enc_3x3=round(f3, 6),
        ap_corr_7x7_mag=round(2.5 * math.log10(f7), 5),
        ap_corr_3x3_mag=round(2.5 * math.log10(f3), 5),
    )


def boxcar_pl(t: np.ndarray, t0: float, n: float, h: float = 100.0 / 86400.0) -> np.ndarray:
    u1 = np.maximum(t - t0 + h, 0.0)
    u0 = np.maximum(t - t0 - h, 0.0)
    return (np.power(u1, n + 1.0) - np.power(u0, n + 1.0)) / (2.0 * h * (n + 1.0))


def best_positive_rise_dchi2(dt: np.ndarray, fl: np.ndarray) -> float:
    """Compute weighted Delta chi2 improvement over a constant for a positive power-law rise
    searching onset lead 39-50 h before GOTO discovery (matching Astra §4.2 matched-control test)."""
    m = (dt >= -7.4) & (dt <= 2.7)
    t_f, y_f = dt[m], fl[m]
    m_pre = (t_f >= -7.0) & (t_f <= -2.2)
    y_f = y_f - float(np.median(y_f[m_pre]))
    sig = float(1.4826 * np.median(np.abs(y_f[m_pre])))
    chi2_const = float(np.sum(((y_f - float(np.mean(y_f))) / sig) ** 2))
    best_c2 = chi2_const
    # Coarse 10-min scan over [-50, -39] h, n in [0.2, 2.0]
    for lead_h in np.linspace(39.0, 50.0, 67):
        t0 = -lead_h / 24.0
        for n_try in [0.3, 0.5, 0.8, 1.2, 1.8]:
            b = boxcar_pl(t_f, t0, n_try)
            if float(np.max(b)) < 1e-8:
                continue
            X = np.column_stack([np.ones_like(b), b])
            beta, _, _, _ = np.linalg.lstsq(X, y_f, rcond=None)
            if beta[1] < 0.0:
                continue
            c2 = float(np.sum(((y_f - X @ beta) / sig) ** 2))
            if c2 < best_c2:
                best_c2 = c2
                best_p = (t0, n_try, float(beta[0]), float(beta[1]))
    if best_c2 < chi2_const:
        # Local continuous polish
        r = least_squares(
            lambda p: (p[2] + p[3] * boxcar_pl(t_f, p[0], p[1]) - y_f) / sig,
            list(best_p),
            bounds=([-50.0 / 24.0, 0.15, -50.0, 0.0], [-39.0 / 24.0, 2.5, 50.0, 200.0]),
        )
        best_c2 = min(best_c2, float(np.sum(r.fun ** 2)))
    return round(chi2_const - best_c2, 2)


def query_skybot_detailed(ra_deg: float, dec_deg: float, epochs: list[tuple[str, float]], radius_arcsec: float = 120.0) -> list[dict]:
    """Query IMCCE SkyBoT with @tess and record exact HTTP status, flag -1 out-of-range, and 500 fallback."""
    url = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
    rad_deg = radius_arcsec / 3600.0
    out = []
    for label, jd_utc in epochs:
        r_t = httpx.get(url, params={
            "-ep": f"{jd_utc:.6f}", "-ra": f"{ra_deg:.6f}", "-dec": f"{dec_deg:.6f}",
            "-rd": f"{rad_deg:.4f}", "-observer": "@tess", "-mime": "text", "-output": "basic",
        }, timeout=35)
        txt = r_t.text.strip()
        tl = txt.lower()
        row = dict(label=label, jd_utc=jd_utc, tess_http=r_t.status_code)
        is_err = (
            r_t.status_code != 200
            or "flag: -1" in tl
            or "out of" in tl
            or "not spanned" in tl
            or "bad request" in tl
            or "error" in tl
        )
        if r_t.status_code == 204 or "no solar system object" in tl:
            row.update(tess_valid=True, tess_n_objects=0, status="valid_tess_empty")
        elif is_err:
            # Explicit @tess coverage gap / error; record geocentric 500 check separately!
            r_g = httpx.get(url, params={
                "-ep": f"{jd_utc:.6f}", "-ra": f"{ra_deg:.6f}", "-dec": f"{dec_deg:.6f}",
                "-rd": f"{rad_deg:.4f}", "-observer": "500", "-mime": "text", "-output": "basic",
            }, timeout=35)
            row.update(
                tess_valid=False,
                tess_detail=txt.splitlines()[0][:160] if txt else f"HTTP {r_t.status_code}",
                geocentric_500_http=r_g.status_code,
                geocentric_500_empty=(r_g.status_code == 204 or "no solar system object" in r_g.text.lower()),
                status="tess_ephemeris_out_of_range_500_fallback",
            )
        else:
            data_lines = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")]
            row.update(tess_valid=True, tess_n_objects=len(data_lines), status="valid_tess_hits", sample=data_lines[:3])
        out.append(row)
    return out


def main():
    global V3_DIR, V4_DIR, S3_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-dir", type=Path, default=BUNDLE_ROOT / "inputs")
    ap.add_argument("--cache-dir", type=Path, default=S3_DIR)
    ap.add_argument("--prf-cache", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=BUNDLE_ROOT / "outputs" / "raw_rerun_8a")
    args = ap.parse_args()
    V3_DIR = args.inputs_dir
    V4_DIR = args.out_dir
    S3_DIR = args.cache_dir
    V4_DIR.mkdir(parents=True, exist_ok=True)
    if args.prf_cache is not None:
        fv2.PRF_CACHE = args.prf_cache
    # Copy archived ICRF vectors/header & official filters from inputs_dir cleanly
    for fn in ["horizons_tess_icrf_header.txt", "horizons_tess_icrf_s105_s107.csv", "horizons_tess_ecliptic_header.txt", "horizons_tess_ecliptic_s105_s107.csv", "step7a_clock_and_filters.json", "sn2026aaoq_gaia_dr3_130arcsec.csv"]:
        if (V3_DIR / fn).exists() and (V3_DIR / fn).resolve() != (V4_DIR / fn).resolve():
            shutil.copy2(V3_DIR / fn, V4_DIR / fn)
    if not (V4_DIR / "filters").exists():
        shutil.copytree(V3_DIR / "filters", V4_DIR / "filters")

    df_icrf = pd.read_csv(V4_DIR / "horizons_tess_icrf_s105_s107.csv")
    jds_h = df_icrf["jd_tdb"].to_numpy(dtype=np.float64)
    xyz_icrf = df_icrf[["x_km", "y_km", "z_km"]].to_numpy(dtype=np.float64)

    # 1. Independent ECLIPTIC query + obliquity rotation & 3-sector projection regression!
    jds_e, xyz_ecl = fetch_horizons_ecliptic()
    assert len(jds_e) == len(jds_h) and float(np.max(np.abs(jds_e - jds_h))) < 1e-9
    xyz_rot = rotate_ecl_to_eq(xyz_ecl)
    max_vec_diff_km = float(np.max(np.abs(xyz_rot - xyz_icrf)))
    print(f"[REGRESSION] Ecliptic->ICRF obliquity rotation max vector diff = {max_vec_diff_km:.3e} km (4,369 epochs)")
    assert max_vec_diff_km < 1e-4, f"Ecliptic->ICRF rotation failed: {max_vec_diff_km} km"

    n_ecl = eq_unit_to_ecl(RA_TNS, DEC_TNS)
    lt_ecl_sec_grid = (xyz_ecl @ n_ecl) / C_KM_S
    sp_lt_ecl = CubicSpline(jds_e, lt_ecl_sec_grid)

    s7a_meta = json.loads((V4_DIR / "step7a_clock_and_filters.json").read_text(encoding="utf-8"))
    btjd_goto_tdb = float(s7a_meta["ground_epochs_tdb"]["goto_discovery"]["btjd_tdb"])
    gaia = pd.read_csv(V4_DIR / "sn2026aaoq_gaia_dr3_130arcsec.csv", dtype={"source_id": str})

    # 2. Re-extract S105, S106, S107 PCA/Ridge preserving FFI_FILE, QUALITY, TIME, TIMECORR, DATA_REL!
    sec_info = {}
    reg_samples = []
    max_proj_diff_us = 0.0
    for sec, fname in [
        (105, "2026aaoq_s105_prior_null.fits"),
        (106, "2026aaoq_s106_prior_null.fits"),
        (107, "2026aaoq_s107.fits"),
    ]:
        fpath = S3_DIR / fname
        with fits.open(fpath, memmap=False) as hdul:
            data_rel = int(hdul[0].header.get("DATA_REL", -1))
            q_raw = np.asarray(hdul[1].data["QUALITY"], dtype=np.int64)
            q_counts = {str(int(k)): int(v) for k, v in zip(*np.unique(q_raw, return_counts=True))}
        cube = eng2.load_tesscut_cube_v2(fpath)
        res = eng2.extract_difference_photometry_v2(cube, RA_TNS, DEC_TNS, n_pca=8)
        det = eng2.blind_fast_transient_detector_v2(res)

        # Match every retained time 1-to-1 to raw FITS index for exact FFI_FILE & QUALITY!
        raw_t = cube["time"]
        raw_ffi = np.asarray(cube["ffi_files"], dtype=object)
        raw_q = np.asarray(cube["quality"], dtype=np.int64)
        idx_map = {float(v): i for i, v in enumerate(raw_t) if np.isfinite(v)}
        ret_idx = np.array([idx_map[float(v)] for v in res["time"]], dtype=np.int64)
        assert len(np.unique(ret_idx)) == len(res["time"]), f"Non-unique FITS key match in S{sec}!"
        ret_ffi = raw_ffi[ret_idx]
        ret_q = raw_q[ret_idx]

        t_icrf = s7a.source_btjd_from_tess_icrf(res["time"], res["timecorr"], RA_TNS, DEC_TNS, jds_h, xyz_icrf)
        # Independent ecliptic-frame scalar light-time projection!
        t_sc_jd = 2457000.0 + res["time"] - res["timecorr"]
        t_ecl_indep = (t_sc_jd - 2457000.0) + sp_lt_ecl(t_sc_jd) / 86400.0
        diff_us = float(np.max(np.abs(t_icrf - t_ecl_indep)) * 86400.0 * 1e6)
        max_proj_diff_us = max(max_proj_diff_us, diff_us)
        assert diff_us < 1000.0, f"S{sec} ecliptic-vs-ICRF discrepancy {diff_us} us >= 1 ms!"

        # Save 10 paired regression test rows per sector (first, last, and 8 interior!)
        sample_i = np.unique(np.linspace(0, len(t_icrf) - 1, 10, dtype=int))
        for si in sample_i:
            j_sc = float(t_sc_jd[si])
            k_near = int(np.argmin(np.abs(jds_e - j_sc)))
            reg_samples.append(dict(
                sector=sec,
                ffi_file=str(ret_ffi[si]),
                time_btjd_tesscut=float(res["time"][si]),
                timecorr_d=float(res["timecorr"][si]),
                btjd_tdb_icrf=float(t_icrf[si]),
                btjd_tdb_ecl_indep=float(t_ecl_indep[si]),
                diff_us=round(abs(float(t_icrf[si] - t_ecl_indep[si])) * 86400.0 * 1e6, 3),
                near_jd_tdb=float(jds_e[k_near]),
                near_icrf_km=[float(v) for v in xyz_icrf[k_near]],
                near_ecl_km=[float(v) for v in xyz_ecl[k_near]],
            ))

        dt_tdb = t_icrf - btjd_goto_tdb
        corr_s = (t_icrf - res["time"]) * 86400.0
        diffs = np.diff(t_icrf)
        gaps_gt_1h = [
            dict(t_start_btjd=round(float(t_icrf[i]), 6), t_end_btjd=round(float(t_icrf[i + 1]), 6),
                 dt_start=round(float(dt_tdb[i]), 5), dt_end=round(float(dt_tdb[i + 1]), 5),
                 dur_hours=round(float(diffs[i] * 24.0), 3))
            for i in np.where(diffs > 1.0 / 24.0)[0]
        ]
        pd.DataFrame(dict(
            btjd_tdb_icrf=t_icrf,
            btjd_tesscut_raw=res["time"],
            timecorr_d=res["timecorr"],
            dt_goto_tdb=dt_tdb,
            flux_pca_psf=res["flux_psf"],
            quality=ret_q,
            ffi_file=ret_ffi.astype(str),
        )).to_parquet(V4_DIR / f"sn2026aaoq_s{sec:03d}_pca_icrf.parquet", index=False)

        sec_info[f"S{sec}"] = dict(
            data_rel=data_rel,
            camera=int(cube["meta"]["camera"]),
            ccd=int(cube["meta"]["ccd"]),
            x_det=round(float(res["silicon"]["x_det"]), 4),
            y_det=round(float(res["silicon"]["y_det"]), 4),
            n_raw_frames=int(len(cube["time"])),
            n_quality_zero=int(np.sum(raw_q == 0)),
            n_retained=int(res["n_frames"]),
            quality_bit_counts=q_counts,
            btjd_first=round(float(t_icrf[0]), 6),
            btjd_last=round(float(t_icrf[-1]), 6),
            dt_first=round(float(dt_tdb[0]), 5),
            dt_last=round(float(dt_tdb[-1]), 5),
            span_days=round(float(t_icrf[-1] - t_icrf[0]), 5),
            icrf_corr_vs_tesscut_sec=[round(float(np.min(corr_s)), 3), round(float(np.max(corr_s)), 3)],
            ecl_vs_icrf_max_diff_us=round(diff_us, 3),
            blind_pass=bool(det["blind_pass"]),
            blind_mf_snr=round(float(det["mf_snr"]), 3),
            blind_fail_reason=str(det["fail_reason"]),
            n_gaps_gt_1h=len(gaps_gt_1h),
            max_gap_hours=round(float(np.max(diffs) * 24.0), 2) if len(diffs) else 0.0,
            gaps_gt_1h=gaps_gt_1h,
        )
        print(f"  S{sec} (DATA_REL={data_rel}): N_ret={res['n_frames']} | corr={sec_info[f'S{sec}']['icrf_corr_vs_tesscut_sec']} s | ecl-ICRF max={diff_us:.2f} us")

    reg_out = dict(
        j2000_obliquity_arcsec=84381.448,
        ra_tns_deg=RA_TNS, dec_tns_deg=DEC_TNS,
        n_horizons_epochs=len(jds_e),
        max_obliquity_vector_diff_km=max_vec_diff_km,
        max_3sector_projection_diff_us=round(max_proj_diff_us, 3),
        tolerance_ms=1.0,
        paired_sector_samples=reg_samples,
    )
    (V4_DIR / "horizons_icrf_ecliptic_regression.json").write_text(json.dumps(reg_out, indent=2), encoding="utf-8")

    # 3. Sector 107 SPOC PRF v2.0 + Local ZP & Field-Star Centroid Shift + Matched-Window Centroid + Matched 2-PRF Controls!
    cube107 = eng2.load_tesscut_cube_v2(S3_DIR / "2026aaoq_s107.fits")
    sil = eng2.check_science_silicon(cube107, RA_TNS, DEC_TNS)
    cam, ccd = int(cube107["meta"]["camera"]), int(cube107["meta"]["ccd"])
    prf_117 = fv2.interpolate_spoc_prf(cam, ccd, sil["x_det"], sil["y_det"])

    enc_frac = compute_prf_enclosed_fractions(prf_117, sil["xc"], sil["yc"], sil["ix"], sil["iy"])

    q0 = cube107["quality"] == 0
    t_all = cube107["time"][q0]
    tc_all = cube107["timecorr"][q0]
    fl_all = cube107["flux"][q0].astype(np.float64)
    ffi_all = np.asarray(cube107["ffi_files"], dtype=object)[q0]
    t_icrf_q0 = s7a.source_btjd_from_tess_icrf(t_all, tc_all, RA_TNS, DEC_TNS, jds_h, xyz_icrf)
    dt_q0 = t_icrf_q0 - btjd_goto_tdb

    local_zp = check_local_zp_and_centroid_drift(cube107, gaia, prf_117, dt_q0)
    print("\nLocal ZP & Field-Star Drift:", json.dumps(local_zp, indent=2))

    ix, iy = sil["ix"], sil["iy"]
    xc, yc = sil["xc"], sil["yc"]
    ny, nx = fl_all.shape[1], fl_all.shape[2]
    y0, y1 = max(0, iy - 3), min(ny, iy + 4)
    x0, x1 = max(0, ix - 3), min(nx, ix + 4)
    sub = fl_all[:, y0:y1, x0:x1]
    good = np.all(np.isfinite(sub), axis=(1, 2))

    yy_f, xx_f = np.mgrid[0:ny, 0:nx]
    outer = np.maximum(np.abs(xx_f - ix), np.abs(yy_f - iy)) >= 4
    bkg_all = np.nanmedian(fl_all[:, outer], axis=1)
    bm = float(np.nanmedian(bkg_all[good]))
    bmad = float(1.4826 * np.nanmedian(np.abs(bkg_all[good] - bm))) + 1e-6
    good = good & ((bkg_all - bm) < max(20.0 * bmad, 300.0))

    t_icrf = t_icrf_q0[good]
    dt_tdb = dt_q0[good]
    sub = sub[good]
    fl_g = fl_all[good]
    bkg_g = bkg_all[good]
    ffi_g = ffi_all[good].astype(str)

    # Record exact 1-frame mask difference between S107 PCA (9970) and S107 PRF (9969)!
    df_p107 = pd.read_parquet(V4_DIR / "sn2026aaoq_s107_pca_icrf.parquet")
    pca_only_ffis = sorted(set(df_p107["ffi_file"].astype(str)) - set(ffi_g))
    prf_only_ffis = sorted(set(ffi_g) - set(df_p107["ffi_file"].astype(str)))
    print(f"S107 mask diff: PCA-only={pca_only_ffis}, PRF-only={prf_only_ffis}")

    m_pre_all = dt_tdb < -2.1
    ref_pre = np.nanmedian(sub[m_pre_all], axis=0)
    diff = sub - ref_pre[None, :, :]
    H, W = diff.shape[1], diff.shape[2]
    yy, xx = np.mgrid[y0:y1, x0:x1]

    t_prf = fv2.sample_prf_on_stamp(prf_117, xc, yc, xx, yy).ravel()
    nb = gaia[(gaia["sep_arcsec"] > 2.0) & (gaia["sep_arcsec"] <= 40.0)].sort_values("phot_g_mean_mag").head(4)
    nb_prfs, nb_info, nb_xy = [], [], []
    for _, nr in nb.iterrows():
        nxp, nyp = cube107["wcs"].world_to_pixel(SkyCoord(float(nr["ra"]) * u.deg, float(nr["dec"]) * u.deg))
        pn = fv2.sample_prf_on_stamp(prf_117, float(nxp), float(nyp), xx, yy).ravel()
        if float(np.max(pn)) > 0.02:
            nb_prfs.append(pn)
            nb_xy.append((float(nxp), float(nyp)))
            nb_info.append(dict(source_id=str(nr["source_id"]), sep_arcsec=round(float(nr["sep_arcsec"]), 3), gmag=round(float(nr["phot_g_mean_mag"]), 3), var_flag=str(nr["phot_variable_flag"])))

    sky_plane = np.column_stack([np.ones(H * W), (xx - ix).ravel(), (yy - iy).ravel()])
    col_cols = []
    for ci in range(W):
        v = np.zeros((H, W))
        v[:, ci] = 1.0
        col_cols.append(v.ravel())
    col_cols.append((yy - iy).ravel())
    sky_cols = np.column_stack(col_cols)

    Y = diff.reshape(len(t_icrf), H * W).T
    D_cols = np.column_stack([t_prf] + nb_prfs + [sky_cols])
    D_plane = np.column_stack([t_prf] + nb_prfs + [sky_plane])
    sol_c, _, _, _ = np.linalg.lstsq(D_cols, Y, rcond=None)
    sol_p, _, _, _ = np.linalg.lstsq(D_plane, Y, rcond=None)

    m_pre_loc = (dt_tdb >= -6.5) & (dt_tdb <= -2.1)
    lc_cols = sol_c[0] - float(np.median(sol_c[0][m_pre_loc]))
    lc_plane = sol_p[0] - float(np.median(sol_p[0][m_pre_loc]))
    lc_nb_cols = sol_c[1] - float(np.median(sol_c[1][m_pre_loc])) if nb_prfs else np.zeros_like(lc_cols)

    ann = (np.maximum(np.abs(xx_f - ix), np.abs(yy_f - iy)) >= 4) & (np.maximum(np.abs(xx_f - ix), np.abs(yy_f - iy)) <= 6)
    bkg_ann = np.nanmedian(fl_g[:, ann], axis=1)
    ap_3x3 = np.sum(fl_g[:, iy - 1 : iy + 2, ix - 1 : ix + 2] - bkg_ann[:, None, None], axis=(1, 2)) / enc_frac["f_enc_3x3"]
    ap_3x3 = ap_3x3 - float(np.median(ap_3x3[m_pre_loc]))

    pd.DataFrame(dict(
        btjd_tdb_icrf=t_icrf,
        btjd_tesscut_raw=t_all[good],
        timecorr_d=tc_all[good],
        dt_goto_tdb=dt_tdb,
        flux_spoc_cols=lc_cols,
        flux_spoc_plane=lc_plane,
        flux_raw_3x3_corr=ap_3x3,
        flux_neighbor_cols=lc_nb_cols,
        outer_sky_med=bkg_g,
        quality=np.zeros(len(t_icrf), dtype=np.int64),
        ffi_file=ffi_g,
    )).to_parquet(V4_DIR / "sn2026aaoq_s107_all_extractions_icrf.parquet", index=False)

    # Sky diagnostics (exact primary onset ~ -1.8007 d; also measure sky at -8.82, -8.4, onset!)
    m_post_w = (dt_tdb >= -1.5) & (dt_tdb <= 2.6)
    m_pm1 = (dt_tdb >= -2.8007) & (dt_tdb <= -0.8007)
    m_m65 = (dt_tdb >= -6.0) & (dt_tdb <= -5.0)
    sky_diag = dict(
        target_post_mean_es=round(float(np.mean(lc_cols[m_post_w])), 3),
        neighbor_post_mean_es=round(float(np.mean(lc_nb_cols[m_post_w])), 3),
        outer_sky_pm1d_onset_min_med_max=[round(float(np.min(bkg_g[m_pm1])), 3), round(float(np.median(bkg_g[m_pm1])), 3), round(float(np.max(bkg_g[m_pm1])), 3)],
        outer_sky_m6_to_m5d_median=round(float(np.median(bkg_g[m_m65])), 3),
        outer_sky_at_m8p82d_median=round(float(np.median(bkg_g[np.abs(dt_tdb - (-8.82)) <= 0.1])), 2),
        outer_sky_at_m8p40d_median=round(float(np.median(bkg_g[np.abs(dt_tdb - (-8.40)) <= 0.1])), 2),
        cond_cols=round(float(np.linalg.cond(D_cols / (np.linalg.norm(D_cols, axis=0, keepdims=True) + 1e-12))), 2),
        cond_plane=round(float(np.linalg.cond(D_plane / (np.linalg.norm(D_plane, axis=0, keepdims=True) + 1e-12))), 2),
        neighbors_fit=nb_info,
    )

    # Exact matched-window 7x7 stamp + BOTH true RMS & SD!
    m_st_post = (dt_tdb >= 0.0) & (dt_tdb <= 2.6)
    m_st_pre = (dt_tdb >= -6.5) & (dt_tdb <= -2.1)
    stamp_raw = np.nanmedian(sub[m_st_post], axis=0) - np.nanmedian(sub[m_st_pre], axis=0)
    ring = (np.abs(xx - ix) >= 2) | (np.abs(yy - iy) >= 2)
    D_r = np.column_stack([np.ones(np.sum(ring)), (xx[ring] - ix), (yy[ring] - iy)])
    c_r, _, _, _ = np.linalg.lstsq(D_r, stamp_raw[ring], rcond=None)
    stamp_ring_clean = stamp_raw - (c_r[0] + c_r[1] * (xx - ix) + c_r[2] * (yy - iy))

    def fit_cent_ring(st_2d: np.ndarray) -> dict:
        r = least_squares(
            lambda p: (st_2d - p[0] * fv2.sample_prf_on_stamp(prf_117, xc + p[1], yc + p[2], xx, yy)).ravel(),
            [float(np.max(st_2d)) * 2.5, 0.0, 0.0],
            bounds=([0.0, -2.5, -2.5], [1e4, 2.5, 2.5]),
        )
        amp, dx, dy = [float(v) for v in r.x]
        c_fit = cube107["wcs"].pixel_to_world(xc + dx, yc + dy)
        c_tns = SkyCoord(RA_TNS * u.deg, DEC_TNS * u.deg)
        sep_wcs = float(c_fit.separation(c_tns).arcsec)
        resid_2d = st_2d - amp * fv2.sample_prf_on_stamp(prf_117, xc + dx, yc + dy, xx, yy)
        return dict(
            dx_px=round(dx, 4), dy_px=round(dy, 4), dr_px=round(math.hypot(dx, dy), 4),
            dr_arcsec_wcs=round(sep_wcs, 3), amp_es=round(amp, 2),
            resid_rms_es=round(float(np.sqrt(np.mean(resid_2d ** 2))), 3),
            resid_std_es=round(float(np.std(resid_2d)), 3),
            resid_max_abs_es=round(float(np.max(np.abs(resid_2d))), 3),
            resid_7x7=np.round(resid_2d, 4).tolist(),
        )

    cent_ring = fit_cent_ring(stamp_ring_clean)

    def resid_joint_col(p):
        amp, dx, dy = p[:3]
        p_t = fv2.sample_prf_on_stamp(prf_117, xc + dx, yc + dy, xx, yy).ravel()
        B = np.column_stack(nb_prfs + [sky_cols]) if nb_prfs else sky_cols
        y_rem = stamp_raw.ravel() - amp * p_t
        c_lin, _, _, _ = np.linalg.lstsq(B, y_rem, rcond=None)
        return y_rem - B @ c_lin

    r_jc = least_squares(resid_joint_col, [cent_ring["amp_es"], 0.0, 0.0], bounds=([0.0, -2.5, -2.5], [1e4, 2.5, 2.5]))
    c_jc_w = cube107["wcs"].pixel_to_world(xc + float(r_jc.x[1]), yc + float(r_jc.x[2]))
    sep_jc = float(c_jc_w.separation(SkyCoord(RA_TNS * u.deg, DEC_TNS * u.deg)).arcsec)

    day_splits = []
    for a, b in [(0.0, 1.0), (1.0, 2.0), (2.0, 2.65)]:
        md = (dt_tdb >= a) & (dt_tdb < b)
        sd = np.nanmedian(sub[md], axis=0) - np.nanmedian(sub[m_st_pre], axis=0)
        cd, _, _, _ = np.linalg.lstsq(D_r, sd[ring], rcond=None)
        sd_cl = sd - (cd[0] + cd[1] * (xx - ix) + cd[2] * (yy - iy))
        rc_d = fit_cent_ring(sd_cl)
        day_splits.append(dict(window_dt=[a, b], dr_arcsec_wcs=rc_d["dr_arcsec_wcs"], dx_px=rc_d["dx_px"], dy_px=rc_d["dy_px"]))

    cent_summary = dict(
        window_post_dt_tdb=[0.0, 2.6],
        window_pre_dt_tdb=[-6.5, -2.1],
        n_post_frames=int(np.sum(m_st_post)),
        n_pre_frames=int(np.sum(m_st_pre)),
        reference_coords="current_ATLAS_TNS_20.3870708_-37.2442436",
        xc_rel=round(float(xc - ix), 4),
        yc_rel=round(float(yc - iy), 4),
        ring_sky_fit={k: v for k, v in cent_ring.items() if k != "resid_7x7"},
        joint_column_sky_fit=dict(dx_px=round(float(r_jc.x[1]), 4), dy_px=round(float(r_jc.x[2]), 4), dr_arcsec_wcs=round(sep_jc, 3)),
        day_split_fits=day_splits,
        stamp_7x7_es=np.round(stamp_ring_clean, 4).tolist(),
        resid_7x7_es=cent_ring["resid_7x7"],
    )

    # 4. Matched 8-Offset Spatial Controls (translating BOTH target + neighbor PRFs, identical sky & 39-50h rise search!)
    target_rise_dchi2 = best_positive_rise_dchi2(dt_tdb, lc_cols)
    spatial_ctrls = []
    for dx in (-4, 0, 4):
        for dy in (-4, 0, 4):
            if dx == 0 and dy == 0:
                continue
            cix, ciy = int(round(xc + dx)), int(round(yc + dy))
            cy0, cy1 = max(0, ciy - 3), min(ny, ciy + 4)
            cx0, cx1 = max(0, cix - 3), min(nx, cix + 4)
            csub = fl_g[:, cy0:cy1, cx0:cx1]
            cdiff = csub - np.nanmedian(csub[m_pre_all], axis=0)[None, :, :]
            cH, cW = cdiff.shape[1], cdiff.shape[2]
            cyy, cxx = np.mgrid[cy0:cy1, cx0:cx1]
            cp = fv2.sample_prf_on_stamp(prf_117, xc + dx, yc + dy, cxx, cyy).ravel()
            # Translate neighbor PRF(s) identically!
            cnb = [fv2.sample_prf_on_stamp(prf_117, nxp + dx, nyp + dy, cxx, cyy).ravel() for nxp, nyp in nb_xy]
            ccols = []
            for ci in range(cW):
                v = np.zeros((cH, cW))
                v[:, ci] = 1.0
                ccols.append(v.ravel())
            ccols.append((cyy - ciy).ravel())
            cD = np.column_stack([cp] + cnb + ccols)
            csol, _, _, _ = np.linalg.lstsq(cD, cdiff.reshape(len(t_icrf), cH * cW).T, rcond=None)
            clc = csol[0] - float(np.median(csol[0][m_pre_loc]))
            csig = float(1.4826 * np.median(np.abs(clc[m_pre_loc])))
            cmean = float(np.mean(clc[m_post_w]))
            cpk = float(np.median(clc[(dt_tdb >= 1.5) & (dt_tdb <= 2.6)]))
            csnr = cmean / (csig / math.sqrt(int(np.sum(m_post_w))))
            c_dchi2 = best_positive_rise_dchi2(dt_tdb, clc)
            spatial_ctrls.append(dict(
                dx=dx, dy=dy, same_column_as_sn=(dx == 0),
                mean_post_es=round(cmean, 3), pk_1d_es=round(cpk, 3),
                window_stat=round(csnr, 2),
                matched_2prf_rise_dchi2=c_dchi2,
            ))

    overlap_nulls = []
    for t_c in np.arange(-21.0, -4.0, 0.5):
        mp = (dt_tdb >= t_c - 4.4) & (dt_tdb < t_c - 0.1)
        ms = (dt_tdb >= t_c) & (dt_tdb <= t_c + 4.1)
        if np.sum(mp) < 300 or np.sum(ms) < 300 or abs(t_c - (-1.80)) < 4.5:
            continue
        if float(np.max(np.diff(dt_tdb[ms]))) > 1.0:
            continue
        b = float(np.median(lc_cols[mp]))
        s = float(1.4826 * np.median(np.abs(lc_cols[mp] - b)))
        overlap_nulls.append(round(float((np.mean(lc_cols[ms]) - b) / (s / math.sqrt(int(np.sum(ms))))), 2))

    t_sig_pre = float(1.4826 * np.median(np.abs(lc_cols[m_pre_loc])))
    t_mean_post = float(np.mean(lc_cols[m_post_w]))
    t_stat = t_mean_post / (t_sig_pre / math.sqrt(int(np.sum(m_post_w))))
    print(f"\nMatched 2-PRF positive-rise Delta chi2: target={target_rise_dchi2:.1f} vs max 8 controls={max(c['matched_2prf_rise_dchi2'] for c in spatial_ctrls):.1f}")

    # 5. SkyBoT @tess across 5 exact geocentric UTC epochs (onset, onset+8h, discovery, +1d, +2d)!
    skybot_v4 = query_skybot_detailed(round(RA_TNS, 6), round(DEC_TNS, 6), [
        ("primary_onset_utc", 2461286.314320),
        ("onset_plus_8h_utc", 2461286.647644),
        ("goto_discovery_utc", 2461288.114970),
        ("discovery_plus_1d_utc", 2461289.114970),
        ("discovery_plus_2d_utc", 2461290.114970),
    ], radius_arcsec=120.0)
    print("\nSkyBoT @tess detailed checks:", json.dumps(skybot_v4, indent=2))

    out = dict(
        ra_tns=RA_TNS, dec_tns=DEC_TNS,
        btjd_goto_tdb=btjd_goto_tdb,
        sectors=sec_info,
        s107_pca_vs_prf_mask_diff=dict(pca_only_ffi_files=pca_only_ffis, prf_only_ffi_files=prf_only_ffis),
        prf_enclosed_fractions=enc_frac,
        local_field_star_zp=local_zp,
        sky_and_neighbor_diagnostics=sky_diag,
        matched_window_centroid=cent_summary,
        controls_and_nulls=dict(
            target_mean_post_es=round(t_mean_post, 3),
            target_window_stat=round(t_stat, 2),
            target_matched_2prf_rise_dchi2=target_rise_dchi2,
            max_ctrl_matched_2prf_rise_dchi2=round(max(c["matched_2prf_rise_dchi2"] for c in spatial_ctrls), 2),
            spatial_8_controls=spatial_ctrls,
            overlapping_off_epoch_nulls=overlap_nulls,
            caveat="Controls displaced by 4 px share outer pixels with a 7x7 target stamp; normalized contrasts lack a Gaussian tail calibration.",
        ),
        skybot_tess_detailed=skybot_v4,
        preliminary_ccsn_selection_note=(
            "SN 2026aaoq was selected from 13 active on-silicon object-sector rows representing 10 distinct 2026 "
            "Southern CCSNe (SN 2026qbk, SN 2026fdp, and SN 2026aabq each recur across sectors) passing a <=17.8 mag "
            "discovery cut in strike3_ccsn_sbo_results.csv, where SN 2026aaoq had the largest preliminary peak "
            "statistic (50.2). The earlier automated 6-hr threshold crossing at -8.82 d occurred during elevated "
            "outer-sky background (median 355.56 e-/s at -8.82 d and 251.68 e-/s at -8.40 d vs 82.13 e-/s near "
            "onset; scattered light is plausible, while specific attribution to a perigee tail requires independent "
            "engineering telemetry)."
        ),
    )
    (V4_DIR / "step8a_aaoq_reextract_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n[STEP 8A PASS] Saved v4_build/step8a_aaoq_reextract_v4.json, ecliptic regression & FFI-keyed parquets!")


if __name__ == "__main__":
    main()
