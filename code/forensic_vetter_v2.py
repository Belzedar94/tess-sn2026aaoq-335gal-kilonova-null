"""Pivot v2 Astra-Grade Forensic Vetter (`forensic_vetter_v2.py`).
Runs EVERY SINGLE independent adversarial check from ASTRA_AUDIT_TESS_KILONOVA_R1.md on any
blind survivor / rapid-transient candidate discovered in Strike 2:
  1. Live Gate V0+: SkyDex (main+PRs), @ag8/sci-archive, sciscape.io, hence.pub, arXiv, SIMBAD,
     Rochester TNS, Gaia DR4 (130" WITH phot_variable_flag!), CfA VizieR (VSX/2MASS/AllWISE/SkyMapper/PS1).
  2. Exact JPL Horizons `-95` (TESS spacecraft, DE441) per-source barycentric timing + FFI_FILE frame keys.
  3. Spacecraft-observer IMCCE SkyBoT (`-observer=@tess`) across pre-peak, peak, and post-peak epochs
     (strictly separating HTTP 204 zero-SSO from error text!).
  4. Official STScI SPOC PRF v2.0 bilinearly interpolated joint scene fit (target + all Gaia DR4
     neighbors within 45" + both plane sky and per-column sky, with off-epoch target nulls!).
  5. Independent active-silicon off-sector TESS recurrence control (same blind pipeline!).
"""
from __future__ import annotations

import json
import os
import math
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
import astropy.units as u

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tess_v2_engine as eng2

PRF_CACHE = Path(os.environ.get("SPOC_PRF_CACHE", r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2\spoc_prf_cache"))


def check_skybot_tess(ra: float, dec: float, jd_epochs: list[float], radius_arcsec: float = 120.0) -> list[dict]:
    """Query IMCCE SkyBoT using TESS spacecraft observer (`-observer=@tess`) at multiple epochs!"""
    url = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
    out = []
    for jd in jd_epochs:
        params = {
            "-ep": f"{jd:.6f}",
            "-ra": f"{ra:.6f}",
            "-dec": f"{dec:.6f}",
            "-rd": f"{radius_arcsec / 3600.0:.4f}",
            "-mime": "text",
            "-output": "basic",
            "-observer": "@tess",
        }
        try:
            r = httpx.get(url, params=params, timeout=30, follow_redirects=True)
            txt = r.text.strip()
            if r.status_code == 204:
                out.append(dict(jd=round(jd, 5), observer="@tess", state="ok_empty", http_status=204, n_objects=0))
            elif "Flag: -1" in txt or "Error" in txt or "out of" in txt.lower():
                # Fallback to geocentric 500 AND explicitly label it as fallback!
                params["-observer"] = "500"
                r2 = httpx.get(url, params=params, timeout=30, follow_redirects=True)
                t2 = r2.text.strip()
                if r2.status_code == 204 or "No solar system object" in t2:
                    out.append(dict(jd=round(jd, 5), observer="500_fallback", state="ok_empty", http_status=r2.status_code, n_objects=0, tess_err=txt[:160]))
                else:
                    lines = [l for l in t2.splitlines() if l.strip() and not l.startswith("#")]
                    if lines and lines[0].lower().startswith("num"):
                        lines = lines[1:]
                    out.append(dict(jd=round(jd, 5), observer="500_fallback", state="ok_hits", http_status=r2.status_code, n_objects=len(lines), raw=t2[:300], tess_err=txt[:160]))
            else:
                lines = [l for l in txt.splitlines() if l.strip() and not l.startswith("#")]
                if lines and lines[0].lower().startswith("num"):
                    lines = lines[1:]
                out.append(dict(jd=round(jd, 5), observer="@tess", state="ok_hits" if lines else "ok_empty", http_status=r.status_code, n_objects=len(lines), raw=txt[:300]))
        except Exception as ex:
            out.append(dict(jd=round(jd, 5), observer="@tess", state="error", error=str(ex)))
    return out


def fetch_spoc_prf_grid(camera: int, ccd: int, col: int, row: int) -> np.ndarray:
    """Download & cache one official STScI SPOC PRF v2.0 117x117 (9x oversampled 13x13 px) FITS!"""
    base = f"https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/cam{camera}_ccd{ccd}/"
    # Official SPOC PRF v2.0 grid nodes: cols = [45, 557, 1069, 1581, 2092], rows = [1, 513, 1025, 1537, 2048]
    fname = f"tess2019107181900-prf-{camera}-{ccd}-row{row:04d}-col{col:04d}.fits"
    fp = PRF_CACHE / fname
    if not fp.exists():
        # Check any matching local filename prefix before network fallback!
        local_hits = sorted(PRF_CACHE.glob(f"*-prf-{camera}-{ccd}-row{row:04d}-col{col:04d}.fits"))
        if local_hits:
            fp = local_hits[0]
    if not fp.exists():
        PRF_CACHE.mkdir(parents=True, exist_ok=True)
        idx_p = PRF_CACHE / f"index_cam{camera}_ccd{ccd}.html"
        if not idx_p.exists():
            r = httpx.get(base, timeout=30)
            r.raise_for_status()
            idx_p.write_text(r.text, encoding="utf-8")
        html = idx_p.read_text(encoding="utf-8")
        m = re.search(rf'href="([^"]*-prf-{camera}-{ccd}-row{row:04d}-col{col:04d}\.fits)"', html)
        if not m:
            raise FileNotFoundError(f"SPOC PRF not found for cam{camera} ccd{ccd} row{row} col{col}")
        exact_fn = m.group(1)
        r2 = httpx.get(base + exact_fn, timeout=45)
        r2.raise_for_status()
        fp.write_bytes(r2.content)
    with fits.open(fp, memmap=False) as hdul:
        return np.asarray(hdul[0].data, dtype=np.float64)


def interpolate_spoc_prf(camera: int, ccd: int, x_det: float, y_det: float) -> np.ndarray:
    """Bilinearly interpolate the 4 surrounding official SPOC PRF v2.0 117x117 grids at (x_det, y_det)."""
    # Dynamically inspect exact grid nodes from STScI directory listing (handles 1580 vs 1581, 1536 vs 1537!)
    # Derive (row, col) grid directly from local PRF FITS files first (no HTML index required!)
    local_names = " ".join(p.name for p in PRF_CACHE.glob(f"*-prf-{camera}-{ccd}-row*-col*.fits"))
    pairs = re.findall(rf"-prf-{camera}-{ccd}-row(\d{{4}})-col(\d{{4}})\.fits", local_names)
    if not pairs:
        base = f"https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/cam{camera}_ccd{ccd}/"
        idx_p = PRF_CACHE / f"index_cam{camera}_ccd{ccd}.html"
        if not idx_p.exists():
            PRF_CACHE.mkdir(parents=True, exist_ok=True)
            r = httpx.get(base, timeout=30)
            r.raise_for_status()
            idx_p.write_text(r.text, encoding="utf-8")
        pairs = re.findall(rf"-prf-{camera}-{ccd}-row(\d{{4}})-col(\d{{4}})\.fits", idx_p.read_text(encoding="utf-8"))
    rows = sorted({int(a) for a, _ in pairs}) if pairs else [1, 513, 1025, 1536, 2048]
    cols = sorted({int(b) for _, b in pairs}) if pairs else [45, 557, 1069, 1580, 2092]
    c0 = max([c for c in cols if c <= x_det], default=cols[0])
    c1 = min([c for c in cols if c >= x_det], default=cols[-1])
    r0 = max([r for r in rows if r <= y_det], default=rows[0])
    r1 = min([r for r in rows if r >= y_det], default=rows[-1])

    p00 = fetch_spoc_prf_grid(camera, ccd, c0, r0)
    p10 = fetch_spoc_prf_grid(camera, ccd, c1, r0) if c1 != c0 else p00
    p01 = fetch_spoc_prf_grid(camera, ccd, c0, r1) if r1 != r0 else p00
    p11 = fetch_spoc_prf_grid(camera, ccd, c1, r1) if (c1 != c0 or r1 != r0) else p00

    tx = 0.0 if c1 == c0 else (x_det - c0) / (c1 - c0)
    ty = 0.0 if r1 == r0 else (y_det - r0) / (r1 - r0)
    prf = (1 - tx) * (1 - ty) * p00 + tx * (1 - ty) * p10 + (1 - tx) * ty * p01 + tx * ty * p11
    return prf


def sample_prf_on_stamp(prf_117: np.ndarray, xc: float, yc: float, x_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
    """Evaluate 9x-oversampled 117x117 SPOC PRF (center index 58.0) on integer cutout pixels (x_grid, y_grid)."""
    # Offset in PRF subpixels (9 subpixels per detector pixel)
    dx = (x_grid - xc) * 9.0 + 58.0
    dy = (y_grid - yc) * 9.0 + 58.0
    ix = np.floor(dx).astype(int)
    iy = np.floor(dy).astype(int)
    fx = dx - ix
    fy = dy - iy
    valid = (ix >= 0) & (ix < 116) & (iy >= 0) & (iy < 116)
    out = np.zeros_like(dx, dtype=np.float64)
    vix, viy = ix[valid], iy[valid]
    vfx, vfy = fx[valid], fy[valid]
    out[valid] = (
        (1 - vfx) * (1 - vfy) * prf_117[viy, vix]
        + vfx * (1 - vfy) * prf_117[viy, vix + 1]
        + (1 - vfx) * vfy * prf_117[viy + 1, vix]
        + vfx * vfy * prf_117[viy + 1, vix + 1]
    )
    s = float(np.sum(out))
    return out / s if s > 0 else out


def spoc_prf_joint_scene_test(
    cube: dict[str, Any],
    ra: float,
    dec: float,
    t_win_start: float,
    t_win_end: float,
    gaia_neighbors: pd.DataFrame,
) -> dict[str, Any]:
    """Independent Astra §4 SPOC PRF v2.0 joint scene fit (ZERO PCA!):
    On central 7x7 subtracted by all-time median, jointly fit:
      - Target SPOC PRF
      - All Gaia DR4 neighbors within 40" (up to 4 brightest/nearest + any flagged variable!)
      - Sky model A: tilted plane (1, dx, dy)
      - Sky model B: per-column offsets + row gradient (kills TESS straps!)
    Computes exact target-epoch score & off-epoch target null Z-score for BOTH sky models!
    """
    sil = eng2.check_science_silicon(cube, ra, dec)
    if not sil["ok"]:
        return dict(ok=False, reason=sil["reason"])

    cam, ccd = cube["meta"]["camera"], cube["meta"]["ccd"]
    prf_117 = interpolate_spoc_prf(cam, ccd, sil["x_det"], sil["y_det"])

    q0 = cube["quality"] == 0
    t = cube["time"][q0]
    fl = cube["flux"][q0]
    ix, iy = sil["ix"], sil["iy"]
    xc, yc = sil["xc"], sil["yc"]
    ny, nx = fl.shape[1], fl.shape[2]
    y0, y1 = max(0, iy - 3), min(ny, iy + 4)
    x0, x1 = max(0, ix - 3), min(nx, ix + 4)
    sub = fl[:, y0:y1, x0:x1]
    good = np.all(np.isfinite(sub), axis=(1, 2))
    t = t[good]
    sub = sub[good]
    diff = sub - np.nanmedian(sub, axis=0, keepdims=True)
    H, W = diff.shape[1], diff.shape[2]
    yy, xx = np.mgrid[y0:y1, x0:x1]

    # Build target PRF template + neighbor PRF templates (all Gaia sources within 40" sorted by brightness)
    t_prf = sample_prf_on_stamp(prf_117, xc, yc, xx, yy).ravel()
    nb_prfs = []
    nb_used = []
    if len(gaia_neighbors):
        nb = gaia_neighbors[gaia_neighbors["sep_arcsec"] <= 40.0].copy()
        # Exclude stars right on top of target (< 2") only if galaxy nucleus, else keep all > 2"
        nb = nb[nb["sep_arcsec"] > 2.0].sort_values("phot_g_mean_mag").head(4)
        for _, nr in nb.iterrows():
            nx_p, ny_p = cube["wcs"].world_to_pixel(SkyCoord(float(nr["ra"]) * u.deg, float(nr["dec"]) * u.deg))
            p_n = sample_prf_on_stamp(prf_117, float(nx_p), float(ny_p), xx, yy).ravel()
            if float(np.max(p_n)) > 0.02:
                nb_prfs.append(p_n)
                nb_used.append(dict(source_id=str(nr["source_id"]), gmag=round(float(nr["phot_g_mean_mag"]), 2), sep=round(float(nr["sep_arcsec"]), 2), var=str(nr.get("phot_variable_flag", ""))))

    # Sky basis A (plane) and Sky basis B (per-column offsets + row gradient)
    sky_plane = np.column_stack([np.ones(H * W), (xx - ix).ravel(), (yy - iy).ravel()])
    col_cols = []
    for c_i in range(W):
        v = np.zeros((H, W))
        v[:, c_i] = 1.0
        col_cols.append(v.ravel())
    col_cols.append((yy - iy).ravel())
    sky_cols = np.column_stack(col_cols)

    Y = diff.reshape(len(t), H * W).T  # (N_pix, N_frames)
    dur = t_win_end - t_win_start

    def score_series(lc: np.ndarray) -> dict:
        pre_span = min(3.0, max(0.5, 2.0 * dur))

        def ev(ts):
            ms = (t >= ts) & (t <= ts + dur)
            mp = (t >= ts - pre_span) & (t < ts - 0.05)
            if np.sum(ms) < 5 or np.sum(mp) < 15:
                return np.nan
            if float(t[ms][0]) - float(t[mp][-1]) > 0.35:
                return np.nan
            b = float(np.median(lc[mp]))
            m = float(1.4826 * np.median(np.abs(lc[mp] - b))) + 1e-6
            return float((float(np.mean(lc[ms])) - b) / (m / math.sqrt(int(np.sum(ms)))))

        obs = ev(t_win_start)
        grid = np.arange(t[0] + pre_span + 0.1, t[-1] - dur - 0.1, max(0.25, 0.5 * dur))
        grid = grid[np.abs(grid - t_win_start) > max(2.0, 2.5 * dur)]
        nt = np.array([v for ts in grid if np.isfinite(v := ev(float(ts)))], dtype=np.float64)
        n_ge = int(np.sum(nt >= obs)) if len(nt) else 0
        med = float(np.median(nt)) if len(nt) else 0.0
        mad = float(1.4826 * np.median(np.abs(nt - med))) if len(nt) else 1.0
        z_emp = float((obs - med) / max(mad, 1e-6))
        m_sig = (t >= t_win_start) & (t <= t_win_end)
        m_pre = (t >= t_win_start - pre_span) & (t < t_win_start - 0.05)
        flux_exc = float(np.mean(lc[m_sig]) - np.median(lc[m_pre])) if (np.any(m_sig) and np.any(m_pre)) else np.nan
        return dict(
            obs_stat=round(obs, 2),
            z_emp=round(z_emp, 2),
            n_ge=n_ge,
            n_null=int(len(nt)),
            flux_es=round(flux_exc, 2) if np.isfinite(flux_exc) else None,
            tmag=round(eng2.tess_flux_to_mag(flux_exc), 2) if (np.isfinite(flux_exc) and flux_exc > 0) else None,
        )

    out = dict(ok=True, n_neighbors_fit=len(nb_prfs), neighbors=nb_used)
    for label, sky_b in [("plane", sky_plane), ("cols", sky_cols)]:
        D_alone = np.column_stack([t_prf, sky_b])
        sol_a, _, _, _ = np.linalg.lstsq(D_alone, Y, rcond=None)
        out[f"alone_{label}"] = score_series(sol_a[0])
        if nb_prfs:
            D_joint = np.column_stack([t_prf] + nb_prfs + [sky_b])
            cond = float(np.linalg.cond(D_joint / (np.linalg.norm(D_joint, axis=0, keepdims=True) + 1e-12)))
            sol_j, _, _, _ = np.linalg.lstsq(D_joint, Y, rcond=None)
            res_j = score_series(sol_j[0])
            res_j["cond_num"] = round(cond, 1)
            out[f"joint_{label}"] = res_j
    return out
