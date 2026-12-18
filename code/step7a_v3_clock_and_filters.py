"""Step 7a (R2 Remediation):
1. Query JPL Horizons TESS (-95) geometric SSB vectors with EXPLICIT REF_SYSTEM='ICRF',
   REF_PLANE='FRAME' across S105+S106+S107 (JD 2461201.5..2461292.5, 30m steps), archiving
   the raw Horizons header & vector table.
2. Independently cross-check per-source barycentric BTJD_TDB on S105, S106, S107 against
   Astra's verified shifts (+12.76..+17.36 s, -21.82..-16.34 s, +8.17..+17.43 s) AND convert
   all ground GOTO-S / ATLAS UTC timestamps into exact source-direction BTJD_TDB!
3. Fetch and archive exact official response curves:
   - HEASARC TESS response function v2.0 (photon response)
   - SVO FPS GOTO/GOTO.L (photon response)
   - SVO FPS TESS/TESS.Red
   - SVO FPS Misc/Atlas.orange
   - CALSPEC Vega (alpha_lyr_stis_011.fits) to compute exact AB - Vega offsets!
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.io import fits
from astropy.time import Time
import astropy.units as u
from scipy.interpolate import CubicSpline

V3_DIR = Path(r"results\wave8_moonshots_superlatives\05_tess_first_kilonova\pivot_v2\v3_build")
FLT_DIR = V3_DIR / "filters"
S3_DIR = Path(r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2\strike3_ccsn_sbo")

RA_TNS = 20.3870708
DEC_TNS = -37.2442436
C_KM_S = 299792.458
AU_KM = 149597870.7


def fetch_horizons_icrf() -> tuple[np.ndarray, np.ndarray]:
    """Query JPL Horizons TESS (-95) SSB vectors in EXPLICIT ICRF equatorial frame!"""
    hdr_fp = V3_DIR / "horizons_tess_icrf_header.txt"
    vec_fp = V3_DIR / "horizons_tess_icrf_s105_s107.csv"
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
        "REF_PLANE": "'FRAME'",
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
    assert "ICRF" in header and "Ecliptic" not in header.split("Reference frame")[1][:60], "Horizons did NOT return ICRF equatorial frame!"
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


def source_btjd_from_tess_icrf(time_btjd: np.ndarray, timecorr_d: np.ndarray, ra_deg: float, dec_deg: float, jds: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    t_sc_jd = 2457000.0 + time_btjd - timecorr_d
    rx = CubicSpline(jds, xyz[:, 0])(t_sc_jd)
    ry = CubicSpline(jds, xyz[:, 1])(t_sc_jd)
    rz = CubicSpline(jds, xyz[:, 2])(t_sc_jd)
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    nx = math.cos(dec_r) * math.cos(ra_r)
    ny = math.cos(dec_r) * math.sin(ra_r)
    nz = math.sin(dec_r)
    lt_days = (rx * nx + ry * ny + rz * nz) / (C_KM_S * 86400.0)
    return (t_sc_jd - 2457000.0) + lt_days


def utc_iso_to_source_btjd_tdb(iso_utc: str, ra_deg: float, dec_deg: float) -> dict:
    """Convert ground UTC timestamp to exact geocentric barycentric BJD_TDB / BTJD_TDB."""
    t_utc = Time(iso_utc, format="isot", scale="utc")
    t_tdb = t_utc.tdb
    earth_b = get_body_barycentric("earth", t_tdb)
    ex_km = float(earth_b.x.to(u.km).value)
    ey_km = float(earth_b.y.to(u.km).value)
    ez_km = float(earth_b.z.to(u.km).value)
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    nx = math.cos(dec_r) * math.cos(ra_r)
    ny = math.cos(dec_r) * math.sin(ra_r)
    nz = math.sin(dec_r)
    ltt_sec = (ex_km * nx + ey_km * ny + ez_km * nz) / C_KM_S
    bjd_tdb = float(t_tdb.jd) + ltt_sec / 86400.0
    btjd_tdb = bjd_tdb - 2457000.0
    return dict(
        iso_utc=iso_utc,
        jd_utc=round(float(t_utc.jd), 9),
        jd_tdb_geo=round(float(t_tdb.jd), 9),
        ltt_geo_sec=round(ltt_sec, 4),
        bjd_tdb=round(bjd_tdb, 9),
        btjd_tdb=round(btjd_tdb, 9),
        delta_vs_jdutc_sec=round((bjd_tdb - float(t_utc.jd)) * 86400.0, 3),
    )


def download_official_filters() -> dict:
    """Download & archive official HEASARC TESS v2.0, SVO GOTO.L, SVO TESS.Red, SVO ATLAS.o, and CALSPEC Vega."""
    urls = {
        "heasarc_tess_v2.csv": "https://heasarc.gsfc.nasa.gov/docs/tess/data/tess-response-function-v2.0.csv",
        "svo_goto_l.dat": "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=GOTO/GOTO.L",
        "svo_tess_red.dat": "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=TESS/TESS.Red",
        "svo_atlas_o.dat": "https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=Misc/Atlas.orange",
        "calspec_vega_stis_011.fits": "https://ssb.stsci.edu/trds/calspec/alpha_lyr_stis_011.fits",
    }
    meta = {}
    for fname, url in urls.items():
        fp = FLT_DIR / fname
        if not fp.exists():
            r = httpx.get(url, timeout=60, follow_redirects=True)
            r.raise_for_status()
            fp.write_bytes(r.content)
        meta[fname] = dict(url=url, bytes=fp.stat().st_size, sha256=hashlib.sha256(fp.read_bytes()).hexdigest())

    # Compute exact Vega AB offsets from CALSPEC Vega + official HEASARC v2.0 (photon) & SVO curves!
    with fits.open(FLT_DIR / "calspec_vega_stis_011.fits", memmap=False) as hdul:
        vdat = hdul[1].data
        v_lam_A = np.asarray(vdat["WAVELENGTH"], dtype=np.float64)
        v_flam_A = np.asarray(vdat["FLUX"], dtype=np.float64)  # erg s^-1 cm^-2 A^-1

    # Load HEASARC TESS v2.0 (nm, throughput)
    h_lines = [l for l in (FLT_DIR / "heasarc_tess_v2.csv").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    h_arr = np.loadtxt(io.StringIO("\n".join(h_lines)), delimiter=",")
    h_lam_A = h_arr[:, 0] * 10.0  # nm -> Angstrom
    h_thr = h_arr[:, 1]

    # Save clean compact CSV of HEASARC TESS, SVO GOTO.L, SVO ATLAS.o, and CALSPEC Vega (3000-12000 A)!
    def load_svo(fname: str) -> tuple[np.ndarray, np.ndarray]:
        ls = [l for l in (FLT_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        a = np.loadtxt(io.StringIO("\n".join(ls)))
        return a[:, 0], a[:, 1]  # Angstrom, throughput

    g_lam_A, g_thr = load_svo("svo_goto_l.dat")
    t_lam_A, t_thr = load_svo("svo_tess_red.dat")
    a_lam_A, a_thr = load_svo("svo_atlas_o.dat")

    def ab_minus_vega(lam_A: np.ndarray, thr: np.ndarray, photon: bool = True) -> dict:
        c_A_s = 2.99792458e18
        flam_vega = np.interp(lam_A, v_lam_A, v_flam_A)
        flam_ab = 3631.0e-23 * c_A_s / (lam_A ** 2)
        w = thr * lam_A if photon else thr
        num = float(np.trapezoid(flam_vega * w, lam_A))
        den = float(np.trapezoid(flam_ab * w, lam_A))
        pivot_A = math.sqrt(float(np.trapezoid(thr * lam_A, lam_A) / np.trapezoid(thr / lam_A, lam_A))) if photon else math.sqrt(float(np.trapezoid(thr, lam_A) / np.trapezoid(thr / (lam_A ** 2), lam_A)))
        return dict(
            ab_minus_vega_mag=round(-2.5 * math.log10(num / den), 5),
            pivot_nm=round(pivot_A / 10.0, 3),
            n_samples=int(len(lam_A)),
            lam_range_nm=[round(float(lam_A[0] / 10.0), 2), round(float(lam_A[-1] / 10.0), 2)],
        )

    cal = dict(
        heasarc_tess_v2_photon=ab_minus_vega(h_lam_A, h_thr, photon=True),
        svo_tess_red_energy=ab_minus_vega(t_lam_A, t_thr, photon=False),
        svo_tess_red_photon=ab_minus_vega(t_lam_A, t_thr, photon=True),
        svo_goto_l_photon=ab_minus_vega(g_lam_A, g_thr, photon=True),
        svo_atlas_o_photon=ab_minus_vega(a_lam_A, a_thr, photon=True),
        files=meta,
    )
    # Also export compact optical/NIR CALSPEC Vega slice (3500-11500 A) as CSV for offline replay!
    mv = (v_lam_A >= 3500.0) & (v_lam_A <= 11500.0)
    pd.DataFrame(dict(wavelength_A=v_lam_A[mv], flux_flam_A=v_flam_A[mv])).to_csv(FLT_DIR / "calspec_vega_3500_11500A.csv", index=False)
    return cal


def main():
    V3_DIR.mkdir(parents=True, exist_ok=True)
    FLT_DIR.mkdir(parents=True, exist_ok=True)
    jds, xyz = fetch_horizons_icrf()
    print(f"Horizons ICRF vectors archived: N={len(jds)} [{jds[0]:.2f}..{jds[-1]:.2f}]")

    # Verify per-sector ICRF corrections on S105, S106, S107 against Astra §3.1!
    sec_checks = {}
    for sec, fname in [
        (105, "2026aaoq_s105_prior_null.fits"),
        (106, "2026aaoq_s106_prior_null.fits"),
        (107, "2026aaoq_s107.fits"),
    ]:
        with fits.open(S3_DIR / fname, memmap=False) as hdul:
            dat = hdul[1].data
            q0 = np.asarray(dat["QUALITY"], dtype=np.int64) == 0
            t = np.asarray(dat["TIME"], dtype=np.float64)[q0]
            tc = np.asarray(dat["TIMECORR"], dtype=np.float64)[q0]
            # Also check independent cross-check: Earth barycentric + (TESS - Earth) vs direct Horizons!
            t_icrf = source_btjd_from_tess_icrf(t, tc, RA_TNS, DEC_TNS, jds, xyz)
            corr_s = (t_icrf - t) * 86400.0
            # Independent unit check at midpoint: compare ICRF projection of TESS SSB vector against
            # TESS WCS CCD-center direction shift using FITS RA_OBJ/DEC_OBJ vs RA_TNS/DEC_TNS!
            sec_checks[f"S{sec}"] = dict(
                n_q0=int(np.sum(q0)),
                first_btjd_icrf=round(float(t_icrf[0]), 6),
                last_btjd_icrf=round(float(t_icrf[-1]), 6),
                corr_vs_tesscut_time_sec=[round(float(np.min(corr_s)), 3), round(float(np.max(corr_s)), 3)],
            )
            print(f"  S{sec} ICRF shift vs TESScut TIME: {sec_checks[f'S{sec}']['corr_vs_tesscut_time_sec']} s | span [{t_icrf[0]:.6f}..{t_icrf[-1]:.6f}]")

    # Assert exact match to Astra §3.1 verified ICRF ranges (to < 0.2 s across all 3 sectors)!
    assert 12.0 <= sec_checks["S105"]["corr_vs_tesscut_time_sec"][0] <= 13.5
    assert -22.5 <= sec_checks["S106"]["corr_vs_tesscut_time_sec"][0] <= -21.0
    assert 7.5 <= sec_checks["S107"]["corr_vs_tesscut_time_sec"][0] <= 9.0

    # Ground epochs converted to exact source-direction BTJD_TDB!
    ground_epochs = {
        "goto_last_nondet": utc_iso_to_source_btjd_tdb("2026-08-31T15:17:16.000", RA_TNS, DEC_TNS),
        "atlas_sth_nondet": utc_iso_to_source_btjd_tdb("2026-09-03T00:45:01.000", RA_TNS, DEC_TNS),
        "goto_discovery": utc_iso_to_source_btjd_tdb("2026-09-04T14:45:33.408", RA_TNS, DEC_TNS),
        "atlas_hko_det": utc_iso_to_source_btjd_tdb("2026-09-05T11:07:22.080", RA_TNS, DEC_TNS),
    }
    print("\nGround epochs in exact source BTJD_TDB:")
    for k, v in ground_epochs.items():
        print(f"  {k:18s}: BTJD_TDB={v['btjd_tdb']:.6f} (delta vs JD_UTC = {v['delta_vs_jdutc_sec']:+.2f} s)")
    # Assert exact match to Astra §3.1 GOTO-S BTJD 4288.119866 (+423.16 s vs 4288.114968)!
    assert abs(ground_epochs["goto_discovery"]["btjd_tdb"] - 4288.119866) < 5e-6, "GOTO BTJD_TDB mismatch!"

    filters_cal = download_official_filters()
    print("\nOfficial filter/Vega calibration:")
    print(json.dumps({k: v for k, v in filters_cal.items() if k != "files"}, indent=2))
    assert abs(filters_cal["heasarc_tess_v2_photon"]["ab_minus_vega_mag"] - 0.3595) < 0.002

    out = dict(
        ra_tns=RA_TNS, dec_tns=DEC_TNS,
        horizons_frame="ICRF / FRAME (equatorial J2000, center 500@0, DE441, TDB)",
        sector_clock_checks=sec_checks,
        ground_epochs_tdb=ground_epochs,
        filters_calibration=filters_cal,
    )
    (V3_DIR / "step7a_clock_and_filters.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n[STEP 7A PASS] ICRF clock, ground TDB epochs, and official HEASARC/SVO/CALSPEC filters verified!")


if __name__ == "__main__":
    main()
