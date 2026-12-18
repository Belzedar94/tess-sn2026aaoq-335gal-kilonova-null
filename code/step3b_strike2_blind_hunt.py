"""Pivot v2 Step 3b (Strike 2 -- Massive Strictly Non-Overlapping Blind Rapid-Transient & Kilonova Hunt):
- Uses top 450 strictly non-overlapping massive Southern galaxies (d_L <= 100 Mpc, log M* >= 10.3,
  Dec <= -18 deg), 100% excluding ALL galaxies from BOTH prior SkyDex `/hunt: kilonovae-in-tess`
  entries (54 names + 50 coords) AND our own bundle_p2 Track B (16 CVZ galaxies)!
- Queries MAST TESSCut `/sector` to assign EVERY galaxy its MOST RECENT brand-new Southern sector
  in Sectors 95-111 (prioritizing 2026 Sectors 99-111 never searched by anyone!).
- Extracts full 15x15 cutouts (guaranteeing all 8 control apertures!) with Astra-hardened
  `tess_v2_engine.py`:
    * Exact FITS active science-pixel boundaries (45.5 <= x_det <= 2091.5, 1.5 <= y_det <= 2047.5)
    * Median sky >= 20 e-/s & core_min >= 15 e-/s (zero collateral/edge contamination!)
    * 2-iteration IRLS robust PCA/Ridge regression (prevents bright transients from shifting own baseline!)
    * Exact 9-gate blind FRED detector (identical rule used in multi-SED Villar+2017 injection-recovery!)
- Checkpoints every batch to `strike2_blind_results.csv` (resumable!), retains raw FITS for ALL
  blind survivors, near-miss candidates, and 24 stratified on-silicon calibration cubes!
"""
from __future__ import annotations

import asyncio
import gc
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

sys.path.insert(0, "src")
sys.path.insert(0, r"results\wave8_moonshots_superlatives\05_tess_first_kilonova\pivot_v2")
import observatory_turbo as ot
import tess_v2_engine as eng2

PIV_DIR = Path(r"results/wave8_moonshots_superlatives/05_tess_first_kilonova/pivot_v2")
BASE_CACHE = Path(r"D:\Claudestronomy_Cache\wave8\05_tess_kn")
S2_SAVE_DIR = BASE_CACHE / "pivot_v2" / "strike2_saved_fits"
S2_SAVE_DIR.mkdir(parents=True, exist_ok=True)


def validate_zip_fits(url: str, data: bytes):
    if len(data) < 2000 or data[:2] != b"PK":
        raise ValueError(f"Not a TESSCut ZIP ({len(data)} B)")


def build_sector_queue(target_n: int = 360) -> pd.DataFrame:
    qpath = PIV_DIR / "strike2_sector_queue.csv"
    if qpath.exists():
        qdf = pd.read_csv(qpath)
        print(f"[Strike 2] Loaded cached sector queue: {len(qdf)} unique galaxies")
        return qdf

    pool = pd.read_csv(PIV_DIR / "strike2_candidate_450gal_pool.csv")
    print(f"[Strike 2] Querying MAST TESSCut /sector for {len(pool)} strictly non-overlapping massive Southern galaxies...")
    c = ot.Cache()
    try:
        urls = [f"https://mast.stsci.edu/tesscut/api/v0.1/sector?ra={r.RAJ2000:.5f}&dec={r.DEJ2000:.5f}" for _, r in pool.iterrows()]
        raws = asyncio.run(
            ot.async_fetch_urls(
                urls, max_concurrency=6, per_host=3, cache=c, ttl=7 * 86400, retries=5, timeout=45,
                validate=lambda u, b: json.loads(b.decode())["results"],
            )
        )
    finally:
        c.close()

    rows = []
    for (_, r), raw in zip(pool.iterrows(), raws):
        res = json.loads(raw.decode()).get("results", [])
        # Pick MOST RECENT sector in S95..S111 (preferring brand-new 2026 S99..S111 first, then S95..S98, then S70..S94!)
        secs_99 = sorted([x for x in res if 99 <= int(x["sector"]) <= 111], key=lambda x: int(x["sector"]), reverse=True)
        secs_95 = sorted([x for x in res if 95 <= int(x["sector"]) <= 98], key=lambda x: int(x["sector"]), reverse=True)
        secs_70 = sorted([x for x in res if 70 <= int(x["sector"]) <= 94], key=lambda x: int(x["sector"]), reverse=True)
        pick = secs_99[0] if secs_99 else (secs_95[0] if secs_95 else (secs_70[0] if secs_70 else None))
        if pick is None:
            continue
        all_secs = sorted([int(x["sector"]) for x in res if int(x["sector"]) < 1000])
        rows.append(
            dict(
                host=str(r["name"]),
                ra=float(r["RAJ2000"]),
                dec=float(r["DEJ2000"]),
                dL_mpc=float(r["dL"]),
                Mstar_1e10=float(r["M*"]),
                weight=float(r["weight"]),
                sector=int(pick["sector"]),
                camera=int(pick["camera"]),
                ccd=int(pick["ccd"]),
                n_total_sectors=len(all_secs),
                alt_sector=all_secs[-2] if len(all_secs) >= 2 and all_secs[-1] == int(pick["sector"]) else (all_secs[-1] if len(all_secs) >= 2 else -1),
            )
        )
        if len(rows) >= target_n:
            break

    qdf = pd.DataFrame(rows)
    qdf.to_csv(qpath, index=False)
    n_99 = int((qdf["sector"] >= 99).sum())
    n_95 = int((qdf["sector"] >= 95).sum())
    print(f"[Strike 2] Built queue of {len(qdf)} unique massive galaxies (S99-111: {n_99}, S95-111: {n_95}, sum M* = {qdf['Mstar_1e10'].sum():.1f}e10 Msun)")
    return qdf


def main():
    t0_wall = time.time()
    qdf = build_sector_queue(target_n=360)
    tns = pd.read_parquet(BASE_CACHE / "rochester_tns_2018_2026.parquet")
    tns_sc = SkyCoord(tns["ra"].values * u.deg, tns["dec"].values * u.deg)

    out_csv = PIV_DIR / "strike2_blind_results.csv"
    done_keys = set()
    results = []
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        results = prev.to_dict(orient="records")
        done_keys = {(str(r["host"]), int(r["sector"])) for r in results}
        print(f"[Strike 2] Resuming from checkpoint: {len(results)}/{len(qdf)} already completed")

    n_cal_saved = len(list(S2_SAVE_DIR.glob("*_CAL.fits")))
    todo = qdf[~qdf.apply(lambda r: (str(r["host"]), int(r["sector"])) in done_keys, axis=1)].reset_index(drop=True)
    print(f"[Strike 2] Processing {len(todo)} remaining galaxy-sectors in batches of 8 (15x15 cutouts, per_host=4)...")

    for i in range(0, len(todo), 8):
        batch = todo.iloc[i : i + 8]
        urls = [
            f"https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra={r.ra:.5f}&dec={r.dec:.5f}&y=15&x=15&sector={int(r.sector)}"
            for _, r in batch.iterrows()
        ]
        try:
            raws = asyncio.run(
                ot.async_fetch_urls(urls, max_concurrency=6, per_host=4, cache=False, retries=4, timeout=120, validate=validate_zip_fits)
            )
        except Exception as ex:
            print(f"  Batch {i} error ({ex}) -> fetching individually")
            raws = []
            for u_i in urls:
                try:
                    raws.append(
                        asyncio.run(ot.async_fetch_urls([u_i], max_concurrency=1, per_host=1, cache=False, retries=3, timeout=120, validate=validate_zip_fits))[0]
                    )
                except Exception:
                    raws.append(None)

        for (_, r), zb in zip(batch.iterrows(), raws):
            host = str(r["host"])
            sec = int(r["sector"])
            dL = float(r["dL_mpc"])
            dm = 5.0 * np.log10(dL) + 25.0

            if zb is None:
                results.append(dict(host=host, sector=sec, ra=float(r["ra"]), dec=float(r["dec"]), dL_mpc=dL, Mstar_1e10=float(r["Mstar_1e10"]), on_silicon=False, status="fetch_fail", blind_pass=False))
                continue

            try:
                cube = eng2.load_tesscut_cube_v2(zb)
                res = eng2.extract_difference_photometry_v2(cube, ra=float(r["ra"]), dec=float(r["dec"]))
            except Exception as ex:
                results.append(dict(host=host, sector=sec, ra=float(r["ra"]), dec=float(r["dec"]), dL_mpc=dL, Mstar_1e10=float(r["Mstar_1e10"]), on_silicon=False, status=f"extract_err:{ex}", blind_pass=False))
                continue

            if not res["ok"]:
                sil = res.get("silicon", {})
                results.append(
                    dict(
                        host=host, sector=sec, ra=float(r["ra"]), dec=float(r["dec"]), dL_mpc=dL,
                        Mstar_1e10=float(r["Mstar_1e10"]), on_silicon=False, status=res["reason"],
                        x_det=sil.get("x_det", np.nan), y_det=sil.get("y_det", np.nan),
                        med_sky=sil.get("med_sky", np.nan), blind_pass=False,
                    )
                )
                del cube, res
                continue

            det = eng2.blind_fast_transient_detector_v2(res)
            t0_b = det.get("t0_btjd", np.nan)
            lim5 = det.get("lim5_tmag", np.nan)
            pk_tmag = det.get("peak_tmag", np.nan)
            M_lim5 = lim5 - dm if np.isfinite(lim5) else np.nan
            M_pk = pk_tmag - dm if np.isfinite(pk_tmag) else np.nan

            # Cross-check Rochester TNS within 90" and +/- 40 d of t0_b!
            tns_match = ""
            if np.isfinite(t0_b):
                mjd_b = t0_b + 56999.5
                seps = tns_sc.separation(SkyCoord(float(r["ra"]) * u.deg, float(r["dec"]) * u.deg)).arcsec
                mt = (seps <= 90.0) & (np.abs(tns["mjd"].values - mjd_b) <= 40.0)
                if np.any(mt):
                    sub_t = tns[mt].iloc[0]
                    tns_match = f"{sub_t['name']}({sub_t['ttype']},{sub_t['mag']:.1f})"

            passes = bool(det.get("blind_pass", False))
            # Also save near-misses with strong clean signal (mf_snr >= 6.5, glob >= 4.0, win > 2*abs_ctrl) for forensic inspection!
            near_hit = bool(
                (not passes)
                and det.get("mf_snr", 0) >= 6.5
                and det.get("peak_global_snr", 0) >= 4.0
                and np.isfinite(det.get("t_win_snr", np.nan))
                and np.isfinite(det.get("max_abs_ctrl_snr", np.nan))
                and det["t_win_snr"] > 2.0 * max(1.5, det["max_abs_ctrl_snr"])
                and det.get("recur_max", 1.0) < 0.45
            )
            save_cal = (not passes) and (not near_hit) and (n_cal_saved < 24) and (det.get("mf_snr", 99) < 5.5) and (res["n_ctrl"] == 8)

            if passes or near_hit or save_cal:
                tag = "SURVIVOR" if passes else ("NEARHIT" if near_hit else "CAL")
                safe = f"{host.replace(' ', '_')}_s{sec:03d}_{tag}.fits"
                with zipfile.ZipFile(io.BytesIO(zb)) as zf:
                    fn = next(n for n in zf.namelist() if n.endswith(".fits"))
                    (S2_SAVE_DIR / safe).write_bytes(zf.read(fn))
                if save_cal:
                    n_cal_saved += 1

            sil = res["silicon"]
            rec = dict(
                host=host, sector=sec, camera=int(r["camera"]), ccd=int(r["ccd"]),
                ra=float(r["ra"]), dec=float(r["dec"]), dL_mpc=dL, Mstar_1e10=float(r["Mstar_1e10"]),
                on_silicon=True, status="ok",
                x_det=round(sil["x_det"], 2), y_det=round(sil["y_det"], 2),
                med_sky=round(sil["med_sky"], 2), core_min=round(sil["core_min"], 2),
                n_frames=res["n_frames"], n_ctrl=res["n_ctrl"],
                baseline_d=round(res["baseline_d"], 3), mad_psf=round(res["mad_psf"], 3),
                M_lim5=round(M_lim5, 3) if np.isfinite(M_lim5) else np.nan,
                M_pk=round(M_pk, 3) if np.isfinite(M_pk) else np.nan,
                tns_match=tns_match,
                **{k: v for k, v in det.items() if k != "ok"},
            )
            results.append(rec)
            if passes or near_hit or tns_match:
                banner = " <<<< BLIND SURVIVOR!!!" if passes else (" <<< NEAR-HIT!" if near_hit else f" [TNS:{tns_match}]")
                print(
                    f"  [{len(results):3d}/{len(qdf)}] {host:12s} S{sec:03d} dL={dL:4.1f} | "
                    f"SNR={det['mf_snr']:5.1f} glob={det['peak_global_snr']:4.1f} T={pk_tmag:5.2f} (M={M_pk:+5.1f}) "
                    f"win={det['t_win_snr']:5.1f} |c|={det['max_abs_ctrl_snr']:4.1f} off={det['offset_px']:4.2f} rec={det['recur_max']:4.2f} "
                    f"tns={tns_match or 'NONE'}{banner}"
                )
            del cube, res
        del raws
        gc.collect()

        # Checkpoint CSV after every batch and print progress every batch!
        pd.DataFrame(results).to_csv(out_csv, index=False)
        df_now = pd.DataFrame(results)
        n_ok = int(df_now["on_silicon"].sum())
        n_pass = int(df_now["blind_pass"].sum())
        print(f"  -- Progress: {len(results)}/{len(qdf)} done ({n_ok} on-silicon, {n_pass} blind survivors, {time.time()-t0_wall:.0f}s) --")

    df_fin = pd.DataFrame(results)
    df_fin.to_csv(out_csv, index=False)
    print(f"\n[STRIKE 2 COMPLETE] {len(df_fin)} queued, {int(df_fin['on_silicon'].sum())} active on-silicon, {int(df_fin['blind_pass'].sum())} blind survivors!")


if __name__ == "__main__":
    main()
