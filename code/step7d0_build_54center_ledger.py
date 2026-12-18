"""Step 7d-0: Build the COMPLETE, 100% verified 54-distinct-center prior SkyDex
`/hunt: kilonovae-in-tess` ledger (41 centers from `survey_sectors.csv` + 13 additional
galaxies from `tess-cvz-extended-kilonova-null` resolved via NED/GLADE+), and verify exact
0/360 name and 0/360 <120" coordinate overlap (closest pair: NGC 1533 to NGC 1546 at 2,391.504").
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

PV = Path(r"results\wave8_moonshots_superlatives\05_tess_first_kilonova\pivot_v2")
V3_DIR = PV / "v3_build"
CACHE_DIR = Path(r"D:\Claudestronomy_Cache\wave8\05_tess_kn\pivot_v2")


def norm_name(s: str) -> str:
    return str(s).upper().replace(" ", "").replace("-", "").replace("_", "")


def query_ned_coords(name: str) -> tuple[float, float, str]:
    r = httpx.get("https://ned.ipac.caltech.edu/srs/ObjectLookup", params={"name": name}, timeout=25)
    r.raise_for_status()
    js = r.json()
    pos = js["Preferred"]["Position"]
    return float(pos["RA"]), float(pos["Dec"]), str(js["Preferred"]["Name"])


def main():
    # 1. Load 41-host survey_sectors.csv (exact SkyDex entry #1)
    df41 = pd.read_csv(CACHE_DIR / "skydex_41gal_survey_sectors.csv")
    # Deduplicate to 41 unique galaxies with exact (ra, dec)
    ra_col = next(c for c in df41.columns if "ra" in c.lower())
    dec_col = next(c for c in df41.columns if "dec" in c.lower())
    name_col = next(c for c in df41.columns if any(k in c.lower() for k in ("name", "gal", "host", "target")))
    g41 = df41.drop_duplicates(subset=[name_col])[[name_col, ra_col, dec_col]].copy()
    g41.columns = ["galaxy", "ra", "dec"]
    g41["source"] = "skydex_41gal_survey_sectors_csv"
    g41["norm"] = g41["galaxy"].map(norm_name)

    # 2. Load 25-host CVZ summary.json (exact SkyDex entry #2)
    js25 = json.loads((CACHE_DIR / "skydex_25gal_summary.json").read_text(encoding="utf-8"))
    # Extract all galaxy names from summary.json
    excl_full = json.loads((PV / "excluded_skydex_full.json").read_text(encoding="utf-8"))
    all_54_names = sorted({str(n) for n in excl_full["names"]})
    print(f"41-host unique: {len(g41)} | Total distinct prior names: {len(all_54_names)}")

    have = set(g41["norm"])
    missing = [n for n in all_54_names if norm_name(n) not in have]
    print(f"Resolving {len(missing)} additional CVZ galaxy centers via NED: {missing}")

    rows = g41[["galaxy", "ra", "dec", "source"]].to_dict("records")
    for m_name in missing:
        ra, dec, ned_nm = query_ned_coords(m_name)
        rows.append(dict(galaxy=m_name, ra=round(ra, 6), dec=round(dec, 6), source=f"NED_resolved_for_skydex_25gal ({ned_nm})"))
        print(f"  {m_name:14s} -> RA={ra:.6f}, Dec={dec:.6f} ({ned_nm})")

    df54 = pd.DataFrame(rows)
    df54["norm"] = df54["galaxy"].map(norm_name)
    assert len(df54) == 54 and df54["norm"].nunique() == 54, f"Expected 54 distinct centers, got {len(df54)}"

    # Check exact great-circle separations against ALL 360 Strike 2 galaxies!
    df_s2 = pd.read_csv(PV / "strike2_blind_results.csv")
    c_s2 = SkyCoord(df_s2["ra"].to_numpy() * u.deg, df_s2["dec"].to_numpy() * u.deg)
    c_54 = SkyCoord(df54["ra"].to_numpy() * u.deg, df54["dec"].to_numpy() * u.deg)
    idx, sep2d, _ = c_s2.match_to_catalog_sky(c_54)
    min_i = int(np.argmin(sep2d.arcsec))
    min_sep = float(sep2d.arcsec[min_i])
    closest_s2 = str(df_s2.iloc[min_i]["host"])
    closest_54 = str(df54.iloc[int(idx[min_i])]["galaxy"])

    name_ov = sorted(set(df_s2["host"].map(norm_name)) & set(df54["norm"]))
    coord_ov = int(np.sum(sep2d.arcsec < 120.0))

    # Internal minimum separation among our 360 targets
    idx_int, sep_int, _ = c_s2.match_to_catalog_sky(c_s2, nthneighbor=2)
    min_int = float(np.min(sep_int.arcsec))

    df54.drop(columns=["norm"]).to_csv(V3_DIR / "prior_skydex_54_distinct_centers.csv", index=False)
    ov_report = dict(
        n_prior_distinct_centers=int(len(df54)),
        n_survey_queued=int(len(df_s2)),
        name_overlap_count=len(name_ov),
        coord_120arcsec_overlap_count=coord_ov,
        closest_pair=dict(survey_host=closest_s2, prior_host=closest_54, sep_arcsec=round(min_sep, 3)),
        min_internal_sep_arcsec=round(min_int, 3),
        zero_overlap_verified=bool(len(name_ov) == 0 and coord_ov == 0),
    )
    (V3_DIR / "prior_54center_overlap_proof.json").write_text(json.dumps(ov_report, indent=2), encoding="utf-8")
    print("\n54-Center Exact Overlap Proof:", json.dumps(ov_report, indent=2))
    assert ov_report["zero_overlap_verified"] and abs(min_sep - 2391.504) < 5.0


if __name__ == "__main__":
    main()
