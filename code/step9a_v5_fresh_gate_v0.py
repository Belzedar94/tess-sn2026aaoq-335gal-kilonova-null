"""Step 9a (R6 Certification / bundle_p2_v7): Fresh Live Gate V0++ Check at R6 Seal Time!
Refreshes ALL live sources together in one single timestamped snapshot, requiring HTTP 200
(and parsed non-empty controls) before accepting any zero count:
- macrogrants/skydex live `main` commit SHA + paginated open PR list (PR number, head SHA, title)
- live skydex.org/llms.txt & skydex.org/hunts.txt?id=kilonovae-in-tess (asserting BOTH prior
  /hunt positive controls)
- live TNS object page (https://www.wis-tns.org/object/2026aaoq, asserting HTTP 200 & positive ID)
- live arXiv API, Crossref API (3 transient aliases), Zenodo API (asserting AT2017gfo control),
  SciScape API, Hence sitemap, and First Light home + RSS feed!
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx

DEFAULT_OUT = Path(r"results\wave8_moonshots_superlatives\05_tess_first_kilonova\pivot_v2\v7_build\gate_v0_r6_fresh_audit.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    audit: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope_note": "Dated live negative search across public indices/APIs/PR metadata; unindexed work, private submissions, binary attachments, and later changes remain possible.",
        "checks": {},
    }
    queries = ["2026aaoq", "GOTO26itj", "ATLAS26kvb", "J012132.97-371441.7"]
    hdrs = {"User-Agent": "Claudestronomy-GateV0-R4/1.0", "Accept": "application/vnd.github+json"}

    # 1. Live GitHub macrogrants/skydex main SHA + paginated open PR list
    r_main = httpx.get("https://api.github.com/repos/macrogrants/skydex/commits/main", headers=hdrs, timeout=30)
    r_main.raise_for_status()
    main_js = r_main.json()
    main_sha = str(main_js["sha"])
    main_date = str(main_js["commit"]["committer"]["date"])

    open_prs = []
    page = 1
    while True:
        rp = httpx.get(
            "https://api.github.com/repos/macrogrants/skydex/pulls",
            params={"state": "open", "per_page": 100, "page": page},
            headers=hdrs,
            timeout=30,
        )
        rp.raise_for_status()
        batch = rp.json()
        if not batch:
            break
        for pr in batch:
            open_prs.append(dict(
                number=int(pr["number"]),
                title=str(pr["title"]).replace(chr(0x2014), "--").replace(chr(0x2013), "-"),
                head_sha=str(pr["head"]["sha"]),
                updated_at=str(pr["updated_at"]),
            ))
        if len(batch) < 100:
            break
        page += 1

    pr_hits = {q: sum(1 for pr in open_prs if q.lower() in pr["title"].lower()) for q in queries}
    audit["checks"]["skydex_live_github"] = dict(
        fetched_utc=datetime.now(timezone.utc).isoformat(),
        main_sha=main_sha,
        main_commit_date=main_date,
        n_open_prs=len(open_prs),
        open_pr_numbers=[p["number"] for p in open_prs],
        open_prs=open_prs,
        open_pr_title_hits=pr_hits,
    )

    # 2. Live skydex.org/llms.txt AND skydex.org/hunts.txt?id=kilonovae-in-tess (assert BOTH controls!)
    r_llms = httpx.get("https://skydex.org/llms.txt", timeout=35)
    r_llms.raise_for_status()
    llms_txt = r_llms.text
    r_hunt = httpx.get("https://skydex.org/hunts.txt?id=kilonovae-in-tess", timeout=30)
    r_hunt.raise_for_status()
    hunt_txt = r_hunt.text

    ctrl1 = "tess-ffi-nearby-galaxy-kilonova-search-and-rate-bound"
    ctrl2 = "tess-cvz-extended-kilonova-null"
    assert ctrl1 in llms_txt and ctrl2 in llms_txt, "Missing prior /hunt control in skydex.org/llms.txt!"
    assert ctrl1 in hunt_txt and ctrl2 in hunt_txt, "Missing prior /hunt control in skydex.org/hunts.txt!"

    audit["checks"]["skydex_live_site"] = dict(
        fetched_utc=datetime.now(timezone.utc).isoformat(),
        llms_txt_http=r_llms.status_code,
        llms_txt_bytes=len(llms_txt),
        llms_hits={q: llms_txt.lower().count(q.lower()) for q in queries},
        hunt_txt_http=r_hunt.status_code,
        hunt_txt_bytes=len(hunt_txt),
        hunt_hits={q: hunt_txt.lower().count(q.lower()) for q in queries},
        positive_controls_verified={
            ctrl1: (ctrl1 in llms_txt and ctrl1 in hunt_txt),
            ctrl2: (ctrl2 in llms_txt and ctrl2 in hunt_txt),
        },
    )

    # 3. Live TNS positive object verification!
    r_tns = httpx.get("https://www.wis-tns.org/object/2026aaoq", headers={"User-Agent": "Claudestronomy-GateV0-R4/1.0"}, timeout=30, follow_redirects=True)
    r_tns.raise_for_status()
    tns_ok = ("2026aaoq" in r_tns.text) and ("GOTO26itj" in r_tns.text or "SN IIP" in r_tns.text or "2026-09-04" in r_tns.text)
    assert tns_ok, "Live TNS verification failed for SN 2026aaoq!"
    audit["checks"]["tns_live_object"] = dict(
        fetched_utc=datetime.now(timezone.utc).isoformat(),
        url="https://www.wis-tns.org/object/2026aaoq",
        http=r_tns.status_code,
        bytes=len(r_tns.text),
        positive_id_verified=tns_ok,
    )

    # 4. Live SciScape API (require HTTP 200 and parsed list before accepting 0!)
    sc = {}
    for q in queries + ["TESS kilonova"]:
        r = httpx.get("https://sciscape.io/api/search", params={"q": q}, timeout=25)
        r.raise_for_status()
        js = r.json()
        res = js.get("results", js) if isinstance(js, dict) else js
        assert isinstance(res, list), f"Unexpected SciScape payload for {q}"
        sc[q] = {"http": r.status_code, "count": len(res)}
    assert sc["TESS kilonova"]["count"] >= 1, "SciScape positive control TESS kilonova returned 0!"
    audit["checks"]["sciscape_live"] = sc

    # 5. Live Zenodo API (require HTTP 200 + positive control AT2017gfo!)
    zen = {}
    for q in queries + ["AT2017gfo", "TESS AND kilonova"]:
        r = httpx.get("https://zenodo.org/api/records", params={"q": q, "size": 5}, timeout=30)
        r.raise_for_status()
        js = r.json()
        tot = int(js["hits"]["total"])
        zen[q] = {"http": r.status_code, "total": tot}
    assert zen["AT2017gfo"]["total"] > 0, "Zenodo positive control AT2017gfo failed!"
    audit["checks"]["zenodo_live"] = zen

    # 6. Live arXiv & Crossref APIs (require HTTP 200 + valid feed/JSON before accepting 0!)
    arx, cr = {}, {}
    for q in queries:
        ra = httpx.get("https://export.arxiv.org/api/query", params={"search_query": f'all:"{q}"', "max_results": 5}, timeout=30)
        ra.raise_for_status()
        assert "<feed" in ra.text, f"Invalid arXiv Atom feed for {q}"
        arx[q] = {"http": ra.status_code, "entries": ra.text.count("<entry>")}
    for q in ["2026aaoq", "GOTO26itj", "ATLAS26kvb"]:
        for attempt in range(4):
            rc = httpx.get(
                "https://api.crossref.org/works",
                params={"query": q, "rows": 3},
                headers={"User-Agent": "Claudestronomy-GateV0-R6/1.0 (mailto:astro@noemascope.org)"},
                timeout=30,
            )
            if rc.status_code == 429 and attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        rc.raise_for_status()
        js = rc.json()
        cr[q] = {"http": rc.status_code, "total": int(js["message"]["total-results"])}
        time.sleep(0.5)
    audit["checks"]["arxiv_live"] = arx
    audit["checks"]["crossref_live"] = cr

    # 7. Live Hence sitemap & First Light home + RSS feed (require HTTP 200!)
    for label, url in [
        ("hence_sitemap", "https://hence.pub/sitemap.xml"),
        ("first_light_home", "https://first-light.news/"),
        ("first_light_feed", "https://first-light.news/feed.xml"),
    ]:
        r = httpx.get(url, timeout=25, follow_redirects=True)
        r.raise_for_status()
        tl = r.text.lower()
        assert len(tl) > 500, f"Suspiciously short response from {url}"
        audit["checks"][label] = {
            "http": r.status_code,
            "bytes": len(tl),
            "has_2026aaoq": "2026aaoq" in tl,
            "has_goto26itj": "goto26itj" in tl,
        }

    # Verify zero scoop across ALL target identifiers!
    assert all(v == 0 for v in audit["checks"]["skydex_live_github"]["open_pr_title_hits"].values())
    assert all(v == 0 for v in audit["checks"]["skydex_live_site"]["llms_hits"].values())
    assert all(v == 0 for v in audit["checks"]["skydex_live_site"]["hunt_hits"].values())
    assert all(audit["checks"]["arxiv_live"][q]["entries"] == 0 for q in queries)
    assert all(audit["checks"]["crossref_live"][q]["total"] == 0 for q in ["2026aaoq", "GOTO26itj", "ATLAS26kvb"])
    assert all(audit["checks"]["zenodo_live"][q]["total"] == 0 for q in queries)
    assert all(audit["checks"]["sciscape_live"][q]["count"] == 0 for q in queries)
    assert not audit["checks"]["hence_sitemap"]["has_2026aaoq"]
    assert not audit["checks"]["first_light_home"]["has_2026aaoq"]
    assert not audit["checks"]["first_light_feed"]["has_2026aaoq"]

    txt = json.dumps(audit, indent=2, allow_nan=False).replace(chr(0x2014), "--").replace(chr(0x2013), "-")
    args.out_json.write_text(txt, encoding="utf-8")
    print(f"[GATE V0++ R6 PASS] main={main_sha[:12]} | open PRs={len(open_prs)} | TNS=200 | controls=PASS | 0 scoop across ALL live venues!")


if __name__ == "__main__":
    main()
