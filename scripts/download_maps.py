"""Download a small, clean set of ranked osu!standard beatmapsets.

1. Search uses the official osu! API v2 (needs a free OAuth client).
2. Downloads come from community mirrors (the official download needs a
   logged-in user, client credentials can't do it). Mirrors are tried in order.

Setup (once):
    - osu! website -> Settings -> OAuth -> "New OAuth Application"
      (any name, callback URL can be http://localhost)
    - copy .env.example to .env and fill in OSU_CLIENT_ID / OSU_CLIENT_SECRET

Usage:
    python scripts/download_maps.py --count 50
    python scripts/download_maps.py --count 300 --min-stars 3 --max-stars 5.5 --min-year 2018

Output:
    data/raw/<set_id>.osz
    data/raw/manifest.csv   (one row per downloaded set)
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
API = "https://osu.ppy.sh/api/v2"
TOKEN_URL = "https://osu.ppy.sh/oauth/token"
UA = {"User-Agent": "osu-mapper-research/0.1 (dataset builder)"}

# Tried in order; {id} is the beatmapset id.
# As of 2026-12-04 only osu.direct works (all 50 test sets came from it; it
# includes videos when a set has one). catboy.best returns 403 and the
# nerinyan URL returns 404; they stay as fallbacks in case that changes.
MIRRORS = [
    "https://osu.direct/api/d/{id}",
    "https://catboy.best/d/{id}n",
    "https://api.nerinyan.moe/d/{id}?nv=1",
    "https://catboy.best/d/{id}",
]


def get_token() -> str:
    load_dotenv(ROOT / ".env")
    cid, secret = os.getenv("OSU_CLIENT_ID"), os.getenv("OSU_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("Missing OSU_CLIENT_ID / OSU_CLIENT_SECRET in .env (see .env.example)")
    r = requests.post(TOKEN_URL, data={
        "client_id": cid, "client_secret": secret,
        "grant_type": "client_credentials", "scope": "public",
    }, headers={"Accept": "application/json", **UA}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def search_sets(token: str, wanted: int, args) -> list[dict]:
    """Page through ranked std beatmapsets (newest ranked first) and keep the
    ones that pass the filters."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", **UA}
    cursor = None
    picked: list[dict] = []
    seen_pages = 0
    while len(picked) < wanted and seen_pages < args.max_pages:
        params = {"m": 0, "s": "ranked"}
        if args.query:
            params["q"] = args.query
        if cursor:
            params["cursor_string"] = cursor
        r = requests.get(f"{API}/beatmapsets/search", params=params, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        seen_pages += 1
        for s in data.get("beatmapsets", []):
            if keep(s, args):
                picked.append(s)
                if len(picked) >= wanted:
                    break
        cursor = data.get("cursor_string")
        if not cursor:
            break
        time.sleep(1.0)  # be polite to the API
    return picked


def keep(s: dict, args) -> bool:
    year = int((s.get("ranked_date") or "0000")[:4])
    if year < args.min_year:
        return False
    std = [b for b in s.get("beatmaps", []) if b.get("mode") == "osu"]
    if not std:
        return False
    in_band = [b for b in std if args.min_stars <= b.get("difficulty_rating", 0) <= args.max_stars]
    if not in_band:
        return False
    length = max(b.get("total_length", 0) for b in std)
    if not (args.min_length <= length <= args.max_length):
        return False
    return True


def download(set_id: int, dest: Path) -> str | None:
    for tmpl in MIRRORS:
        url = tmpl.format(id=set_id)
        try:
            r = requests.get(url, headers=UA, timeout=120)
        except requests.RequestException:
            continue
        if r.status_code != 200 or len(r.content) < 1000:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                if not any(n.lower().endswith(".osu") for n in zf.namelist()):
                    continue
        except zipfile.BadZipFile:
            continue
        dest.write_bytes(r.content)
        return url
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--min-stars", type=float, default=3.0)
    ap.add_argument("--max-stars", type=float, default=5.5)
    ap.add_argument("--min-year", type=int, default=2018)
    ap.add_argument("--min-length", type=int, default=60, help="seconds")
    ap.add_argument("--max-length", type=int, default=360, help="seconds")
    ap.add_argument("--query", default="", help="optional search text")
    ap.add_argument("--max-pages", type=int, default=100)
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between downloads")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    token = get_token()
    print(f"Searching for {args.count} sets...")
    sets = search_sets(token, args.count, args)
    print(f"Found {len(sets)} matching sets. Downloading...")

    manifest = args.out / "manifest.csv"
    new_file = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["set_id", "artist", "title", "creator", "ranked_date", "bpm",
                        "std_diffs", "star_range", "source"])
        for i, s in enumerate(sets, 1):
            sid = s["id"]
            dest = args.out / f"{sid}.osz"
            label = f"[{i}/{len(sets)}] {sid} {s.get('artist')} - {s.get('title')}"
            if dest.exists():
                print(f"{label}  (already have)")
                continue
            src = download(sid, dest)
            if not src:
                print(f"{label}  FAILED on all mirrors")
                continue
            std = [b for b in s["beatmaps"] if b.get("mode") == "osu"]
            stars = sorted(b["difficulty_rating"] for b in std)
            w.writerow([sid, s.get("artist"), s.get("title"), s.get("creator"),
                        s.get("ranked_date"), s.get("bpm"), len(std),
                        f"{stars[0]:.2f}-{stars[-1]:.2f}", src.split("/")[2]])
            f.flush()
            print(f"{label}  ok ({dest.stat().st_size // 1024} KB)")
            time.sleep(args.delay)
    print(f"\nDone. Files in {args.out}")


if __name__ == "__main__":
    main()
