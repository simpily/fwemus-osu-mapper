"""Download ranked osu!standard beatmapsets for the dataset.

1. Search uses the official osu! API v2 (needs a free OAuth client).
2. Downloads come from community mirrors (the official download needs a
   logged-in user, client credentials can't do it). Mirrors are tried in order.
3. Each set is stripped to its .osu files and audio (videos, backgrounds,
   storyboards and hitsound samples are dropped) unless --keep-all.

Songs in the frozen test set (data/test_sets.tsv) are never downloaded again,
matched by set id and by artist + title (re-uploads of the same song).

Setup (once):
    - osu! website -> Settings -> OAuth -> "New OAuth Application"
      (any name, callback URL can be http://localhost)
    - copy .env.example to .env and fill in OSU_CLIENT_ID / OSU_CLIENT_SECRET

Usage:
    python scripts/download_maps.py --count 100 --years 2015-2026   # spread over years and months
    python scripts/download_maps.py --count 50                      # newest ranked sets

Output:
    data/raw/<set_id>.osz
    data/raw/manifest.csv   (one row per downloaded set)
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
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
TEST_SETS = ROOT / "data" / "test_sets.tsv"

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


def song_key(artist: str, title: str) -> str:
    """Loose artist + title key, so re-uploads of a song match."""
    s = f"{artist} {title}".lower()
    s = re.sub(r"\((tv size|game ver\.?|short ver\.?|cut ver\.?|sped up ver\.?)\)", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def load_test_sets() -> tuple[set[int], set[str]]:
    ids, keys = set(), set()
    if TEST_SETS.exists():
        for line in TEST_SETS.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            sid, artist, title = (line.split("\t") + ["", ""])[:3]
            ids.add(int(sid))
            keys.add(song_key(artist, title))
    return ids, keys


def keep(s: dict, args, test_ids: set[int], test_keys: set[str]) -> bool:
    if s["id"] in test_ids or song_key(s.get("artist", ""), s.get("title", "")) in test_keys:
        return False
    year = int((s.get("ranked_date") or "0000")[:4])
    if not args.years and year < args.min_year:
        return False
    std = [b for b in s.get("beatmaps", []) if b.get("mode") == "osu"]
    if not std:
        return False
    if not any(args.min_stars <= b.get("difficulty_rating", 0) <= args.max_stars for b in std):
        return False
    length = max(b.get("total_length", 0) for b in std)
    return args.min_length <= length <= args.max_length


def search(token: str, query: str, wanted: int, args, skip: set[int], test_ids, test_keys,
           max_pages: int) -> list[dict]:
    """Page through ranked std sets matching `query` (newest ranked first)."""
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", **UA}
    cursor, picked, pages = None, [], 0
    while len(picked) < wanted and pages < max_pages:
        params = {"m": 0, "s": "ranked"}
        q = " ".join(x for x in (query, args.query) if x)
        if q:
            params["q"] = q
        if cursor:
            params["cursor_string"] = cursor
        r = requests.get(f"{API}/beatmapsets/search", params=params, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        pages += 1
        for s in data.get("beatmapsets", []):
            if s["id"] not in skip and keep(s, args, test_ids, test_keys):
                picked.append(s)
                skip.add(s["id"])
                if len(picked) >= wanted:
                    break
        cursor = data.get("cursor_string")
        if not cursor:
            break
        time.sleep(1.0)  # be polite to the API
    return picked


def plan_by_month(token, count, years, args, skip, test_ids, test_keys, rng) -> list[dict]:
    """Spread `count` sets evenly over the years, and within each year over
    months in random order (so picks aren't all from December)."""
    # Split the count exactly: every year gets count // n, and the remainder
    # goes to randomly chosen years (rounding up for every year and cutting
    # the list afterwards dropped the last years entirely)
    base, extra = divmod(count, len(years))
    lucky = set(rng.sample(years, extra))
    picked: list[dict] = []
    for year in years:
        per_year = base + (year in lucky)
        if per_year == 0:
            continue
        months = list(range(1, 13))
        rng.shuffle(months)
        got: list[dict] = []
        for rounds in range(3):  # later rounds top up months that had too few
            for m in months:
                if len(got) >= per_year:
                    break
                nxt = f"{year + 1}-01-01" if m == 12 else f"{year}-{m + 1:02d}-01"
                q = f"ranked>={year}-{m:02d}-01 ranked<{nxt}"
                want = 1 + rounds if rounds else max(1, round(per_year / 12))
                got += search(token, q, min(want, per_year - len(got)), args, skip,
                              test_ids, test_keys, max_pages=3)
        print(f"  {year}: {len(got)} sets")
        picked += got
    return picked


def strip_osz(data: bytes) -> tuple[bytes, int]:
    """Keep only .osu files and the audio files they use. Returns (new zip
    bytes, number of files dropped)."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        osus = [n for n in names if n.lower().endswith(".osu")]
        audio = set()
        for n in osus:
            text = zf.read(n).decode("utf-8-sig", errors="replace")
            m = re.search(r"^\s*AudioFilename\s*:\s*(.+?)\s*$", text, re.MULTILINE)
            if m:
                audio.add(m.group(1).lower())
        keep_names = [n for n in names if n in osus or n.lower() in audio]
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zo:
            for n in keep_names:
                zo.writestr(n, zf.read(n))
    return out.getvalue(), len(names) - len(keep_names)


def download(set_id: int, dest: Path, strip: bool) -> tuple[str, int] | None:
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
            data, dropped = strip_osz(r.content) if strip else (r.content, 0)
        except zipfile.BadZipFile:
            continue
        dest.write_bytes(data)
        return url, len(r.content) - len(data)
    return None


def parse_years(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--years", type=parse_years, help="e.g. 2015-2026: spread over these years")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--min-stars", type=float, default=2.0)
    ap.add_argument("--max-stars", type=float, default=7.0)
    ap.add_argument("--min-year", type=int, default=2018, help="without --years")
    ap.add_argument("--min-length", type=int, default=60, help="seconds")
    ap.add_argument("--max-length", type=int, default=360, help="seconds")
    ap.add_argument("--query", default="", help="optional extra search text")
    ap.add_argument("--max-pages", type=int, default=100, help="without --years")
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between downloads")
    ap.add_argument("--keep-all", action="store_true", help="don't strip videos/images")
    ap.add_argument("--seed", type=int, default=0, help="month order with --years")
    ap.add_argument("--ids", type=lambda x: [int(i) for i in x.split(",")],
                    help="download these set ids (e.g. to retry ones that failed), no search")
    ap.add_argument("--retry-failed", type=Path, metavar="LOG",
                    help="retry the sets a previous run's log marks FAILED")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    test_ids, test_keys = load_test_sets()
    have = {int(p.stem) for p in args.out.glob("*.osz") if p.stem.isdigit()}
    skip = set(have)
    token = get_token()
    print(f"Searching for {args.count} new sets "
          f"(skipping {len(have)} already downloaded and {len(test_ids)} test songs)...")
    if args.retry_failed:
        args.ids = [int(m) for m in re.findall(r"^\[\d+/\d+\] (\d+) .*FAILED on all mirrors$",
                                                args.retry_failed.read_text(), re.MULTILINE)]
    if args.ids:
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", **UA}
        sets = []
        for sid in args.ids:
            if sid in have:
                continue
            r = requests.get(f"{API}/beatmapsets/{sid}", headers=headers, timeout=30)
            r.raise_for_status()
            sets.append(r.json())
            time.sleep(1.0)
    elif args.years:
        sets = plan_by_month(token, args.count, args.years, args, skip, test_ids, test_keys,
                             random.Random(args.seed + len(have)))
    else:
        sets = search(token, "", args.count, args, skip, test_ids, test_keys, args.max_pages)
    print(f"Found {len(sets)} matching sets. Downloading...")

    manifest = args.out / "manifest.csv"
    new_file = not manifest.exists()
    saved_total = 0
    n_ok = n_fail = 0
    with manifest.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["set_id", "artist", "title", "creator", "ranked_date", "bpm",
                        "std_diffs", "star_range", "source"])
        for i, s in enumerate(sets, 1):
            sid = s["id"]
            dest = args.out / f"{sid}.osz"
            label = f"[{i}/{len(sets)}] {sid} {s.get('ranked_date', '')[:7]} {s.get('artist')} - {s.get('title')}"
            got = download(sid, dest, strip=not args.keep_all)
            if not got:
                n_fail += 1
                print(f"{label}  FAILED on all mirrors", flush=True)
                continue
            src, saved = got
            saved_total += saved
            std = [b for b in s["beatmaps"] if b.get("mode") == "osu"]
            stars = sorted(b["difficulty_rating"] for b in std)
            w.writerow([sid, s.get("artist"), s.get("title"), s.get("creator"),
                        s.get("ranked_date"), s.get("bpm"), len(std),
                        f"{stars[0]:.2f}-{stars[-1]:.2f}", src.split("/")[2]])
            f.flush()
            n_ok += 1
            print(f"{label}  ok ({dest.stat().st_size // 1024} KB"
                  f"{f', stripped {saved // 1024} KB' if saved else ''})", flush=True)
            time.sleep(args.delay)
    print(f"\nDone: {n_ok} downloaded, {n_fail} failed, "
          f"{saved_total / 2**20:.0f} MB saved by stripping. Files in {args.out}")


if __name__ == "__main__":
    main()
