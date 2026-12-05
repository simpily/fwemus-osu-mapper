"""Round-trip test: parse -> write -> parse every .osu we can find and check
nothing changes.

Usage:
    python scripts/roundtrip_check.py data/raw            # .osz files
    python scripts/roundtrip_check.py tests/fixtures      # loose .osu files
    python scripts/roundtrip_check.py data/raw --dump out # also write the
        re-serialised .osu files so you can load them in osu! and compare

Checks per difficulty (any failure = MISMATCH):
  1. stable: writing the parsed map, parsing it again and writing again
     gives identical text (nothing drifts between passes)
  2. textual: every line osu! reads (timing points, hit objects, key/value
     sections, and the verbatim sections such as Events) is identical to the
     original after whitespace normalisation.

Things osu! ignores but we don't keep are reported as warnings (WARN), which
don't fail the run: dropped // comment lines, lines outside any section, a
missing format header, and files that aren't valid UTF-8.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from osu_mapper.beatmap import Beatmap  # noqa: E402

KV = {"General", "Editor", "Metadata", "Difficulty", "Colours"}
PARSED = KV | {"TimingPoints", "HitObjects"}
HEADER = "osu file format v"


def decode(data: bytes) -> tuple[str, bool]:
    """Decode a .osu file; the flag says whether bytes had to be replaced."""
    try:
        return data.decode("utf-8-sig"), False
    except UnicodeDecodeError:
        return data.decode("utf-8-sig", errors="replace"), True


def section_lines(text: str) -> tuple[dict[str, list[str]], dict[str, int], bool]:
    """Lines osu! reads, per section, plus counts of lines the parser drops on
    purpose and whether a format header was present."""
    out: dict[str, list[str]] = {}
    dropped = {"comments": 0, "outside sections": 0}
    sec = None
    has_header = False
    for line in text.lstrip("﻿").splitlines():
        s = line.strip()
        if sec is None and s.startswith(HEADER):
            has_header = True
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1]
            continue
        if not s:
            continue
        if sec is None:
            dropped["outside sections"] += 1
        elif sec in PARSED:
            if s.startswith("//"):
                dropped["comments"] += 1
                continue
            if sec in KV:
                k, _, v = s.partition(":")
                s = f"{k.strip()}:{v.strip()}"
            out.setdefault(sec, []).append(s)
        else:
            out.setdefault(sec, []).append(line.rstrip())  # kept verbatim
    return out, dropped, has_header


def first_diff(a: str, b: str) -> str:
    la, lb = a.split("\r\n"), b.split("\r\n")
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x != y:
            return f"line {i}: {x!r} -> {y!r}"
    return f"{len(la)} vs {len(lb)} lines"


def check(name: str, text: str, dump_dir: Path | None,
          lossy: bool = False) -> tuple[list[str], list[str]]:
    """Return (problems, warnings) for one .osu file."""
    problems: list[str] = []
    warnings: list[str] = []
    bm = Beatmap.parse(text)
    written = bm.write()
    bm2 = Beatmap.parse(written)
    rewritten = bm2.write()

    if rewritten != written:
        parts = [label for label, x, y in (
            ("format version", bm.format_version, bm2.format_version),
            ("section order", bm.section_order, bm2.section_order),
            ("timing points", bm.timing_points, bm2.timing_points),
            ("hit objects", bm.hit_objects, bm2.hit_objects),
            ("key/value sections", bm.kv, bm2.kv),
            ("raw sections", bm.raw, bm2.raw)) if x != y]
        what = ", ".join(parts) if parts else "text only"
        problems.append(f"output not stable ({what}); {first_diff(written, rewritten)}")

    a, dropped, has_header = section_lines(text)
    b, _, _ = section_lines(written)
    for sec in sorted(set(a) | set(b)):
        la, lb = a.get(sec, []), b.get(sec, [])
        if la != lb:
            diffs = [(x, y) for x, y in zip(la, lb) if x != y]
            ex = f" e.g. {diffs[0][0]!r} -> {diffs[0][1]!r}" if diffs else \
                f" ({len(la)} vs {len(lb)} lines)"
            problems.append(f"[{sec}] {len(diffs) or 'some'} lines changed{ex}")

    for what, n in dropped.items():
        if n:
            warnings.append(f"{n} {what} line(s) dropped")
    if not has_header:
        warnings.append(f"no format header; written as v{bm.format_version}")
    if lossy:
        warnings.append("not valid UTF-8; undecodable bytes were replaced")

    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
        (dump_dir / Path(name).name).write_text(written, encoding="utf-8", newline="")
    return problems, warnings


def iter_sources(root: Path):
    """Yield (name, text, lossy) for every .osu under root, inside .osz too."""
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() == ".osu":
            yield (str(p), *decode(p.read_bytes()))
        elif p.suffix.lower() == ".osz":
            try:
                with zipfile.ZipFile(p) as zf:
                    for n in zf.namelist():
                        if n.lower().endswith(".osu"):
                            yield (f"{p.name}/{n}", *decode(zf.read(n)))
            except zipfile.BadZipFile:
                print(f"BAD ZIP  {p}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--quiet", action="store_true", help="hide ok and WARN lines")
    args = ap.parse_args()

    n_ok = n_warn = n_bad = n_err = 0
    for name, text, lossy in iter_sources(args.root):
        try:
            problems, warnings = check(name, text, args.dump, lossy)
        except Exception as e:  # parser crashed
            n_err += 1
            print(f"ERROR    {name}: {type(e).__name__}: {e}")
            continue
        if problems:
            n_bad += 1
            print(f"MISMATCH {name}")
            for pr in problems + warnings:
                print(f"         - {pr}")
        elif warnings:
            n_warn += 1
            if not args.quiet:
                print(f"WARN     {name}")
                for w in warnings:
                    print(f"         - {w}")
        else:
            n_ok += 1
            if not args.quiet:
                print(f"ok       {name}")
    print(f"\n{n_ok} ok, {n_warn} ok with warnings, {n_bad} mismatched, {n_err} errors")
    return 0 if (n_bad == 0 and n_err == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
