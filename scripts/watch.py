"""Live progress bars for background jobs (vocal separation, feature building).

    python scripts/watch.py            # refreshes every second; Ctrl+C to quit
    python scripts/watch.py --once     # print once and exit

Reads outputs/progress/*.json, written by osu_mapper.progress.Progress.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from datetime import datetime

from osu_mapper.progress import eta_seconds, read_all


def fmt_time(s: float | None) -> str:
    if s is None:
        return "--"
    s = int(s)
    h, m = divmod(s // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s % 60:02d}s"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def render(width: int) -> str:
    jobs = read_all()
    lines = [f"osu! mapper jobs  {datetime.now():%H:%M:%S}  (Ctrl+C to quit)", ""]
    if not jobs:
        lines.append("No jobs yet.")
    bar_w = max(10, min(50, width - 40))
    for s in jobs:
        n = s["done"] + s["failed"]
        frac = n / s["total"] if s["total"] else 1.0
        fill = int(frac * bar_w)
        if s.get("finished"):
            status = f"finished in {fmt_time(s['finished'] - s['started'])}"
        elif not alive(s.get("pid", 0)):
            status = "STOPPED (process not running; rerun the script to resume)"
        elif (s.get("current") or "").startswith("waiting"):
            status = (f"elapsed {fmt_time(time.time() - s['started'])}, "
                      f"keeping pace with separate_vocals (finishes just after it)")
        else:
            status = (f"elapsed {fmt_time(time.time() - s['started'])}, "
                      f"about {fmt_time(eta_seconds(s))} left")
        lines.append(f"{s['job']}" + (f"  ({s['note']})" if s.get("note") else ""))
        lines.append(f"  [{'#' * fill}{'.' * (bar_w - fill)}] {frac:6.1%}  "
                     f"{n}/{s['total']}")
        extra = f"  {s['failed']} failed" if s["failed"] else ""
        extra += f", {s['skipped']} already done before this run" if s.get("skipped") else ""
        spi = s.get("seconds_per_item")
        lines.append(f"  {status}" + (f", {spi:.1f} s each" if spi else "") + extra)
        if s.get("current"):
            took = time.time() - (s.get("item_started") or time.time())
            lines.append(f"  now: {s['current'][:width - 20]}  ({took:.0f} s)")
        for e in s.get("last_errors", [])[-3:]:
            lines.append(f"  error: {e[:width - 12]}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between refreshes")
    args = ap.parse_args()
    if args.once:
        print(render(shutil.get_terminal_size().columns))
        return
    try:
        while True:
            text = render(shutil.get_terminal_size().columns)
            sys.stdout.write("\033[H\033[2J" + text + "\n")
            sys.stdout.flush()
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
