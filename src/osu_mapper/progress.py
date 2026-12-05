"""Live progress for long jobs.

A job writes its state to outputs/progress/<job>.json after every item;
scripts/watch.py reads those files and draws progress bars, so a job can run
in the background while you watch it in any terminal.

    with Progress("separate_vocals", total=len(songs)) as prog:
        for song in songs:
            prog.start_item(song.name)
            ...
            prog.done_item()           # or prog.fail_item(error)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = ROOT / "outputs" / "progress"


class Progress:
    def __init__(self, job: str, total: int, skipped: int = 0, note: str = ""):
        PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
        self.path = PROGRESS_DIR / f"{job}.json"
        self.state = {
            "job": job, "note": note, "total": total, "done": 0, "failed": 0,
            "skipped": skipped, "current": None, "item_started": None,
            "started": time.time(), "updated": time.time(), "finished": None,
            "seconds_per_item": None, "last_errors": [], "pid": os.getpid(),
        }
        self._work_seconds = 0.0
        self._write()

    def start_item(self, name: str) -> None:
        self.state["current"] = name
        self.state["item_started"] = time.time()
        self._write()

    def _end_item(self) -> None:
        t0 = self.state["item_started"]
        if t0:
            self._work_seconds += time.time() - t0
        n = self.state["done"] + self.state["failed"]
        self.state["seconds_per_item"] = self._work_seconds / n if n else None
        self.state["current"] = self.state["item_started"] = None

    def done_item(self) -> None:
        self.state["done"] += 1
        self._end_item()
        self._write()

    def fail_item(self, error: str) -> None:
        self.state["failed"] += 1
        self.state["last_errors"] = (self.state["last_errors"] + [error[:300]])[-5:]
        self._end_item()
        self._write()

    def update(self, done: int, current: str, seconds_per_item: Optional[float] = None,
               write: bool = True) -> None:
        """Set progress directly (for jobs counted in steps, like training)."""
        self.state["done"] = done
        self.state["current"] = current
        self.state["item_started"] = None
        if seconds_per_item is not None:
            self.state["seconds_per_item"] = seconds_per_item
        if write:
            self._write()

    def finish(self) -> None:
        self.state["finished"] = time.time()
        self.state["current"] = None
        self._write()

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self.state["last_errors"] = (self.state["last_errors"] + [f"stopped: {exc!r}"[:300]])[-5:]
        self.finish()

    def _write(self) -> None:
        self.state["updated"] = time.time()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.path)


def read_all() -> list[dict]:
    out = []
    for p in sorted(PROGRESS_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def eta_seconds(s: dict) -> Optional[float]:
    left = s["total"] - s["done"] - s["failed"]
    spi = s.get("seconds_per_item")
    return None if spi is None or s.get("finished") else left * spi
