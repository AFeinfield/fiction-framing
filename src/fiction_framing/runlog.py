"""Run directories with lineage, and append-only JSONL results that make runs resumable.

Every run lives in outputs/run_YYYYMMDD_HHMMSS_<tag>/ with a metadata.json (config, git
SHA, dirty flag, package versions, start/end times). Results are appended one record per
line as they finish, so a crashed or interrupted run resumes by skipping keys on disk.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import threading
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Iterable

from fiction_framing import OUTPUTS_DIR, PROJECT_ROOT


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _versions(packages: Iterable[str]) -> dict[str, str]:
    out = {}
    for p in packages:
        try:
            out[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            pass
    return out


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_dir(tag: str, base: Path = OUTPUTS_DIR) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag.lower())[:64] or "run"
    d = base / f"run_{stamp}_{safe}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_metadata(run_dir: Path, step: str, config: Any, extra: dict | None = None) -> None:
    """Write (or update) metadata.json, keeping one config section per pipeline step.

    The first call records the start time; later calls (other steps, resumes) update in place.
    """
    path = run_dir / "metadata.json"
    meta = json.loads(path.read_text()) if path.exists() else {"started_at": now(), "config": {}}
    if dataclasses.is_dataclass(config):
        config = dataclasses.asdict(config)
    meta["config"][step] = config
    meta.update(
        {
            "git_sha": _git("rev-parse", "HEAD") or None,
            "git_dirty": bool(_git("status", "--porcelain")),
            "python": platform.python_version(),
            "packages": _versions(["openai", "pandas", "tyro", "fiction-framing"]),
            "updated_at": now(),
            **(extra or {}),
        }
    )
    tmp = path.with_suffix(f".tmp{os.getpid()}")  # atomic replace: concurrent steps can't leave a torn file
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    os.replace(tmp, path)


class JsonlLog:
    """Append-only, thread-safe JSONL file keyed by a string key field."""

    def __init__(self, path: Path, key: str = "key"):
        self.path, self.key = path, key
        self._lock = threading.Lock()

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut off by a crash; that item is simply redone
        return rows

    def done_keys(self) -> set[str]:
        return {r[self.key] for r in self.read() if r.get("ok")}

    def append(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a") as f:
            f.write(line)
