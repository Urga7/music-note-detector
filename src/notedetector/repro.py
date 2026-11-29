"""Saving run settings and library versions next to every result, so comparisons
can be repeated exactly."""
from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ["numpy", "scipy", "librosa", "mir_eval", "matplotlib", "soundfile", "sounddevice",
            "numba"]


def _jsonable(o):
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_commit": commit or None,
        "packages": versions,
    }


def save_run_info(outdir: Path, config: dict) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(json.dumps(config, indent=2, default=_jsonable), "utf-8")
    (outdir / "environment.json").write_text(json.dumps(environment(), indent=2), "utf-8")


def dump_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_jsonable), "utf-8")
