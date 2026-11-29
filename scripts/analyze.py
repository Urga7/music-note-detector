"""Analyse a monophonic recording: measured pitch, estimated tuning, intended notes,
deviations and score, all on one plot.

    python scripts/analyze.py path/to/take.wav [--model kalman|global|standard] [--out DIR]

Writes notes.csv (every note under all three models), f0.csv, summary.json,
analysis_<model>.pdf/.png, config.json and environment.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector.analysis import analyze_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="kalman", choices=["kalman", "global", "standard"])
    ap.add_argument("--out", default=None, help="default: results/analysis/<file stem>")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "results" / "analysis" / Path(args.audio).stem
    summary = analyze_file(args.audio, out, model=args.model)
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
