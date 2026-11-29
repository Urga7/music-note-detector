"""Transposition check: the same synthetic take re-synthesised with the whole
recording raised by different amounts (identical melody, errors and noise).

Expected: interval errors are identical for every model (they do not depend on the
tuning reference); the note score is unchanged for the global and Kalman models,
but changes for the A440 model once the shift pushes notes across +/-50 cents.

    python scripts/transposition_test.py
"""
from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector.notes import notes_arrays, segment_notes  # noqa: E402
from notedetector.pitch import PyinParams, estimate_pyin  # noqa: E402
from notedetector.repro import save_run_info  # noqa: E402
from notedetector.scoring import interval_errors, summarize  # noqa: E402
from notedetector.synth import SynthConfig, synthesize  # noqa: E402
from notedetector.tuning import all_models  # noqa: E402

OUT = ROOT / "results" / "transposition"
SHIFTS = [0, 15, 30, 45, 100, 130, -70]
SEED = 7


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pp = PyinParams()
    base_cfg = SynthConfig(intonation_sd=12.0, sr=pp.sr, hop=pp.hop_length)
    save_run_info(OUT, {"seed": SEED, "shifts_cents": SHIFTS, "synth": base_cfg})
    rows, ref_ie = [], {}
    for sh in SHIFTS:
        y, gt = synthesize(SEED, replace(base_cfg, offset_cents=float(sh)))
        notes = segment_notes(estimate_pyin(y, pp.sr, pp))
        na = notes_arrays(notes)
        for m in all_models():
            res = m.fit_predict(na["pitch"], na["onset"], na["duration"])
            s = summarize(res, na["pitch"], na["duration"], na["onset"], na["offset"])
            ie = interval_errors(na["pitch"], res.intended, na["onset"], na["offset"])
            key = m.name
            if sh == 0:
                ref_ie[key] = ie
            same_len = len(ie) == len(ref_ie[key])
            d = np.nanmax(np.abs(ie - ref_ie[key])) if same_len else np.nan
            rows.append({"shift_cents": sh, "model": m.name, "n_notes": s["n_notes"],
                         "score": round(s["score"], 2),
                         "mean_abs_dev_cents": round(s["mean_abs_dev_cents"], 2),
                         "mean_abs_interval_err_cents": round(s["mean_abs_interval_err_cents"], 2),
                         "max_interval_err_change_cents": round(float(d), 3),
                         "estimated_tuning_cents": round(float(np.median(res.reference)), 1)})
    with open(OUT / "transposition.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
