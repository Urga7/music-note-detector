"""End-to-end analysis of a monophonic recording (the first usable version):
audio -> pYIN f0 -> notes -> tuning model -> intended notes, deviations, score."""
from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .notes import SegmentParams, notes_arrays, segment_notes
from .pitch import PyinParams, estimate_pyin, load_audio, midi_to_name
from .plotting import plot_analysis
from .repro import dump_json, save_run_info
from .scoring import ScoreParams, summarize
from .tuning import GlobalTuning, KalmanParams, KalmanTuning, StandardTuning

MODELS = {"standard": StandardTuning, "global": GlobalTuning, "kalman": KalmanTuning}


def analyze_file(path, outdir, model: str = "kalman", pyin: PyinParams | None = None,
                 seg: SegmentParams | None = None, kalman: KalmanParams | None = None,
                 score: ScoreParams | None = None) -> dict:
    pyin = pyin or PyinParams()
    seg = seg or SegmentParams()
    kalman = kalman or KalmanParams()
    score = score or ScoreParams()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    y, sr = load_audio(path, pyin.sr)
    track = estimate_pyin(y, sr, pyin)
    notes = segment_notes(track, seg)
    if not notes:
        raise RuntimeError("no notes found in the recording")
    na = notes_arrays(notes)

    summaries = {}
    results = {}
    for name, cls in MODELS.items():
        m = cls(kalman) if name == "kalman" else cls()
        res = m.fit_predict(na["pitch"], na["onset"], na["duration"])
        results[name] = res
        summaries[name] = summarize(res, na["pitch"], na["duration"], na["onset"], na["offset"], score)

    res = results[model]
    with open(outdir / "notes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["onset_s", "offset_s", "measured_midi", "spread_cents"] +
                   [f"{k}_{c}" for k in MODELS for c in ("ref_cents", "intended", "deviation_cents")])
        for i, n in enumerate(notes):
            row = [f"{n.onset:.3f}", f"{n.offset:.3f}", f"{n.pitch:.3f}", f"{n.spread_cents:.1f}"]
            for k in MODELS:
                r = results[k]
                row += [f"{r.reference[i]:.1f}", midi_to_name(r.intended[i]), f"{r.deviation[i]:.1f}"]
            w.writerow(row)
    track.to_csv(outdir / "f0.csv")
    dump_json(outdir / "summary.json", summaries)
    save_run_info(outdir, {"input": str(path), "model_plotted": model, "pyin": asdict(pyin),
                           "segmentation": asdict(seg), "kalman": asdict(kalman),
                           "scoring": asdict(score)})
    plot_analysis(track, notes, res, outdir / f"analysis_{model}.pdf",
                  title=Path(path).name, tol_cents=score.full_cents)
    return summaries
