"""One synthetic take through the whole pipeline, evaluated under two conditions:

* ``measured`` - pYIN -> segmentation -> tuning model (what the app really does);
* ``oracle``   - the true sung note pitches and boundaries go straight into the
                 tuning model, so only the tuning model's decision is evaluated.

All tuning models receive identical inputs within a condition.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import evaluate as ev
from .notes import SegmentParams, notes_arrays, segment_notes
from .pitch import PyinParams, estimate_pyin
from .synth import GroundTruth, scenario, synthesize
from .tuning import GlobalTuning, KalmanParams, KalmanTuning, StandardTuning


def make_models(kalman: KalmanParams, ablation: bool = True):
    models = [StandardTuning(), GlobalTuning(), KalmanTuning(kalman)]
    if ablation:
        k = KalmanTuning(replace(kalman, huber_c=float("inf"), reopen_after=10**9))
        k.name = "kalman_nonrobust"
        models.append(k)
    return models


def _isolated_stats(gt: GroundTruth, res, ref_idx, est_idx) -> dict:
    """How much one badly-sung note moves the tuning estimate, and whether the
    notes right after it are still decided correctly."""
    iso = gt.isolated[ref_idx]
    if not iso.any():
        return {}
    shift = np.abs(res.posterior[est_idx] - res.reference[est_idx])
    after = np.zeros(len(ref_idx), bool)
    for j in np.flatnonzero(iso):
        after[j + 1: j + 4] = True
    after &= ~iso
    ok = res.intended[est_idx] == gt.target[ref_idx]
    return {"iso_shift_cents": float(np.mean(shift[iso])),
            "normal_shift_cents": float(np.mean(shift[~iso])),
            "acc_after_isolated": float(np.mean(ok[after])) if after.any() else np.nan}


def run_take(scen: str, seed: int, kalman: KalmanParams, pyin: PyinParams | None = None,
             seg: SegmentParams | None = None, conditions=("measured", "oracle"),
             keep_notes: bool = True):
    pyin = pyin or PyinParams()
    seg = seg or SegmentParams()
    cfg = scenario(scen, seed)
    y, gt = synthesize(seed, replace(cfg, sr=pyin.sr, hop=pyin.hop_length))
    base = {"scenario": scen, "seed": seed, "offset_cents": cfg.offset_cents,
            "drift_cents": cfg.drift_cents, "intonation_sd": cfg.intonation_sd}
    rows, note_rows, extra = [], [], {}

    if "measured" in conditions:
        track = estimate_pyin(y, pyin.sr, pyin)
        notes = segment_notes(track, seg)
        pairs = ev.match(gt, notes)
        meas = {**ev.f0_metrics(gt, track), **ev.segmentation_metrics(gt, notes, pairs),
                **ev.note_pitch_metrics(gt, notes, pairs)}
        na = notes_arrays(notes)
        inputs = {"measured": (na["pitch"], na["onset"], na["duration"], pairs[:, 0], pairs[:, 1])}
        extra = {"track": track, "notes": notes, "gt": gt, "pairs": pairs}
    else:
        meas, inputs = {}, {}
    if "oracle" in conditions:
        i = np.arange(len(gt.target))
        inputs["oracle"] = (gt.sung, gt.onset, gt.offset - gt.onset, i, i)

    for cond, (p, on, du, ri, ei) in inputs.items():
        for m in make_models(kalman):
            res = m.fit_predict(p, on, du)
            r = {**base, "condition": cond, "model": m.name,
                 **ev.intended_metrics(gt, res, ri, ei), **_isolated_stats(gt, res, ri, ei)}
            if cond == "measured":
                r.update(meas)
            rows.append(r)
            extra.setdefault("results", {})[(cond, m.name)] = res
            if keep_notes:
                for j, (a, b) in enumerate(zip(ri, ei)):
                    note_rows.append({
                        **{k: base[k] for k in ("scenario", "seed")}, "condition": cond,
                        "model": m.name, "note": int(a), "onset": round(float(gt.onset[a]), 3),
                        "target": int(gt.target[a]), "sung": round(float(gt.sung[a]), 3),
                        "measured": round(float(p[b]), 3),
                        "true_tuning": round(float(gt.tuning[a]), 1),
                        "reference": round(float(res.reference[b]), 1),
                        "intended": int(res.intended[b]),
                        "correct": bool(res.intended[b] == gt.target[a]),
                        "isolated": bool(gt.isolated[a]), "margin": round(float(res.margin[b]), 1),
                    })
    return rows, note_rows, extra
