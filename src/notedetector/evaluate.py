"""Evaluation that keeps the three error sources apart.

1. f0 measurement     frame-level, mir_eval.melody (RPA/RCA at 50 cents, voicing)
2. note measurement   segmentation (onset P/R/F, 50 ms) and |measured - true sung pitch|
3. intended note      decided note vs. target note, on matched notes only, so that a
                      segmentation miss is not counted again as a tuning mistake

Conventions fixed before running the experiments:
  * onset tolerance 50 ms (MIREX / Molina et al. 2014), offsets ignored;
  * frames where either reference or estimate is unvoiced are excluded from the cents
    error, and reported through voicing recall / false alarm instead;
  * "transposition-invariant" accuracy allows one integer shift for the whole take
    (the semitone ambiguity that no reference-free method can resolve).
"""
from __future__ import annotations

import numpy as np
import mir_eval

from .notes import Note, notes_arrays
from .pitch import PitchTrack, hz_to_midi
from .synth import GroundTruth
from .tuning import TuningResult

ONSET_TOL = 0.05


def f0_metrics(gt: GroundTruth, track: PitchTrack) -> dict:
    est_f = np.nan_to_num(track.f0, nan=0.0)
    ref_v, ref_c, est_v, est_c = mir_eval.melody.to_cent_voicing(
        gt.times, gt.f0, track.times, est_f)
    m = mir_eval.melody
    # nearest ground-truth frame for every estimated frame (same hop in our setup)
    dt = gt.times[1] - gt.times[0]
    gi = gt.f0[np.clip(np.round(track.times / dt).astype(int), 0, len(gt.f0) - 1)]
    both = (est_f > 0) & (gi > 0)
    err = 100 * (hz_to_midi(est_f[both]) - hz_to_midi(gi[both]))
    return {
        "f0_rpa": m.raw_pitch_accuracy(ref_v, ref_c, est_v, est_c),
        "f0_rca": m.raw_chroma_accuracy(ref_v, ref_c, est_v, est_c),
        "voicing_recall": m.voicing_recall(ref_v, est_v),
        "voicing_false_alarm": m.voicing_false_alarm(ref_v, est_v),
        "f0_median_abs_cents": float(np.median(np.abs(err))) if err.size else np.nan,
        "f0_gross_err_rate": float(np.mean(np.abs(err) > 50)) if err.size else np.nan,
    }


def match(gt: GroundTruth, notes: list[Note], tol: float = ONSET_TOL) -> np.ndarray:
    """Pairs (ref_idx, est_idx) of notes matched by onset."""
    if not notes:
        return np.zeros((0, 2), int)
    na = notes_arrays(notes)
    est_iv = np.column_stack([na["onset"], na["offset"]])
    pairs = mir_eval.transcription.match_note_onsets(gt.intervals(), est_iv, onset_tolerance=tol)
    return np.array(pairs, int).reshape(-1, 2)


def segmentation_metrics(gt: GroundTruth, notes: list[Note], pairs: np.ndarray) -> dict:
    n_ref, n_est, n_m = len(gt.onset), len(notes), len(pairs)
    p = n_m / n_est if n_est else 0.0
    r = n_m / n_ref if n_ref else 0.0
    return {"onset_precision": p, "onset_recall": r,
            "onset_f": 2 * p * r / (p + r) if p + r else 0.0,
            "n_ref_notes": n_ref, "n_est_notes": n_est}


def note_pitch_metrics(gt: GroundTruth, notes: list[Note], pairs: np.ndarray) -> dict:
    if len(pairs) == 0:
        return {"note_pitch_mae_cents": np.nan, "note_pitch_p95_cents": np.nan}
    est = np.array([notes[j].pitch for j in pairs[:, 1]])
    e = np.abs(100 * (est - gt.sung[pairs[:, 0]]))
    return {"note_pitch_mae_cents": float(np.mean(e)),
            "note_pitch_p95_cents": float(np.percentile(e, 95))}


def _circ_diff(a, b):
    """Difference of two tuning references on the 100-cent circle, in (-50, 50]."""
    d = (np.asarray(a) - np.asarray(b) + 50.0) % 100.0 - 50.0
    return d


def intended_metrics(gt: GroundTruth, res: TuningResult, ref_idx: np.ndarray,
                     est_idx: np.ndarray) -> dict:
    tgt = gt.target[ref_idx]
    dec = res.intended[est_idx]
    ok = dec == tgt
    shifts = range(-2, 3)
    ti = max(float(np.mean(dec + s == tgt)) for s in shifts) if len(tgt) else np.nan
    iso = gt.isolated[ref_idx]
    tun_err = np.abs(_circ_diff(res.reference[est_idx], gt.tuning[ref_idx]))
    return {
        "intended_acc": float(np.mean(ok)) if len(ok) else np.nan,
        "intended_acc_transp_inv": ti,
        "intended_acc_e2e": float(np.sum(ok) / len(gt.target)),
        "intended_acc_isolated": float(np.mean(ok[iso])) if iso.any() else np.nan,
        "tuning_mae_cents": float(np.mean(tun_err)) if len(tun_err) else np.nan,
    }


def oracle_pairs(gt: GroundTruth) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(len(gt.target))
    return i, i
