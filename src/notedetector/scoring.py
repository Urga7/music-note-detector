"""Turning per-note deviations into a score the singer sees.

Two things are scored separately:

* intonation of each note: deviation d_k from the intended note *in the singer's
  own tuning* (so a take sung consistently 30 cents sharp is not penalised);
* intervals between consecutive notes: (p_k - p_{k-1}) - (n_k - n_{k-1}) in cents.
  This does not depend on the tuning reference at all, so transposing the whole
  recording must leave it unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tuning import TuningResult


@dataclass
class ScoreParams:
    full_cents: float = 20.0   # |d| <= full  -> 1 point
    zero_cents: float = 50.0   # |d| >= zero  -> 0 points, linear in between
    max_interval_gap_s: float = 1.0  # intervals across longer rests are not scored


def note_points(dev_cents: np.ndarray, sp: ScoreParams | None = None) -> np.ndarray:
    sp = sp or ScoreParams()
    a = np.abs(np.asarray(dev_cents, float))
    return np.clip((sp.zero_cents - a) / (sp.zero_cents - sp.full_cents), 0.0, 1.0)


def interval_errors(pitch, intended, onset=None, offset=None,
                    sp: ScoreParams | None = None) -> np.ndarray:
    sp = sp or ScoreParams()
    p = np.asarray(pitch, float)
    n = np.asarray(intended, float)
    err = 100.0 * (np.diff(p) - np.diff(n))
    if onset is not None and offset is not None:
        gap = np.asarray(onset)[1:] - np.asarray(offset)[:-1]
        err = np.where(gap <= sp.max_interval_gap_s, err, np.nan)
    return err


def summarize(res: TuningResult, pitch, duration, onset=None, offset=None,
              sp: ScoreParams | None = None) -> dict:
    sp = sp or ScoreParams()
    w = np.asarray(duration, float)
    pts = note_points(res.deviation, sp)
    ie = interval_errors(pitch, res.intended, onset, offset, sp)
    ie_ok = ie[~np.isnan(ie)]
    return {
        "model": res.model,
        "n_notes": int(len(pts)),
        "score": float(100.0 * np.sum(w * pts) / np.sum(w)) if len(pts) else float("nan"),
        "mean_abs_dev_cents": float(np.mean(np.abs(res.deviation))) if len(pts) else float("nan"),
        "in_tune_frac": float(np.mean(np.abs(res.deviation) <= sp.full_cents)) if len(pts) else float("nan"),
        "mean_abs_interval_err_cents": float(np.mean(np.abs(ie_ok))) if ie_ok.size else float("nan"),
        "ambiguous_notes": int(np.sum(res.ambiguous())),
        "final_tuning_cents": float(res.posterior[-1]) if len(pts) else float("nan"),
    }
