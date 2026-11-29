r"""Three ways of deciding which note the singer intended.

All models receive the *same* sequence of measured note pitches p_k (fractional
MIDI, from ``notes.segment_notes``) and differ only in the tuning reference r_k
(in cents, relative to A4 = 440 Hz) against which note k is judged:

    intended note     n_k = round(p_k - r_k / 100)                    (12-TET, chromatic)
    deviation         d_k = 100 (p_k - n_k) - r_k   in (-50, 50] cents

* ``StandardTuning``  r_k = 0                     (every tuner app: A4 = 440 Hz)
* ``GlobalTuning``    r_k = r for the whole take  (offline; circular mean of all notes)
* ``KalmanTuning``    r_k follows the singer      (causal; robust 1-D Kalman filter)

Kalman model (state = the singer's current tuning, in cents)
--------------------------------------------------------------
    state         x_k = x_{k-1} + w_k,      w_k ~ N(0, q * dt_k)     (slow random-walk drift)
    observation   z_k = 100 (p_k - n_k) = x_k + v_k,  v_k ~ N(0, R)   (per-note intonation error)

The intended note n_k is chosen with the *predicted* reference x_k^- (before the
note is used), so the decision is causal and usable in real time. The innovation
nu_k = z_k - x_k^- is always in (-50, 50]. A single badly-sung note must not be
mistaken for a change of tuning, so the update uses a Huber-clipped innovation:

    x_k = x_k^- + K_k * clip(nu_k, -c sqrt(S_k), +c sqrt(S_k)),   S_k = P_k^- + R

which bounds the influence of any one note to K_k * c * sqrt(S_k) cents.
Initial state: circular mean of the first ``init_notes`` notes, variance R/init_notes.
Optional ``reopen_after``: after that many consecutive same-sign outliers the filter
is re-opened by inflating P (off by default; it did not help on validation takes).

Ambiguity: a semitone shift of the whole take is not identifiable without an
external reference (singing everything 60 cents sharp looks exactly like singing
the next semitone 40 cents flat). Notes whose deviation is within
``ambiguity_cents`` of the +/-50 cent decision boundary are flagged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TuningResult:
    model: str
    reference: np.ndarray   # r_k used to judge note k (prior), cents
    posterior: np.ndarray   # tuning estimate after note k, cents
    intended: np.ndarray    # n_k, integer MIDI
    deviation: np.ndarray   # d_k, cents
    margin: np.ndarray      # 50 - |d_k|: distance to the decision boundary, cents
    outlier: np.ndarray     # note's influence was clipped (Kalman only)

    def ambiguous(self, ambiguity_cents: float = 10.0) -> np.ndarray:
        return self.margin < ambiguity_cents


def _decide(p: np.ndarray, ref_cents: np.ndarray):
    n = np.round(p - ref_cents / 100.0).astype(int)
    d = 100.0 * (p - n) - ref_cents
    return n, d, 50.0 - np.abs(d)


def circular_mean_cents(p: np.ndarray, w: np.ndarray | None = None) -> float:
    """Mean offset from the 12-TET grid, treating cents as a circle of 100.

    The plain mean of (p - round(p)) breaks when notes sit on both sides of the
    +/-50 boundary; the circular mean does not.
    """
    p = np.asarray(p, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    z = np.sum(w * np.exp(2j * np.pi * p))
    return float(100.0 * np.angle(z) / (2 * np.pi))


class StandardTuning:
    name = "standard"

    def fit_predict(self, pitch, onset=None, duration=None) -> TuningResult:
        p = np.asarray(pitch, float)
        ref = np.zeros_like(p)
        n, d, m = _decide(p, ref)
        return TuningResult(self.name, ref, ref.copy(), n, d, m, np.zeros(len(p), bool))


class GlobalTuning:
    """One reference for the whole recording (needs the whole take: offline)."""

    name = "global"

    def __init__(self, duration_weighted: bool = True):
        self.duration_weighted = duration_weighted

    def fit_predict(self, pitch, onset=None, duration=None) -> TuningResult:
        p = np.asarray(pitch, float)
        w = np.asarray(duration, float) if (self.duration_weighted and duration is not None) else None
        r = circular_mean_cents(p, w) if len(p) else 0.0
        ref = np.full_like(p, r)
        n, d, m = _decide(p, ref)
        return TuningResult(self.name, ref, ref.copy(), n, d, m, np.zeros(len(p), bool))


@dataclass
class KalmanParams:
    """Defaults chosen on validation takes by scripts/tune_kalman.py
    (results/kalman_validation/best.json). Only the ratio q/r matters for the
    decisions, because the initial variance is r / init_notes."""

    q: float = 80.0            # drift process noise, cents^2 per second
    r: float = 25.0 ** 2       # per-note intonation noise variance, cents^2
    huber_c: float = 1.0       # innovation clip, in standard deviations sqrt(S)
    init_notes: int = 12       # initial reference = circular mean of the first notes
    reopen_after: int = 10**9  # consecutive same-sign outliers that count as a real change (off)
    init: str = "first_notes"  # or "a440": start from x = 0 with variance p0
    p0: float = 30.0 ** 2      # prior variance for init="a440"


class KalmanTuning:
    name = "kalman"

    def __init__(self, params: KalmanParams | None = None):
        self.p = params or KalmanParams()

    def fit_predict(self, pitch, onset=None, duration=None) -> TuningResult:
        prm = self.p
        pitch = np.asarray(pitch, float)
        k_n = len(pitch)
        onset = np.arange(k_n, dtype=float) if onset is None else np.asarray(onset, float)
        prior = np.zeros(k_n)
        post = np.zeros(k_n)
        outlier = np.zeros(k_n, bool)

        if prm.init == "first_notes" and k_n:
            k0 = min(prm.init_notes, k_n)
            x = circular_mean_cents(pitch[:k0])
            P = prm.r / k0
        else:
            x, P = 0.0, prm.p0

        streak_sign, streak = 0, []
        for k in range(k_n):
            dt = onset[k] - onset[k - 1] if k else 0.0
            P_pred = P + prm.q * max(dt, 0.0)
            x_pred = x
            prior[k] = x_pred

            n_k = round(pitch[k] - x_pred / 100.0)
            nu = 100.0 * (pitch[k] - n_k) - x_pred
            S = P_pred + prm.r
            lim = prm.huber_c * np.sqrt(S)

            nu_used = float(np.clip(nu, -lim, lim))
            if abs(nu) > lim:
                sgn = int(np.sign(nu))
                streak = streak + [nu] if sgn == streak_sign else [nu]
                streak_sign = sgn
                if len(streak) >= prm.reopen_after:   # persistent shift: move to the streak mean
                    nu_used = float(np.mean(streak))
                    P_pred += nu_used ** 2
                    S = P_pred + prm.r
                    streak, streak_sign = [], 0
                else:
                    outlier[k] = True
            else:
                streak, streak_sign = [], 0

            K = P_pred / S
            x = x_pred + K * nu_used
            P = (1.0 - K) * P_pred
            post[k] = x

        n, d, m = _decide(pitch, prior)
        return TuningResult(self.name, prior, post, n, d, m, outlier)

    def describe(self) -> dict:
        return asdict(self.p)


def all_models(kalman: KalmanParams | None = None):
    return [StandardTuning(), GlobalTuning(), KalmanTuning(kalman)]
