"""Synthetic sung melodies with fully known ground truth.

Real singing datasets annotate what was *sung* (perceived pitch), not what the
singer *intended*. Here the intended (target) notes are known by construction,
and so are the tuning offset, the drift, each note's intonation error, isolated
bad notes, onset glides and vibrato. That lets us separate

    f0 measurement error   (frame f0 vs. true f0 curve)
    note measurement error (measured note pitch vs. true sung note centre)
    intended-note error    (decided note vs. target note)

The voice is an additive harmonic source shaped by fixed vowel formants (/a/),
with an amplitude envelope and additive white noise at a chosen SNR.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .pitch import midi_to_hz

MAJOR = [0, 2, 4, 5, 7, 9, 11]


@dataclass
class SynthConfig:
    sr: int = 22050
    n_notes: int = 32
    tonic_range: tuple[int, int] = (55, 62)        # G3..D4 tonic; melody spans ~1.5 octaves
    note_dur: tuple[float, float] = (0.35, 0.90)   # s
    rest_prob: float = 0.5                         # otherwise legato
    rest_dur: tuple[float, float] = (0.06, 0.30)
    offset_cents: float = 0.0                      # constant tuning offset of the take
    drift_cents: float = 0.0                       # total linear drift from first to last note
    intonation_sd: float = 10.0                    # per-note random error, cents
    n_isolated: int = 0                            # isolated badly-sung notes
    isolated_cents: tuple[float, float] = (35.0, 45.0)
    isolated_min_index: int = 6                    # keep the first notes clean (reference init)
    glide_prob: float = 0.6                        # scoop into notes that follow a rest
    glide_cents: tuple[float, float] = (50.0, 150.0)
    glide_tau: float = 0.035                       # s, exponential approach to the note centre
    vibrato_cents: float = 25.0                    # vibrato amplitude (half of peak-to-peak)
    vibrato_rate: tuple[float, float] = (5.0, 6.5)
    vibrato_delay: float = 0.15
    jitter_cents: float = 3.0
    snr_db: float = 30.0
    hop: int = 256                                 # ground-truth frame hop


@dataclass
class GroundTruth:
    times: np.ndarray       # frame times
    f0: np.ndarray          # true f0 per frame, Hz (0 = silence)
    onset: np.ndarray
    offset: np.ndarray
    target: np.ndarray      # intended note, integer MIDI
    sung: np.ndarray        # true centre of the sung note, fractional MIDI
    tuning: np.ndarray      # true tuning reference at the note, cents
    isolated: np.ndarray    # note carries an isolated intonation error
    config: dict = field(default_factory=dict)

    def intervals(self) -> np.ndarray:
        return np.column_stack([self.onset, self.offset])


def make_melody(rng: np.random.Generator, cfg: SynthConfig) -> np.ndarray:
    tonic = int(rng.integers(cfg.tonic_range[0], cfg.tonic_range[1] + 1))
    pitches = np.array([tonic + 12 * o + s for o in (-1, 0, 1) for s in MAJOR])
    lo, hi = np.searchsorted(pitches, tonic - 5), np.searchsorted(pitches, tonic + 12)
    idx = int(np.searchsorted(pitches, tonic))
    out = []
    steps = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    probs = np.array([0.04, 0.07, 0.17, 0.25, 0.04, 0.25, 0.1, 0.05, 0.03])
    for _ in range(cfg.n_notes):
        out.append(int(pitches[idx]))
        idx = int(np.clip(idx + rng.choice(steps, p=probs / probs.sum()), lo, hi))
    return np.array(out)


def _formant_gain(f: np.ndarray) -> np.ndarray:
    """Vowel /a/ envelope: three Gaussian formants on a falling floor."""
    g = 0.08 * np.ones_like(f)
    for fc, bw, a in ((730, 130, 1.0), (1090, 160, 0.6), (2440, 220, 0.25)):
        g += a * np.exp(-0.5 * ((f - fc) / bw) ** 2)
    return g


def synthesize(seed: int, cfg: SynthConfig, audio: bool = True) -> tuple[np.ndarray | None, GroundTruth]:
    rng = np.random.default_rng(seed)
    sr = cfg.sr
    targets = make_melody(rng, cfg)
    n = len(targets)
    durs = rng.uniform(*cfg.note_dur, n)
    rests = np.where(rng.random(n) < cfg.rest_prob, rng.uniform(*cfg.rest_dur, n), 0.0)
    rests[0] = 0.3
    # repeated notes are only distinguishable with a rest between them
    rep = np.concatenate([[False], np.diff(targets) == 0])
    rests[rep & (rests == 0)] = rng.uniform(*cfg.rest_dur, int(np.sum(rep & (rests == 0))))

    onset = np.cumsum(rests + np.concatenate([[0.0], durs[:-1]]))
    offset = onset + durs
    total = offset[-1] + 0.4

    mid = 0.5 * (onset + offset)
    frac = (mid - mid[0]) / max(mid[-1] - mid[0], 1e-9)
    tuning = cfg.offset_cents + cfg.drift_cents * frac
    err = rng.normal(0.0, cfg.intonation_sd, n)
    isolated = np.zeros(n, bool)
    if cfg.n_isolated:
        cand = np.arange(cfg.isolated_min_index, n - 2)
        pick = rng.choice(cand, size=min(cfg.n_isolated, len(cand)), replace=False)
        isolated[pick] = True
        err[pick] = rng.choice([-1, 1], len(pick)) * rng.uniform(*cfg.isolated_cents, len(pick))
    sung = targets + (tuning + err) / 100.0
    if not audio:   # ground truth only (same RNG draws for the notes as with audio)
        gt = GroundTruth(np.zeros(0), np.zeros(0), onset, offset, targets, sung, tuning, isolated,
                         config={**asdict(cfg), "seed": seed})
        return None, gt

    # ---- sample-level pitch curve and amplitude envelope
    t = np.arange(int(total * sr)) / sr
    midi_curve = np.full(len(t), np.nan)
    amp = np.zeros(len(t))
    for k in range(n):
        i0, i1 = int(onset[k] * sr), int(offset[k] * sr)
        tt = t[i0:i1] - onset[k]
        c = sung[k]
        if rests[k] == 0 and k > 0:                      # legato: portamento from previous note
            g = sung[k - 1] - c
        elif rng.random() < cfg.glide_prob:              # scoop from below
            g = -rng.uniform(*cfg.glide_cents) / 100.0
        else:
            g = 0.0
        curve = c + g * np.exp(-tt / cfg.glide_tau)
        if durs[k] > 0.35 and cfg.vibrato_cents > 0:
            rate = rng.uniform(*cfg.vibrato_rate)
            fade = np.clip((tt - cfg.vibrato_delay) / 0.15, 0.0, 1.0)
            curve += fade * cfg.vibrato_cents / 100.0 * np.sin(2 * np.pi * rate * tt + rng.uniform(0, 2 * np.pi))
        midi_curve[i0:i1] = curve
        att = np.clip(tt / 0.02, 0, 1)
        rel = np.clip((durs[k] - tt) / 0.04, 0, 1) if (k == n - 1 or rests[k + 1] > 0) else 1.0
        amp[i0:i1] = att * rel if rests[k] > 0 or k == 0 else rel
    if cfg.jitter_cents > 0:                             # slow random pitch jitter
        jit = np.convolve(rng.normal(0, 1, len(t)), np.ones(int(0.03 * sr)), "same")
        jit *= cfg.jitter_cents / 100.0 / (np.std(jit) + 1e-12)
        midi_curve = midi_curve + jit

    f0 = np.where(np.isnan(midi_curve), 0.0, midi_to_hz(np.nan_to_num(midi_curve, nan=60.0)))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    y = np.zeros(len(t))
    for h in range(1, 41):
        fh = h * f0
        a = np.where(fh < 0.45 * sr, _formant_gain(fh) / h ** 0.7, 0.0)
        if not np.any(a):
            break
        y += a * np.sin(h * phase)
    y *= amp
    p_sig = np.mean(y[amp > 0.5] ** 2)
    y += rng.normal(0.0, np.sqrt(p_sig / 10 ** (cfg.snr_db / 10)), len(y))
    y = (0.5 * y / np.max(np.abs(y))).astype(np.float32)

    ft = np.arange(0, total, cfg.hop / sr)
    gi = np.minimum((ft * sr).astype(int), len(f0) - 1)
    f0_frames = np.where(amp[gi] > 0.3, f0[gi], 0.0)
    gt = GroundTruth(ft, f0_frames, onset, offset, targets, sung, tuning, isolated,
                     config={**asdict(cfg), "seed": seed})
    return y, gt


# --------------------------------------------------------------------------- scenarios
def scenario(name: str, seed: int) -> SynthConfig:
    """Evaluation scenarios. Random ranges are drawn per seed (separate RNG stream).

    Every take gets its own singer accuracy (per-note intonation sd 8-20 cents).
    """
    rng = np.random.default_rng(10_000 + seed)
    sgn = lambda: float(rng.choice([-1, 1]))  # noqa: E731
    base = {"intonation_sd": float(rng.uniform(8, 20))}
    if name == "A_in_tune":
        return SynthConfig(**base)
    if name == "B_offset":
        return SynthConfig(**base, offset_cents=sgn() * rng.uniform(20, 45))
    if name == "C_drift":
        return SynthConfig(**base, offset_cents=rng.uniform(-20, 20),
                           drift_cents=sgn() * rng.uniform(60, 100))
    if name == "D_drift_isolated":
        return SynthConfig(**base, offset_cents=rng.uniform(-20, 20),
                           drift_cents=sgn() * rng.uniform(60, 100), n_isolated=3)
    if name == "E_vibrato_glides":
        return SynthConfig(**base, offset_cents=rng.uniform(-20, 20),
                           drift_cents=sgn() * rng.uniform(30, 50),
                           vibrato_cents=50.0, glide_prob=1.0, glide_cents=(100.0, 200.0))
    if name == "F_boundary":
        return SynthConfig(**base, offset_cents=sgn() * rng.uniform(45, 55))
    raise KeyError(name)


SCENARIOS = ["A_in_tune", "B_offset", "C_drift", "D_drift_isolated", "E_vibrato_glides", "F_boundary"]
