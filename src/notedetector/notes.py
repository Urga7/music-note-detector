"""Grouping a frame-wise pitch track into notes and measuring each note's pitch.

The measured pitch of a note is taken from its *stable part*: the onset glide
(scoop into the note) and the release are trimmed, and the median over the
remaining frames averages out vibrato. All values are fractional MIDI numbers.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.ndimage import median_filter

from .pitch import PitchTrack


@dataclass
class SegmentParams:
    max_gap_s: float = 0.05          # unvoiced gaps shorter than this are bridged
    smooth_s: float = 0.15           # median filter ~ one vibrato period (5-7 Hz)
    change_semitones: float = 0.6    # departure from the note's centre that opens a new note
    change_min_s: float = 0.04       # ...if it persists at least this long
    min_note_s: float = 0.10         # shorter segments are dropped (glide fragments, clicks)
    trim_start_s: float = 0.06       # onset glide trimmed from the pitch measurement
    trim_start_frac: float = 0.20    # ...or this fraction of the note, whichever is larger
    trim_end_frac: float = 0.10      # release trimmed from the pitch measurement


@dataclass
class Note:
    onset: float           # s
    offset: float          # s
    pitch: float           # measured pitch, fractional MIDI (stable part, median)
    spread_cents: float    # std of the stable part (vibrato / instability), cents
    i0: int = field(repr=False, default=0)   # frame indices [i0, i1)
    i1: int = field(repr=False, default=0)

    @property
    def duration(self) -> float:
        return self.offset - self.onset

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("i0"), d.pop("i1")
        return d


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(int)))
    return list(zip(edges[0::2], edges[1::2]))


def _bridge_gaps(voiced: np.ndarray, midi: np.ndarray, max_gap: int) -> np.ndarray:
    """Close short unvoiced gaps between two voiced runs (e.g. a dropped frame)."""
    v = voiced.copy()
    runs = _runs(voiced)
    for (s0, e0), (s1, _) in zip(runs[:-1], runs[1:]):
        if s1 - e0 <= max_gap and abs(midi[e0 - 1] - midi[s1]) < 1.0:
            v[e0:s1] = True
    return v


def _interp_nans(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    bad = np.isnan(x)
    if bad.all():
        return x
    idx = np.arange(len(x))
    x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def measure_note_pitch(midi: np.ndarray, hop_s: float, p: SegmentParams) -> tuple[float, float]:
    """Median and spread of the stable part of one note's raw pitch curve."""
    n = len(midi)
    a = int(round(max(p.trim_start_s / hop_s, p.trim_start_frac * n)))
    b = n - int(round(p.trim_end_frac * n))
    stable = midi[a:b] if b - a >= 3 else midi
    stable = stable[~np.isnan(stable)]
    if stable.size == 0:
        return float("nan"), float("nan")
    return float(np.median(stable)), float(100.0 * np.std(stable))


def segment_notes(track: PitchTrack, p: SegmentParams | None = None) -> list[Note]:
    p = p or SegmentParams()
    hop_s = track.hop / track.sr
    midi = track.midi
    voiced = track.voiced & ~np.isnan(midi)
    voiced = _bridge_gaps(voiced, _interp_nans(midi), int(round(p.max_gap_s / hop_s)))

    win = max(3, int(round(p.smooth_s / hop_s)) | 1)
    need = max(1, int(round(p.change_min_s / hop_s)))
    min_len = int(round(p.min_note_s / hop_s))

    bounds: list[tuple[int, int]] = []
    for s, e in _runs(voiced):
        seg = _interp_nans(midi[s:e])
        sm = median_filter(seg, size=win, mode="nearest")
        start, run = 0, 0
        for i in range(1, len(sm)):
            # centre of the current note: median of its smoothed curve, skipping the
            # first frames (glide) once the note is long enough
            skip = min(int(round(p.trim_start_s / hop_s)), (i - start) // 2)
            centre = np.median(sm[start + skip:i])
            if abs(sm[i] - centre) > p.change_semitones:
                run += 1
                if run >= need:
                    cut = i - run + 1
                    bounds.append((s + start, s + cut))
                    start, run = cut, 0
            else:
                run = 0
        bounds.append((s + start, e))

    notes = []
    for i0, i1 in bounds:
        if i1 - i0 < min_len:
            continue
        pitch, spread = measure_note_pitch(midi[i0:i1], hop_s, p)
        if np.isnan(pitch):
            continue
        notes.append(Note(float(track.times[i0]), float(track.times[i1 - 1] + hop_s),
                          pitch, spread, i0, i1))
    return notes


def notes_arrays(notes: list[Note]) -> dict[str, np.ndarray]:
    return {
        "onset": np.array([n.onset for n in notes]),
        "offset": np.array([n.offset for n in notes]),
        "pitch": np.array([n.pitch for n in notes]),
        "duration": np.array([n.duration for n in notes]),
        "spread": np.array([n.spread_cents for n in notes]),
    }
