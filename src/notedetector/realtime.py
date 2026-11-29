"""Block-based real-time tuner (basic version: A4 = 440 Hz reference).

Audio arrives in blocks of ``block`` samples. A ring buffer keeps the last
``window`` samples; after every block, YIN runs on the whole buffer. Because the
buffer always holds a contiguous stretch of the signal, the estimate does not
depend on where block boundaries fall (checked in scripts/eval_realtime.py).

Displayed-note hysteresis: the shown note changes only when the pitch is more
than 50 + ``hysteresis_cents`` cents away from it, which stops flicker when a
singer sits near the boundary between two notes.

Latency budget (pitch change -> screen):
    device input latency (driver)            reported by PortAudio
  + block / sr                               waiting for the block to fill
  + about window / (2 sr)                    the change must dominate the analysis window
  + processing + printing                    measured
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .pitch import hz_to_midi, midi_to_name, yin_frame


@dataclass
class TunerParams:
    sr: int = 44100
    block: int = 512            # 11.6 ms
    window: int = 2048          # 46 ms; holds 2 periods of fmin
    fmin: float = 65.41
    fmax: float = 1046.5
    threshold: float = 0.15
    min_rms_dbfs: float = -50.0
    median_of: int = 3          # median of the last estimates (removes single-block blips)
    hysteresis_cents: float = 25.0   # must exceed typical vibrato depth (see eval_realtime)
    a4_hz: float = 440.0


@dataclass
class Reading:
    f0: float          # Hz, NaN if no pitch
    midi: float        # fractional MIDI
    note: int | None   # displayed note
    cents: float       # deviation from the displayed note
    rms_dbfs: float

    def text(self) -> str:
        if self.note is None:
            return "   --          "
        bar_pos = int(np.clip(round(self.cents / 5), -10, 10))
        bar = ["·"] * 21
        bar[10] = "|"
        bar[10 + bar_pos] = "█"
        return f"{midi_to_name(self.note):>4} {self.cents:+6.1f} c  {''.join(bar)}  {self.f0:7.2f} Hz"


class BlockTuner:
    def __init__(self, p: TunerParams | None = None):
        self.p = p or TunerParams()
        self.buf = np.zeros(self.p.window, dtype=np.float64)
        self.filled = 0
        self.recent: deque[float] = deque(maxlen=max(1, self.p.median_of))
        self.note: int | None = None

    def reset(self) -> None:
        self.__init__(self.p)

    def push(self, block: np.ndarray) -> None:
        b = np.asarray(block, dtype=np.float64).ravel()
        n = len(b)
        if n >= len(self.buf):
            self.buf[:] = b[-len(self.buf):]
        else:
            self.buf[:-n] = self.buf[n:]
            self.buf[-n:] = b
        self.filled = min(len(self.buf), self.filled + n)

    def raw_f0(self) -> tuple[float, float]:
        """YIN on the current buffer -> (f0 Hz or NaN, rms dBFS)."""
        rms = float(np.sqrt(np.mean(self.buf ** 2)) + 1e-12)
        rms_db = 20 * np.log10(rms)
        if self.filled < len(self.buf) or rms_db < self.p.min_rms_dbfs:
            return float("nan"), rms_db
        f0, _ = yin_frame(self.buf, self.p.sr, self.p.fmin, self.p.fmax, self.p.threshold)
        return f0, rms_db

    def process(self, block: np.ndarray) -> Reading:
        self.push(block)
        f0, rms_db = self.raw_f0()
        if np.isnan(f0):
            self.recent.clear()
            self.note = None
            return Reading(float("nan"), float("nan"), None, float("nan"), rms_db)
        self.recent.append(f0)
        f = float(np.median(self.recent))
        m = float(hz_to_midi(f)) - 12 * np.log2(self.p.a4_hz / 440.0)
        if self.note is None or abs(m - self.note) > 0.5 + self.p.hysteresis_cents / 100.0:
            self.note = int(round(m))
        return Reading(f, m, self.note, 100.0 * (m - self.note), rms_db)


def run_stream(blocks, p: TunerParams | None = None) -> list[Reading]:
    """Feed an iterable of blocks (offline simulation of the stream)."""
    t = BlockTuner(p)
    return [t.process(b) for b in blocks]


def blocks_of(y: np.ndarray, block: int):
    for i in range(0, len(y) - block + 1, block):
        yield y[i:i + block]
