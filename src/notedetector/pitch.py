"""Fundamental-frequency (f0) estimation and pitch-unit helpers.

Two estimators live here:

* ``estimate_pyin`` - offline, probabilistic YIN with HMM smoothing (librosa's
  implementation of Mauch & Dixon, 2014). This is the measurement front end for
  recording analysis; every tuning model receives the same pYIN output.
* ``yin_frame`` - a plain YIN (de Cheveigne & Kawahara, 2002) for a single frame,
  written out step by step. It is cheap enough for block-wise real-time use and
  is the estimator inside the real-time tuner.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

A4_HZ = 440.0
A4_MIDI = 69
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# --------------------------------------------------------------------------- units
def hz_to_midi(f: np.ndarray | float) -> np.ndarray | float:
    """Fractional MIDI number; NaN for f <= 0 or NaN."""
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = A4_MIDI + 12.0 * np.log2(f / A4_HZ)
    m = np.where(f > 0, m, np.nan)
    return m if m.ndim else float(m)


def midi_to_hz(m: np.ndarray | float) -> np.ndarray | float:
    m = np.asarray(m, dtype=float)
    f = A4_HZ * 2.0 ** ((m - A4_MIDI) / 12.0)
    return f if f.ndim else float(f)


def midi_to_name(m: int) -> str:
    """60 -> 'C4'."""
    m = int(m)
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def cents(a_midi, b_midi):
    """Signed distance a - b in cents."""
    return 100.0 * (np.asarray(a_midi, float) - np.asarray(b_midi, float))


# --------------------------------------------------------------------------- tracks
@dataclass
class PitchTrack:
    """Frame-wise f0 estimate. ``f0`` is NaN where the frame is unvoiced."""

    times: np.ndarray
    f0: np.ndarray
    voiced: np.ndarray
    voiced_prob: np.ndarray
    sr: int
    hop: int
    rms_db: np.ndarray | None = None

    @property
    def midi(self) -> np.ndarray:
        return hz_to_midi(self.f0)

    def to_csv(self, path) -> None:
        data = np.column_stack([self.times, np.nan_to_num(self.f0), self.voiced.astype(int),
                                self.voiced_prob])
        np.savetxt(path, data, delimiter=",", fmt=["%.6f", "%.3f", "%d", "%.4f"],
                   header="time_s,f0_hz,voiced,voiced_prob", comments="")


@dataclass
class PyinParams:
    sr: int = 22050
    fmin: float = 65.41     # C2 - covers bass voices
    fmax: float = 1046.5    # C6 - covers soprano voices
    frame_length: int = 1024  # 46 ms at 22.05 kHz (same as the official pYIN plugin at 44.1 kHz)
    hop_length: int = 256     # 11.6 ms
    min_rms_db: float = -35.0     # frames quieter than this (re. 99th-percentile RMS) are unvoiced
    min_voiced_prob: float = 0.1  # librosa voices quiet background with very low probability
    refine: bool = True           # librosa's pYIN returns f0 on a 10-cent grid; refine each
                                  # voiced frame with YIN + parabolic interpolation


def load_audio(path, sr: int | None = 22050) -> tuple[np.ndarray, int]:
    """Load a recording as mono float audio, resampled to ``sr``.

    Formats libsndfile cannot read (m4a/AAC, wma, ...) are converted to a
    temporary .wav with ffmpeg first; librosa >= 1.0 no longer falls back to
    audioread on its own.
    """
    import librosa
    import soundfile as sf

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        y, sr_ = librosa.load(path, sr=sr, mono=True)
    except sf.LibsndfileError:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / (path.stem + ".wav")
            convert_to_wav(path, wav)
            y, sr_ = librosa.load(wav, sr=sr, mono=True)
    return y, sr_


def convert_to_wav(src, dst) -> None:
    """Decode any ffmpeg-readable file to a 16-bit PCM .wav at its native rate."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"cannot read {src}: format not supported by libsndfile and "
                           "ffmpeg is not on PATH (install it, or convert the file to .wav)")
    res = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                          "-i", str(src), "-vn", "-acodec", "pcm_s16le", str(dst)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg could not convert {src}:\n{res.stderr.strip()}")


def estimate_pyin(y: np.ndarray, sr: int, p: PyinParams | None = None) -> PitchTrack:
    import librosa

    p = p or PyinParams(sr=sr)
    f0, voiced, vprob = librosa.pyin(
        y, fmin=p.fmin, fmax=p.fmax, sr=sr,
        frame_length=p.frame_length, hop_length=p.hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=p.hop_length)
    rms = librosa.feature.rms(y=y, frame_length=p.frame_length, hop_length=p.hop_length)[0]
    rms = rms[: len(f0)]
    rms_db = 20 * np.log10(rms / (np.percentile(rms, 99) + 1e-12) + 1e-12)
    voiced = voiced & (rms_db > p.min_rms_db) & (vprob >= p.min_voiced_prob)
    f0 = np.where(voiced, f0, np.nan)
    if p.refine:
        f0 = refine_f0(y, f0, sr, p.frame_length, p.hop_length)
    return PitchTrack(times, f0, voiced.astype(bool), vprob, sr, p.hop_length, rms_db)


def refine_f0(y: np.ndarray, f0: np.ndarray, sr: int, frame_length: int, hop: int) -> np.ndarray:
    """Replace pYIN's quantised f0 (10-cent bins in librosa) by the YIN estimate of the
    same frame: the minimum of the normalised difference function within +/-1 semitone
    of pYIN's lag, refined by parabolic interpolation. pYIN still decides voicing and
    which period (octave) is right; this step only adds sub-bin precision, as in the
    original pYIN, whose outputs are genuine YIN estimates."""
    pad = frame_length // 2
    yp = np.pad(np.asarray(y, np.float64), pad)       # librosa centres frames, zero padding
    out = f0.copy()
    for i in np.flatnonzero(~np.isnan(f0)):
        x = yp[i * hop: i * hop + frame_length]
        if len(x) < frame_length:
            continue
        t0 = sr / f0[i]
        lo = max(2, int(np.floor(t0 * 2 ** (-1 / 12))))
        hi = int(np.ceil(t0 * 2 ** (1 / 12))) + 1
        if hi + 1 >= frame_length // 2:
            continue
        d = yin_difference(x, hi + 2)
        dn = yin_cmnd(d)
        t = lo + int(np.argmin(dn[lo:hi + 1]))
        if t <= lo or t >= hi:          # minimum on the edge of the search range: keep pYIN
            continue
        out[i] = sr / (t + parabolic_shift(d, t))
    return out


def parabolic_shift(d: np.ndarray, t: int) -> float:
    """Sub-sample offset of the minimum of d around integer lag t.

    Fitted on the raw difference function d(tau), not on the normalised d'(tau):
    the normalisation bends d' near short lags, which biased high notes by up to
    ~2 cents in our tone tests; on d the bias is below 0.05 cents for pure tones."""
    if t <= 0 or t + 1 >= len(d):
        return 0.0
    a, b, c = d[t - 1], d[t], d[t + 1]
    denom = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0)) if denom > 0 else 0.0


# --------------------------------------------------------------------------- YIN
def yin_difference(x: np.ndarray, tau_max: int) -> np.ndarray:
    """YIN difference function d(tau) = sum_j (x_j - x_{j+tau})^2, tau = 0..tau_max-1.

    Computed with FFT-based autocorrelation, so the cost is O(W log W) instead of
    O(W * tau_max). W = len(x) - tau_max is the integration window.
    """
    x = np.asarray(x, dtype=np.float64)
    w = len(x) - tau_max
    if w <= 0:
        raise ValueError("frame shorter than tau_max")
    n_fft = 1 << int(np.ceil(np.log2(len(x) + w)))
    fx = np.fft.rfft(x, n_fft)
    fw = np.fft.rfft(x[:w], n_fft)
    # r[tau] = sum_{j<w} x_j x_{j+tau}
    r = np.fft.irfft(np.conj(fw) * fx, n_fft)[:tau_max]
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    energy0 = cs[w]                                          # sum_{j<w} x_j^2
    energy_tau = cs[np.arange(tau_max) + w] - cs[np.arange(tau_max)]  # sum x_{j+tau}^2
    return energy0 + energy_tau - 2.0 * r


def yin_cmnd(d: np.ndarray) -> np.ndarray:
    """Cumulative mean normalised difference d'(tau); d'(0) = 1."""
    out = np.ones_like(d)
    cs = np.cumsum(d[1:])
    tau = np.arange(1, len(d))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.where(cs > 0, d[1:] * tau / cs, 1.0)
    return out


def yin_frame(x: np.ndarray, sr: int, fmin: float = 65.41, fmax: float = 1046.5,
              threshold: float = 0.15) -> tuple[float, float]:
    """Plain YIN on one frame. Returns (f0_hz, aperiodicity); f0 = NaN if unvoiced.

    Steps (de Cheveigne & Kawahara 2002): difference function, cumulative mean
    normalisation, absolute threshold (first local minimum below ``threshold``),
    parabolic interpolation of the minimum (on d, see ``parabolic_shift``).
    """
    tau_min = max(2, int(sr / fmax))
    tau_max = int(sr / fmin) + 2
    if len(x) < 2 * tau_max:
        raise ValueError("frame must hold at least two periods of fmin")
    d = yin_difference(x, tau_max)
    dn = yin_cmnd(d)
    seg = dn[tau_min:tau_max - 1]
    below = np.nonzero(seg < threshold)[0]
    if below.size:
        t = below[0] + tau_min
        while t + 1 < tau_max - 1 and dn[t + 1] < dn[t]:  # walk down to local minimum
            t += 1
    else:
        t = int(np.argmin(seg)) + tau_min
        if dn[t] > 0.5:           # no convincing periodicity
            return float("nan"), float(dn[t])
    aper = float(dn[t])
    if below.size == 0 and aper > threshold * 2:
        return float("nan"), aper
    return float(sr / (t + parabolic_shift(d, t))), aper
