"""Correctness checks of the measurement front end.

1. Our pYIN (librosa + energy/probability gate) against the official pYIN Vamp
   plugin's regression output for third_party/pyin/testdata/bob_02.wav
   (frame f0 and notes).
2. Pure and harmonic tones of known frequency (on and off the equal-tempered grid):
   librosa pYIN as is (10-cent bins), our refined pYIN, librosa YIN and our own YIN.
3. Speed of each estimator (seconds of CPU per second of audio).

    python scripts/compare_pyin_reference.py [--pyin-dir third_party/pyin]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mir_eval  # noqa: E402

from notedetector.notes import SegmentParams, segment_notes  # noqa: E402
from notedetector.pitch import PyinParams, estimate_pyin, hz_to_midi, load_audio, yin_frame  # noqa: E402
from notedetector.plotting import BLUE, COL_W, FAINT, ORANGE, paper_style  # noqa: E402
from notedetector.repro import dump_json, save_run_info  # noqa: E402

OUT = ROOT / "results" / "pyin_reference"


def vamp_reference(pyin_dir: Path, duration: float):
    """Official output lists voiced frames only; rebuild a full grid (hop 256 @ 44.1 kHz)."""
    ref = np.loadtxt(pyin_dir / "test/regression/expected-smoothedpitchtrack.csv", delimiter=",")
    hop = 256 / 44100
    grid = np.arange(0, duration, hop)
    f = np.zeros(len(grid))
    idx = np.clip(np.round((ref[:, 0] - ref[0, 0]) / hop).astype(int) + int(round(ref[0, 0] / hop)),
                  0, len(grid) - 1)
    f[idx] = ref[:, 1]
    notes = np.loadtxt(pyin_dir / "test/regression/expected-notes.csv", delimiter=",")
    return grid, f, notes


def tone(f0: float, sr: int, kind: str, dur: float = 1.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    if kind == "sine":
        return 0.5 * np.sin(2 * np.pi * f0 * t)
    y = np.zeros_like(t)
    for h in range(1, int(0.45 * sr / f0) + 1):   # band-limited sawtooth
        y += np.sin(2 * np.pi * h * f0 * t) / h
    return 0.3 * y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pyin-dir", default=str(ROOT / "third_party" / "pyin"))
    args = ap.parse_args()
    pdir = Path(args.pyin_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    pp, sp = PyinParams(), SegmentParams()
    save_run_info(OUT, {"pyin": asdict(pp), "segmentation": asdict(sp),
                        "reference": "c4dm/pyin test/regression (Vamp plugin, default settings)"})
    out = {}

    # ---- 1. bob_02 vs official pYIN
    wav = pdir / "testdata" / "bob_02.wav"
    y, sr = load_audio(wav, pp.sr)
    t0 = time.process_time()
    track = estimate_pyin(y, sr, pp)
    out["pyin_cpu_per_audio_s"] = (time.process_time() - t0) / (len(y) / sr)
    rt, rf, rnotes = vamp_reference(pdir, len(y) / sr)
    est = np.nan_to_num(track.f0, nan=0.0)
    scores = mir_eval.melody.evaluate(rt, rf, track.times, est)
    # nearest frame (linear interpolation across a voiced/unvoiced edge would invent octave errors)
    dt = track.times[1] - track.times[0]
    on_grid = est[np.clip(np.round(rt / dt).astype(int), 0, len(est) - 1)]
    vv = (rf > 0) & (on_grid > 0)
    c = 1200 * np.log2(on_grid[vv] / rf[vv])
    out["bob_02_frames"] = {
        "raw_pitch_accuracy": scores["Raw Pitch Accuracy"],
        "raw_chroma_accuracy": scores["Raw Chroma Accuracy"],
        "voicing_recall": scores["Voicing Recall"],
        "voicing_false_alarm": scores["Voicing False Alarm"],
        "overall_accuracy": scores["Overall Accuracy"],
        "median_abs_cents_both_voiced": float(np.median(np.abs(c))),
        "octave_errors_frac": float(np.mean(np.abs(c) > 600)),
    }
    notes = segment_notes(track, sp)
    ref_iv = np.column_stack([rnotes[:, 0], rnotes[:, 0] + rnotes[:, 1]])
    est_iv = np.array([[n.onset, n.offset] for n in notes])
    p, r, f = mir_eval.transcription.onset_precision_recall_f1(ref_iv, est_iv, onset_tolerance=0.05)
    pairs = np.array(mir_eval.transcription.match_note_onsets(ref_iv, est_iv, onset_tolerance=0.05))
    dc = 100 * (np.array([notes[j].pitch for j in pairs[:, 1]]) - hz_to_midi(rnotes[pairs[:, 0], 2]))
    p2, r2, f2 = mir_eval.transcription.onset_precision_recall_f1(ref_iv, est_iv, onset_tolerance=0.1)
    out["bob_02_notes"] = {"n_reference": int(len(rnotes)), "n_ours": len(notes),
                           "onset_p_50ms": p, "onset_r_50ms": r, "onset_f_50ms": f,
                           "onset_f_100ms": f2,
                           "matched_pitch_median_abs_cents": float(np.median(np.abs(dc))),
                           "matched_pitch_within_50c": float(np.mean(np.abs(dc) < 50))}

    # ---- 2. tones of known frequency
    rows = []
    # equal-tempered notes sit exactly on librosa's 10-cent pYIN grid; +7 cents does not
    freqs = [f * 2 ** (det / 1200) for f in (82.41, 110.0, 196.0, 261.63, 440.0, 659.26, 880.0)
             for det in (0.0, 7.0)]
    import librosa
    from dataclasses import replace
    yin_cpu, yin_frames = 0.0, 0
    for kind in ("sine", "saw"):
        for f0 in freqs:
            x = tone(f0, pp.sr, kind)
            tr = estimate_pyin(x, pp.sr, pp)
            mid = tr.f0[5:-5]
            e_pyin = np.nanmedian(np.abs(1200 * np.log2(mid / f0)))
            raw = estimate_pyin(x, pp.sr, replace(pp, refine=False)).f0[5:-5]
            e_raw = np.nanmedian(np.abs(1200 * np.log2(raw / f0)))
            ly = librosa.yin(x, fmin=pp.fmin, fmax=pp.fmax, sr=pp.sr, frame_length=pp.frame_length,
                             hop_length=pp.hop_length)[5:-5]
            e_lyin = np.median(np.abs(1200 * np.log2(ly / f0)))
            own = []
            for i in range(0, len(x) - pp.frame_length, pp.hop_length * 4):
                t1 = time.process_time()
                f_est, _ = yin_frame(x[i:i + pp.frame_length], pp.sr, pp.fmin, pp.fmax)
                yin_cpu += time.process_time() - t1
                yin_frames += 1
                own.append(f_est)
            e_own = np.nanmedian(np.abs(1200 * np.log2(np.array(own) / f0)))
            rows.append({"signal": kind, "f0_hz": round(f0, 2),
                         "pyin_raw_median_abs_cents": round(float(e_raw), 3),
                         "pyin_median_abs_cents": round(float(e_pyin), 3),
                         "librosa_yin_median_abs_cents": round(float(e_lyin), 3),
                         "own_yin_median_abs_cents": round(float(e_own), 3),
                         "own_yin_unvoiced_frac": round(float(np.mean(np.isnan(own))), 3)})
    with open(OUT / "tones.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out["own_yin_ms_per_frame"] = 1000 * yin_cpu / max(yin_frames, 1)
    out["tones_max_error_cents"] = {k: max(r[k] for r in rows) for k in
                                    ("pyin_raw_median_abs_cents", "pyin_median_abs_cents",
                                     "librosa_yin_median_abs_cents", "own_yin_median_abs_cents")}
    out["tones_mean_error_cents"] = {k: float(np.mean([r[k] for r in rows])) for k in
                                     out["tones_max_error_cents"]}
    dump_json(OUT / "summary.json", out)

    # ---- figure: 12-second excerpt, ours vs official
    import matplotlib.pyplot as plt
    paper_style()
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    a, b = 20.0, 32.0
    sel = (rt >= a) & (rt <= b) & (rf > 0)
    ax.scatter(rt[sel], hz_to_midi(rf[sel]), s=4, color=ORANGE, lw=0, label="uradni pYIN (Vamp)")
    s2 = (track.times >= a) & (track.times <= b)
    ax.scatter(track.times[s2], track.midi[s2], s=1.2, color=BLUE, lw=0, label="naš pYIN (librosa)")
    for n in notes:
        if a <= n.onset <= b:
            ax.plot([n.onset, n.offset], [n.pitch, n.pitch], color="#191919", lw=0.9)
    ax.set_xlim(a, b)
    ax.set_xlabel("čas [s]")
    ax.set_ylabel("višina [MIDI]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, markerscale=3, borderpad=0.1)
    ax.grid(axis="y", color=FAINT, lw=0.3, alpha=0.5)
    fig.savefig(OUT / "fig_pyin_vs_vamp.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "fig_pyin_vs_vamp.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    import json
    print(json.dumps(out, indent=2))
    for r_ in rows:
        print(r_)


if __name__ == "__main__":
    main()
