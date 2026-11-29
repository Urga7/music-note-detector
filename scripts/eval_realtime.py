"""Offline checks of the block-based tuner (no microphone needed).

1. Block-boundary equivalence: streaming a take block by block gives exactly the
   same YIN estimates as running YIN offline on the same sample spans.
2. Configurations (block, window): processing time per block, jitter on a steady
   tone (std of cents between consecutive blocks), algorithmic delay, and the
   measured response time to a pitch step (A3 -> C4).
3. Note flicker near a note boundary (+45 cents with vibrato), with and without
   hysteresis.

The capture -> display latency of the whole chain must be measured on the target
machine with scripts/tuner.py --log.

    python scripts/eval_realtime.py
"""
from __future__ import annotations

import csv
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector.pitch import midi_to_hz, yin_frame  # noqa: E402
from notedetector.realtime import BlockTuner, TunerParams, blocks_of  # noqa: E402
from notedetector.repro import dump_json, save_run_info  # noqa: E402
from notedetector.synth import scenario, synthesize  # noqa: E402

OUT = ROOT / "results" / "realtime"
SR = 44100


def voice(midi_curve: np.ndarray, sr: int = SR, snr_db: float = 40.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f0 = midi_to_hz(midi_curve)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    y = sum(np.sin(h * ph) / h for h in range(1, 16))
    y = 0.3 * y / np.max(np.abs(y))
    return y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 10 ** (snr_db / 10)), len(y))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = TunerParams()
    save_run_info(OUT, {"tuner": asdict(base), "sr": SR})
    out = {}

    # ---- 1. block-boundary equivalence on a synthetic sung take
    cfg = replace(scenario("E_vibrato_glides", 0), sr=SR)
    y, _ = synthesize(0, cfg)
    p = replace(base, median_of=1, hysteresis_cents=0.0, min_rms_dbfs=-200.0)
    tuner = BlockTuner(p)
    diffs, n_cmp = [], 0
    for i, b in enumerate(blocks_of(y.astype(np.float64), p.block)):
        tuner.push(b)
        end = (i + 1) * p.block
        if end < p.window:
            continue
        f_stream, _ = yin_frame(tuner.buf, SR, p.fmin, p.fmax, p.threshold)
        f_off, _ = yin_frame(y[end - p.window:end].astype(np.float64), SR, p.fmin, p.fmax, p.threshold)
        n_cmp += 1
        if not (np.isnan(f_stream) and np.isnan(f_off)):
            diffs.append(abs(1200 * np.log2(f_stream / f_off)) if f_stream > 0 and f_off > 0 else np.inf)
    out["boundary_equivalence"] = {"blocks_compared": n_cmp,
                                   "max_abs_diff_cents": float(np.max(diffs)) if diffs else 0.0}

    # ---- 2. configurations
    steady = voice(np.full(SR * 3, 57.0 + 0.10))                         # A3 + 10 cents, 3 s
    step_t = 1.0
    step_curve = np.where(np.arange(SR * 2) / SR < step_t, 57.0, 60.0)    # A3 -> C4 at 1 s
    step = voice(step_curve, seed=1)
    rows = []
    for block in (128, 256, 512, 1024):
        for window in (1024, 2048, 4096):
            if window < block:
                continue
            # the window must hold two periods of fmin: short windows raise fmin
            fmin = max(base.fmin, SR / (window / 2 - 3))
            p = replace(base, block=block, window=window, fmin=fmin)
            t = BlockTuner(p)
            cpu = []
            cents = []
            for b in blocks_of(steady, block):
                c0 = time.perf_counter()
                r = t.process(b)
                cpu.append(time.perf_counter() - c0)
                if r.note is not None:
                    cents.append(r.cents)
            cents = np.array(cents[5:])
            t = BlockTuner(p)
            t_switch = np.nan
            for i, b in enumerate(blocks_of(step, block)):
                r = t.process(b)
                t_blk_end = (i + 1) * block / SR
                if t_blk_end > step_t and r.note == 60:
                    t_switch = t_blk_end - step_t
                    break
            rows.append({"block": block, "window": window,
                         "block_ms": 1000 * block / SR, "window_ms": 1000 * window / SR,
                         "algorithmic_delay_ms": 1000 * (block + window / 2) / SR,
                         "step_response_ms": 1000 * t_switch,
                         "cpu_ms_median": 1000 * float(np.median(cpu)),
                         "cpu_ms_p99": 1000 * float(np.percentile(cpu, 99)),
                         "cpu_load_frac": float(np.median(cpu)) / (block / SR),
                         "steady_mean_cents": float(np.mean(cents)),
                         "steady_jitter_cents": float(np.std(np.diff(cents)) / np.sqrt(2)),
                         "fmin_hz": round(fmin, 1)})
    with open(OUT / "configs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out["default_config"] = next(r for r in rows if r["block"] == base.block and r["window"] == base.window)

    # ---- 3. flicker near the boundary
    t_ax = np.arange(SR * 4) / SR
    near = 69.0 + 0.45 + 0.25 * np.sin(2 * np.pi * 5.5 * t_ax)      # A4 + 45 c, vibrato +/-25 c
    yb = voice(near, seed=2)
    flick = {}
    for h in (0.0, 5.0, 15.0, 25.0):
        t = BlockTuner(replace(base, hysteresis_cents=h))
        notes = [t.process(b).note for b in blocks_of(yb, base.block)]
        notes = [n for n in notes if n is not None]
        changes = sum(a != b for a, b in zip(notes[:-1], notes[1:]))
        flick[f"hysteresis_{int(h)}c"] = {"note_changes_per_s": changes / 4.0,
                                          "shown_A4_frac": float(np.mean(np.array(notes) == 69))}
    out["flicker_near_boundary"] = flick
    dump_json(OUT / "summary.json", out)

    import json
    print(json.dumps(out, indent=2))
    for r in rows:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
