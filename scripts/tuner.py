"""Live tuner from the microphone, with latency logging.

    python scripts/tuner.py --list                # list audio devices
    python scripts/tuner.py --seconds 30 --log results/realtime/live.csv

Latency is measured on one clock: time.perf_counter() when a block reaches the
callback and again right after its reading has been printed. PortAudio's own
per-block timestamps are not used for the result, because some Windows host APIs
(MME, DirectSound) leave them at 0 while the stream clock counts from boot; they
are still logged (pa_adc_time, pa_current_time) so this can be checked.

    capture -> display  = driver input latency (reported by PortAudio)
                        + callback -> display (measured: queue wait + YIN + printing)
    pitch change -> display = step response + capture -> display
        step response: measured at start-up by feeding the same tuner a synthetic
        A3 -> C4 step; it covers filling the analysis window, the median over the last
        readings and the wait for the block to end

The time the terminal takes to draw the printed line is not included.
"""
from __future__ import annotations

import argparse
import csv
import queue
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector.realtime import BlockTuner, TunerParams  # noqa: E402
from notedetector.repro import dump_json, environment  # noqa: E402

WARMUP_BLOCKS = 10   # the first blocks include stream start-up and are not summarised


def step_response_ms(p: TunerParams) -> float:
    """Time from a pitch step (A3 -> C4) to the end of the block in which the tuner
    first shows C4, on a synthetic harmonic tone, with the given parameters."""
    t = np.arange(2 * p.sr) / p.sr
    f0 = np.where(t < 1.0, 220.0, 261.63)
    ph = 2 * np.pi * np.cumsum(f0) / p.sr
    y = 0.2 * sum(np.sin(h * ph) / h for h in range(1, 10))
    tuner = BlockTuner(p)
    for i in range(len(y) // p.block):
        r = tuner.process(y[i * p.block:(i + 1) * p.block])
        end = (i + 1) * p.block / p.sr
        if end > 1.0 and r.note == 60:
            return 1000 * (end - 1.0)
    return float("nan")


def main() -> None:
    import sounddevice as sd

    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list audio devices and exit")
    ap.add_argument("--device", default=None, help="input device index or name")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--hysteresis", type=float, default=25.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = Ctrl+C)")
    ap.add_argument("--log", default=None, help="CSV file for per-block latency log")
    args = ap.parse_args()
    if args.list:
        print(sd.query_devices())
        return

    dev = int(args.device) if args.device and args.device.isdigit() else args.device
    p = TunerParams(sr=args.sr, block=args.block, window=args.window,
                    hysteresis_cents=args.hysteresis)
    step_ms = step_response_ms(p)
    tuner = BlockTuner(p)
    q: queue.Queue = queue.Queue()

    def callback(indata, frames, t, status):  # audio thread: timestamp, copy and return
        q.put((indata[:, 0].copy(), time.perf_counter(), t.inputBufferAdcTime, t.currentTime,
               status))

    rows, overflows = [], 0
    with sd.InputStream(samplerate=p.sr, blocksize=p.block, channels=1, dtype="float32",
                        device=dev, callback=callback, latency="low") as stream:
        driver_ms = 1000 * stream.latency
        host_api = sd.query_hostapis(sd.query_devices(stream.device)["hostapi"])["name"]
        print(f"{host_api}: driver input latency {driver_ms:.1f} ms; "
              f"block {1000 * p.block / p.sr:.1f} ms, window {1000 * p.window / p.sr:.1f} ms")
        t_end = time.monotonic() + args.seconds if args.seconds else float("inf")
        try:
            while time.monotonic() < t_end:
                block, t_cb, pa_adc, pa_now, status = q.get()
                if status:
                    overflows += 1
                c0 = time.perf_counter()
                r = tuner.process(block)
                c1 = time.perf_counter()
                sys.stdout.write("\r" + r.text() + "   ")
                sys.stdout.flush()
                t_disp = time.perf_counter()
                cb_to_disp = 1000 * (t_disp - t_cb)
                rows.append({"t_callback": t_cb, "t_display": t_disp,
                             "queue_wait_ms": 1000 * (c0 - t_cb),
                             "processing_ms": 1000 * (c1 - c0),
                             "print_ms": 1000 * (t_disp - c1),
                             "callback_to_display_ms": cb_to_disp,
                             "capture_to_display_ms": driver_ms + cb_to_disp,
                             "queue_len": q.qsize(), "pa_adc_time": pa_adc,
                             "pa_current_time": pa_now,
                             "f0_hz": r.f0, "note": r.note, "cents": r.cents})
        except KeyboardInterrupt:
            pass
    print()

    if len(rows) > WARMUP_BLOCKS:
        s = rows[WARMUP_BLOCKS:]
        col = lambda k: np.array([r[k] for r in s], float)  # noqa: E731
        c2d = col("capture_to_display_ms")
        pa_ok = np.mean([(r["pa_adc_time"] > 0 and 0 < r["pa_current_time"] - r["pa_adc_time"] < 1.0)
                         for r in s])
        summary = {
            "host_api": host_api,
            "driver_input_latency_ms": driver_ms,
            "callback_to_display_ms_median": float(np.median(col("callback_to_display_ms"))),
            "callback_to_display_ms_p95": float(np.percentile(col("callback_to_display_ms"), 95)),
            "queue_wait_ms_median": float(np.median(col("queue_wait_ms"))),
            "processing_ms_median": float(np.median(col("processing_ms"))),
            "processing_ms_p95": float(np.percentile(col("processing_ms"), 95)),
            "print_ms_median": float(np.median(col("print_ms"))),
            "capture_to_display_ms_median": float(np.median(c2d)),
            "capture_to_display_ms_p95": float(np.percentile(c2d, 95)),
            "step_response_ms": step_ms,
            "pitch_change_to_display_ms": float(step_ms + np.median(c2d)),
            "block_ms": 1000 * p.block / p.sr, "window_ms": 1000 * p.window / p.sr,
            "blocks": len(rows), "blocks_summarised": len(s), "overflows": overflows,
            "max_queue_len": int(col("queue_len").max()),
            "portaudio_timestamps_valid_frac": float(pa_ok),
        }
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()})
        if args.log:
            path = Path(args.log)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            dump_json(path.with_suffix(".summary.json"),
                      {**summary, "params": vars(args), "environment": environment()})


if __name__ == "__main__":
    main()
