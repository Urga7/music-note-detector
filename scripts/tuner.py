"""Live tuner from the microphone, with latency logging.

    python scripts/tuner.py                       # list devices: --list
    python scripts/tuner.py --seconds 30 --log results/realtime/live_latency.csv

For each processed block the log stores the ADC timestamp of the block's last
sample and the stream time right after the reading was printed, so
    capture -> display = t_display - t_adc_last_sample
(PortAudio clock). The driver's own input latency (stream.latency) is reported
separately, because it happens before the timestamps are taken. On Windows,
WASAPI gives the most reliable timestamps; with MME the ADC time may be 0, in
which case the callback time minus the block length is used instead.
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
    tuner = BlockTuner(p)
    q: queue.Queue = queue.Queue()

    def callback(indata, frames, t, status):  # runs on the audio thread: copy and return
        adc = t.inputBufferAdcTime or (t.currentTime - frames / p.sr)
        q.put((indata[:, 0].copy(), adc + (frames - 1) / p.sr, status))

    rows, overflows = [], 0
    with sd.InputStream(samplerate=p.sr, blocksize=p.block, channels=1, dtype="float32",
                        device=dev, callback=callback, latency="low") as stream:
        print(f"input latency reported by the driver: {1000 * stream.latency:.1f} ms; "
              f"block {1000 * p.block / p.sr:.1f} ms, window {1000 * p.window / p.sr:.1f} ms")
        t_end = time.monotonic() + args.seconds if args.seconds else float("inf")
        try:
            while time.monotonic() < t_end:
                block, t_adc, status = q.get()
                if status:
                    overflows += 1
                c0 = time.perf_counter()
                r = tuner.process(block)
                proc_ms = 1000 * (time.perf_counter() - c0)
                sys.stdout.write("\r" + r.text() + "   ")
                sys.stdout.flush()
                t_disp = stream.time
                rows.append({"t_adc_last": t_adc, "t_display": t_disp,
                             "capture_to_display_ms": 1000 * (t_disp - t_adc),
                             "processing_ms": proc_ms, "queue_len": q.qsize(),
                             "f0_hz": r.f0, "note": r.note, "cents": r.cents})
        except KeyboardInterrupt:
            pass
        driver_latency = stream.latency
    print()

    if rows:
        lat = np.array([r["capture_to_display_ms"] for r in rows[10:]] or [np.nan])
        proc = np.array([r["processing_ms"] for r in rows])
        summary = {"driver_input_latency_ms": 1000 * driver_latency,
                   "capture_to_display_ms_median": float(np.nanmedian(lat)),
                   "capture_to_display_ms_p95": float(np.nanpercentile(lat, 95)),
                   "processing_ms_median": float(np.median(proc)),
                   "processing_ms_p95": float(np.percentile(proc, 95)),
                   "block_ms": 1000 * p.block / p.sr, "window_ms": 1000 * p.window / p.sr,
                   "algorithmic_delay_ms": 1000 * (p.block + p.window / 2) / p.sr,
                   "blocks": len(rows), "overflows": overflows}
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
