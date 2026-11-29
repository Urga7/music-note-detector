"""Main comparison of the tuning models on synthetic test takes (seeds 0-29).

Outputs (results/synthetic_eval/):
  per_take.csv          one row per take x condition x model
  summary.csv / .md     mean and 95 % CI per scenario x condition x model
  measurement.csv       f0 / segmentation / note-pitch errors per scenario (model independent)
  failures.csv          every wrongly decided note (measured condition), with its cause
  failure_examples.csv  a few typical wrong notes per model and cause
  failure_causes.csv    counts of failure causes per scenario and model
  fig_accuracy.pdf      intended-note accuracy per scenario
  fig_tracking.pdf      tuning estimates on a take with drift and isolated errors
  fig_synthetic_analysis.pdf   the common analysis plot on a synthetic take (with true tuning)
  config.json, environment.json

    python scripts/run_synthetic_eval.py [--seeds 30] [--jobs 2]
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector.experiments import run_take  # noqa: E402
from notedetector.notes import SegmentParams  # noqa: E402
from notedetector.pitch import PyinParams  # noqa: E402
from notedetector.plotting import (COL_W, INK2, MODEL_COLOR, MODEL_LABEL, AQUA,  # noqa: E402
                                   paper_style, plot_analysis)
from notedetector.repro import save_run_info  # noqa: E402
from notedetector.synth import SCENARIOS  # noqa: E402
from notedetector.tuning import KalmanParams  # noqa: E402

OUT = ROOT / "results" / "synthetic_eval"
SC_LABEL = {"A_in_tune": "A\nuglašen", "B_offset": "B\nodmik", "C_drift": "C\ndrsenje",
            "D_drift_isolated": "D\ndrs.+napake", "E_vibrato_glides": "E\nvibrato",
            "F_boundary": "F\nodmik ±50"}
MAIN_MODELS = ["standard", "global", "kalman"]
METRICS = ["intended_acc", "intended_acc_transp_inv", "intended_acc_e2e", "tuning_mae_cents",
           "intended_acc_isolated", "iso_shift_cents", "normal_shift_cents", "acc_after_isolated"]
MEAS = ["f0_rpa", "f0_median_abs_cents", "f0_gross_err_rate", "voicing_recall",
        "voicing_false_alarm", "onset_f", "note_pitch_mae_cents", "note_pitch_p95_cents"]


def _job(args):
    sc, seed = args
    rows, notes, _ = run_take(sc, seed, KalmanParams())
    wrong = [n for n in notes if n["condition"] == "measured" and not n["correct"]]
    return rows, wrong


def _mean_ci(x):
    x = np.asarray([v for v in x if v == v], float)
    if x.size == 0:
        return np.nan, np.nan
    return float(np.mean(x)), float(1.96 * np.std(x, ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0


def classify_failures(wrong, per_take):
    """Why was a note decided wrongly?"""
    take_acc = {(r["scenario"], r["seed"], r["model"]): r for r in per_take
                if r["condition"] == "measured"}
    for n in wrong:
        t = take_acc[(n["scenario"], n["seed"], n["model"])]
        own_err = 100 * (n["sung"] - n["target"]) - n["true_tuning"]   # singer's own error
        meas_err = 100 * (n["measured"] - n["sung"])
        if t["intended_acc"] < 0.5 and t["intended_acc_transp_inv"] > 0.8:
            cause = "semitone_lock"        # whole take decided one semitone off
        elif abs(meas_err) > 20:
            cause = "measurement"          # pYIN / segmentation gave a wrong note pitch
        elif abs(own_err) > 35:
            cause = "singer_error_near_boundary"   # isolated large error: not resolvable
        else:
            cause = "reference_error"      # tuning reference too far from the true one
        n["own_error_cents"] = round(own_err, 1)
        n["measurement_error_cents"] = round(meas_err, 1)
        n["cause"] = cause
    return wrong


def failure_examples(wrong, per_cause: int = 3):
    """A few typical wrong notes per (model, cause): the ones with the largest |own error|
    for singer errors, the largest measurement error for measurement failures, etc."""
    key = {"measurement": "measurement_error_cents", "singer_error_near_boundary": "own_error_cents",
           "reference_error": "own_error_cents", "semitone_lock": "own_error_cents"}
    out = []
    for m in ("standard", "global", "kalman"):
        for cause, k in key.items():
            ws = [w for w in wrong if w["model"] == m and w["cause"] == cause]
            seen, picked = set(), []
            for w in sorted(ws, key=lambda w: -abs(float(w[k]))):
                take = (w["scenario"], w["seed"])
                if cause == "semitone_lock" and take in seen:
                    continue           # one example per locked take is enough
                seen.add(take)
                picked.append(w)
                if len(picked) == per_cause:
                    break
            out += picked
    return out


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list({k: None for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fig_accuracy(summary, path):
    import matplotlib.pyplot as plt
    paper_style()
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    x = np.arange(len(SCENARIOS))
    width = 0.26
    for i, m in enumerate(MAIN_MODELS):
        mean = [summary[(sc, "measured", m)]["intended_acc"][0] * 100 for sc in SCENARIOS]
        ci = [summary[(sc, "measured", m)]["intended_acc"][1] * 100 for sc in SCENARIOS]
        orc = [summary[(sc, "oracle", m)]["intended_acc"][0] * 100 for sc in SCENARIOS]
        xs = x + (i - 1) * (width + 0.02)
        ax.bar(xs, mean, width, color=MODEL_COLOR[m], label=MODEL_LABEL[m], zorder=2)
        ax.errorbar(xs, mean, yerr=ci, fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2, zorder=3)
        ax.scatter(xs, orc, marker="_", s=30, color="#191919", lw=0.9, zorder=4,
                   label="idealna meritev" if i == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels([SC_LABEL[s] for s in SCENARIOS], fontsize=6.5, linespacing=1.1)
    ax.set_ylim(40, 101)
    ax.set_ylabel("pravilne nameravane note [%]")
    ax.grid(axis="y", color="#e3e3e3", lw=0.5, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handlelength=1.2,
              columnspacing=0.9, borderpad=0.1)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_tracking(seed, path):
    import matplotlib.pyplot as plt
    paper_style()
    _, _, ex = run_take("D_drift_isolated", seed, KalmanParams(), conditions=("measured",),
                        keep_notes=False)
    gt, notes, pairs = ex["gt"], ex["notes"], ex["pairs"]
    on = np.array([n.onset for n in notes])
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.plot(gt.onset, gt.tuning, color=AQUA, lw=1.2, ls=(0, (3, 1.5)), label="dejanska", zorder=2)
    for m in ["global", "kalman_nonrobust", "kalman"]:
        res = ex["results"][("measured", m)]
        ax.step(on, res.reference, where="post", color=MODEL_COLOR[m], lw=1.2 if m == "kalman" else 0.9,
                label=MODEL_LABEL[m], zorder=3 if m == "kalman" else 2)
    iso = gt.isolated
    own = 100 * (gt.sung - gt.target)
    ax.scatter(gt.onset[~iso], own[~iso], s=6, color="#b8b8b8", lw=0, zorder=1, label="zapete note")
    ax.scatter(gt.onset[iso], own[iso], s=22, marker="x", color="#191919", lw=0.9, zorder=4,
               label="osamljena napaka")
    ax.set_xlabel("čas [s]")
    ax.set_ylabel("uglasitev [cent]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.4,
              columnspacing=0.8, borderpad=0.1, fontsize=6.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return ex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--tracking-seed", type=int, default=3)
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw the figures from summary.csv without re-running the takes")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        draw_figures(load_summary(OUT / "summary.csv"), args.tracking_seed)
        return
    save_run_info(OUT, {"scenarios": SCENARIOS, "seeds": [0, args.seeds - 1],
                        "pyin": asdict(PyinParams()), "segmentation": asdict(SegmentParams()),
                        "kalman": asdict(KalmanParams()), "onset_tolerance_s": 0.05,
                        "conditions": ["measured", "oracle"]})

    jobs = [(sc, s) for sc in SCENARIOS for s in range(args.seeds)]
    per_take, wrong = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, (rows, w) in enumerate(pool.map(_job, jobs, chunksize=2)):
            per_take += rows
            wrong += w
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)} takes", flush=True)

    write_csv(OUT / "per_take.csv", per_take)
    wrong = classify_failures(wrong, per_take)
    write_csv(OUT / "failures.csv", wrong)
    write_csv(OUT / "failure_examples.csv", failure_examples(wrong))

    # ---- summaries
    summary, srows = {}, []
    models = sorted({r["model"] for r in per_take}, key=lambda m: ["standard", "global", "kalman",
                                                                  "kalman_nonrobust"].index(m))
    for sc in SCENARIOS:
        for cond in ("measured", "oracle"):
            for m in models:
                rs = [r for r in per_take if r["scenario"] == sc and r["condition"] == cond and r["model"] == m]
                stats = {k: _mean_ci([r.get(k, np.nan) for r in rs]) for k in METRICS}
                summary[(sc, cond, m)] = stats
                srows.append({"scenario": sc, "condition": cond, "model": m, "n_takes": len(rs),
                              **{f"{k}_mean": v[0] for k, v in stats.items()},
                              **{f"{k}_ci95": v[1] for k, v in stats.items()}})
    write_csv(OUT / "summary.csv", srows)

    mrows = []
    for sc in SCENARIOS:
        rs = [r for r in per_take if r["scenario"] == sc and r["condition"] == "measured" and r["model"] == "kalman"]
        mrows.append({"scenario": sc, **{k: _mean_ci([r[k] for r in rs])[0] for k in MEAS}})
    write_csv(OUT / "measurement.csv", mrows)

    crows = []
    causes = ["measurement", "semitone_lock", "singer_error_near_boundary", "reference_error"]
    for sc in SCENARIOS:
        for m in models:
            ws = [w for w in wrong if w["scenario"] == sc and w["model"] == m]
            crows.append({"scenario": sc, "model": m, "wrong_notes": len(ws),
                          **{c: sum(w["cause"] == c for w in ws) for c in causes}})
    write_csv(OUT / "failure_causes.csv", crows)

    # ---- markdown overview
    lines = ["# Synthetic evaluation (test seeds 0-%d)\n" % (args.seeds - 1),
             "Intended-note accuracy on matched notes, mean ± 95 % CI over takes.\n"]
    for cond in ("measured", "oracle"):
        lines.append(f"\n## Condition: {cond}\n")
        lines.append("| scenario | " + " | ".join(models) + " |")
        lines.append("|---" * (len(models) + 1) + "|")
        for sc in SCENARIOS:
            cells = [f"{100 * summary[(sc, cond, m)]['intended_acc'][0]:.1f} ± "
                     f"{100 * summary[(sc, cond, m)]['intended_acc'][1]:.1f}" for m in models]
            lines.append(f"| {sc} | " + " | ".join(cells) + " |")
    lines.append("\n## Transposition-invariant accuracy (measured)\n")
    lines.append("| scenario | " + " | ".join(models) + " |")
    lines.append("|---" * (len(models) + 1) + "|")
    for sc in SCENARIOS:
        cells = [f"{100 * summary[(sc, 'measured', m)]['intended_acc_transp_inv'][0]:.1f}" for m in models]
        lines.append(f"| {sc} | " + " | ".join(cells) + " |")
    lines.append("\n## Tuning-tracking error, cents (measured)\n")
    lines.append("| scenario | " + " | ".join(models) + " |")
    lines.append("|---" * (len(models) + 1) + "|")
    for sc in SCENARIOS:
        cells = [f"{summary[(sc, 'measured', m)]['tuning_mae_cents'][0]:.1f}" for m in models]
        lines.append(f"| {sc} | " + " | ".join(cells) + " |")
    lines.append("\n## Isolated errors (scenario D, measured)\n")
    for m in models:
        s = summary[("D_drift_isolated", "measured", m)]
        lines.append(f"- {m}: accuracy on isolated notes {100 * s['intended_acc_isolated'][0]:.1f} %, "
                     f"jump of the estimate at isolated note {s['iso_shift_cents'][0]:.1f} c "
                     f"(normal note {s['normal_shift_cents'][0]:.1f} c), accuracy on the next 3 notes "
                     f"{100 * s['acc_after_isolated'][0]:.1f} %")
    lines.append("\n## Measurement (model independent)\n")
    lines.append("| scenario | " + " | ".join(MEAS) + " |")
    lines.append("|---" * (len(MEAS) + 1) + "|")
    for r in mrows:
        lines.append(f"| {r['scenario']} | " + " | ".join(f"{r[k]:.3f}" for k in MEAS) + " |")
    lines.append("\n## Failure causes (measured, wrongly decided notes)\n")
    lines.append("| scenario | model | wrong | " + " | ".join(causes) + " |")
    lines.append("|---" * (len(causes) + 3) + "|")
    for r in crows:
        lines.append(f"| {r['scenario']} | {r['model']} | {r['wrong_notes']} | " +
                     " | ".join(str(r[c]) for c in causes) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", "utf-8")

    draw_figures(summary, args.tracking_seed)
    print((OUT / "summary.md").read_text("utf-8"))


def load_summary(path):
    summary = {}
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            summary[(r["scenario"], r["condition"], r["model"])] = {
                k: (float(r[f"{k}_mean"]) if r[f"{k}_mean"] else np.nan,
                    float(r[f"{k}_ci95"]) if r[f"{k}_ci95"] else np.nan) for k in METRICS}
    return summary


def draw_figures(summary, tracking_seed: int) -> None:
    fig_accuracy(summary, OUT / "fig_accuracy.pdf")
    ex = fig_tracking(tracking_seed, OUT / "fig_tracking.pdf")
    gt = ex["gt"]
    plot_analysis(ex["track"], ex["notes"], ex["results"][("measured", "kalman")],
                  OUT / "fig_synthetic_analysis.pdf", true_tuning=(gt.onset, gt.tuning),
                  title=f"sintetični posnetek D, seme {tracking_seed}")


if __name__ == "__main__":
    main()
