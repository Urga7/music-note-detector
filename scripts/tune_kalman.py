"""Choose the Kalman parameters on *validation* takes (seeds 1000-1049), never on
the test takes used in run_synthetic_eval.py. Uses the oracle condition (true sung
note pitches), so only the tuning model is being tuned.

Three stages:
  1. q (drift) and R (intonation noise) for a plain Kalman filter (no clipping),
     by mean intended-note accuracy over scenarios A-E (F sits on the +/-50 cent
     boundary by design and is excluded).
  2. With q, R fixed: the clip level c and the re-open rule, again by mean accuracy
     (rounded to 0.1 pp); ties go to the smaller jump of the tuning estimate at an
     isolated bad note (scenario D), then to the simpler rule (no re-open). The
     full trade-off (jump vs. accuracy for every c) is saved for the report.
  3. With q, R, c fixed: the initial reference (circular mean of the first k notes,
     or an A440 prior). Larger k lowers the risk of locking one semitone off, but in
     live use the first k notes only get a provisional score.

    python scripts/tune_kalman.py
"""
from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from notedetector import evaluate as ev  # noqa: E402
from notedetector.experiments import _isolated_stats  # noqa: E402
from notedetector.repro import dump_json, save_run_info  # noqa: E402
from notedetector.synth import scenario, synthesize  # noqa: E402
from notedetector.tuning import KalmanParams, KalmanTuning  # noqa: E402

OUT = ROOT / "results" / "kalman_validation"
SEEDS = range(1000, 1050)
SCENARIOS = ["A_in_tune", "B_offset", "C_drift", "D_drift_isolated", "E_vibrato_glides"]
STAGE1 = {"q": [2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0], "r_sd": [8.0, 10.0, 15.0, 20.0, 25.0]}
STAGE2 = {"huber_c": [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, float("inf")], "reopen_after": [2, 3, 4, 10**9]}
# stage 3: how the first reference is set (circular mean of the first k notes, or an
# A440 prior with standard deviation p0_sd that the first notes then pull away from)
STAGE3 = {"init": [("first_notes", k, None) for k in (1, 2, 4, 6, 8, 12)] +
                  [("a440", None, sd) for sd in (20.0, 30.0, 50.0)]}
NO_REOPEN = 10**9


def evaluate(kp: KalmanParams, takes) -> dict:
    acc = {sc: [] for sc in SCENARIOS}
    tun, iso_shift, normal_shift, after = [], [], [], []
    for sc, gt in takes:
        res = KalmanTuning(kp).fit_predict(gt.sung, gt.onset, gt.offset - gt.onset)
        i = np.arange(len(gt.target))
        m = ev.intended_metrics(gt, res, i, i)
        acc[sc].append(m["intended_acc"])
        tun.append(m["tuning_mae_cents"])
        st = _isolated_stats(gt, res, i, i)
        if st:
            iso_shift.append(st["iso_shift_cents"])
            normal_shift.append(st["normal_shift_cents"])
            after.append(st["acc_after_isolated"])
    return {**{f"acc_{sc}": float(np.mean(v)) for sc, v in acc.items()},
            "acc_mean": float(np.mean([np.mean(v) for v in acc.values()])),
            "tuning_mae": float(np.mean(tun)),
            "iso_shift_cents": float(np.mean(iso_shift)),
            "normal_shift_cents": float(np.mean(normal_shift)),
            "acc_after_isolated": float(np.nanmean(after))}


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    takes = [(sc, synthesize(s, scenario(sc, s), audio=False)[1]) for sc in SCENARIOS for s in SEEDS]
    print(f"{len(takes)} validation takes")
    OUT.mkdir(parents=True, exist_ok=True)

    s1 = []
    for q, r_sd in itertools.product(*STAGE1.values()):
        kp = KalmanParams(q=q, r=r_sd ** 2, huber_c=float("inf"), reopen_after=NO_REOPEN)
        s1.append({"q": q, "r_sd": r_sd, **evaluate(kp, takes)})
    s1.sort(key=lambda r: (-r["acc_mean"], r["tuning_mae"]))
    write_csv(OUT / "stage1_q_r.csv", s1)
    best1 = s1[0]
    print("stage 1 best:", {k: round(v, 4) for k, v in best1.items()})

    s2 = []
    for c, ro in itertools.product(*STAGE2.values()):
        if np.isinf(c) and ro != NO_REOPEN:
            continue
        kp = KalmanParams(q=best1["q"], r=best1["r_sd"] ** 2, huber_c=c, reopen_after=ro)
        s2.append({"huber_c": c, "reopen_after": ro, **evaluate(kp, takes)})
    s2.sort(key=lambda r: (-round(r["acc_mean"], 3), r["iso_shift_cents"], -r["reopen_after"]))
    write_csv(OUT / "stage2_clip.csv", s2)
    best2 = s2[0]
    print("stage 2 best:", {k: round(v, 4) for k, v in best2.items()})

    s3 = []
    for init, k, sd in STAGE3["init"]:
        kp = KalmanParams(q=best1["q"], r=best1["r_sd"] ** 2, huber_c=best2["huber_c"],
                          reopen_after=best2["reopen_after"], init=init,
                          init_notes=k or 4, p0=(sd or 30.0) ** 2)
        s3.append({"init": init, "init_notes": k, "p0_sd": sd, **evaluate(kp, takes)})
    s3.sort(key=lambda r: (-round(r["acc_mean"], 3), r["tuning_mae"]))
    write_csv(OUT / "stage3_init.csv", s3)
    best3 = s3[0]
    print("stage 3 best:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best3.items()})

    chosen = {"q": best1["q"], "r": best1["r_sd"] ** 2, "r_sd": best1["r_sd"],
              "huber_c": best2["huber_c"], "reopen_after": best2["reopen_after"],
              "init": best3["init"], "init_notes": best3["init_notes"], "p0_sd": best3["p0_sd"],
              "stage1": best1, "stage2": best2, "stage3": best3}
    dump_json(OUT / "best.json", chosen)
    save_run_info(OUT, {"seeds": [min(SEEDS), max(SEEDS)], "scenarios": SCENARIOS,
                        "stage1_grid": STAGE1, "stage2_grid": STAGE2, "stage3_grid": STAGE3,
                        "condition": "oracle (true sung note pitches)"})
    fig_tradeoff([r for r in s2 if r["reopen_after"] == NO_REOPEN], best2["huber_c"],
                 OUT / "fig_clip_tradeoff.pdf")
    for r in s2[:10]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


def fig_tradeoff(rows: list[dict], chosen_c: float, path: Path) -> None:
    """Clip level c: jump of the estimate at an isolated error vs. accuracy."""
    import matplotlib.pyplot as plt
    from notedetector.plotting import BLUE, COL_W, INK2, ORANGE, paper_style

    paper_style()
    rows = sorted(rows, key=lambda r: r["huber_c"])
    x = np.arange(len(rows))
    labels = ["∞" if np.isinf(r["huber_c"]) else f"{r['huber_c']:g}" for r in rows]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL_W, 2.4), sharex=True,
                                 gridspec_kw={"hspace": 0.15})
    a1.plot(x, [r["iso_shift_cents"] for r in rows], "-o", color=BLUE, ms=3.5, lw=1.2,
            label="ob osamljeni napaki")
    a1.plot(x, [r["normal_shift_cents"] for r in rows], "-o", color=INK2, ms=3, lw=0.9,
            label="ob običajni noti")
    a1.set_ylabel("premik ocene\n[cent]")
    a1.set_ylim(0, 11)
    a1.set_yticks([0, 5, 10])
    a1.legend(loc="lower right", ncol=2, borderpad=0.1)
    a2.plot(x, [100 * r["acc_C_drift"] for r in rows], "-o",
            color=BLUE, ms=3.5, lw=1.2, label="C: drsenje")
    a2.plot(x, [100 * r["acc_D_drift_isolated"] for r in rows], "-o", color=ORANGE, ms=3.5,
            lw=1.2, label="D: drsenje + napake")
    a2.set_ylabel("pravilne\nnote [%]")
    a2.legend(loc="center right", ncol=2, borderpad=0.1)
    a2.set_xticks(x)
    a2.set_xticklabels(labels)
    a2.set_xlabel("meja omejitve inovacije c  [standardni odkloni]")
    i = next(j for j, r in enumerate(rows) if r["huber_c"] == chosen_c)
    for ax in (a1, a2):
        ax.axvline(i, color="#e3e3e3", lw=4, zorder=0)
    fig.align_ylabels([a1, a2])
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
