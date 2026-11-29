"""Evaluation on real singing: the vocadito dataset (40 solo tracks, two annotators).

vocadito has no "intended notes" - its notes are the pitches that were actually sung -
so three separate questions are answered:

1. f0 measurement: our pitch track vs. the hand-corrected f0 annotation, for our
   refined pYIN and for librosa's pYIN as is (10-cent grid). Caveat: the annotation
   started from pYIN in Tony, so it favours pYIN-like estimators.
2. Notes: our notes vs. annotator A1 and A2, and A2 vs. A1. The agreement between the
   two experts is a realistic upper bound. Measures (mir_eval): onset F (50 ms),
   onset+pitch F (50 ms, 50 cents), onset+pitch+offset F (offset 20 %), and the pitch
   difference of onset-matched notes.
3. Tuning of real singers: the three tuning models run on A1's note pitches (expert
   measurement) and on ours. Reported per track: global offset, how far the Kalman
   reference moves (drift), the singer's intonation spread around each reference, how
   often the models disagree, and how often our measurement changes a model's decision
   compared with A1's notes (onset-matched notes).

    python scripts/eval_vocadito.py [--root data/vocadito]
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mir_eval  # noqa: E402

from notedetector.datasets import NoteAnnotation, load_vocadito  # noqa: E402
from notedetector.notes import SegmentParams, notes_arrays, segment_notes  # noqa: E402
from notedetector.pitch import PyinParams, estimate_pyin, hz_to_midi, load_audio, midi_to_hz  # noqa: E402
from notedetector.plotting import (BLUE, COL_W, FAINT, INK2, MODEL_COLOR, MODEL_LABEL,  # noqa: E402
                                   paper_style, plot_analysis)
from notedetector.repro import dump_json, save_run_info  # noqa: E402
from notedetector.tuning import KalmanParams, all_models  # noqa: E402

ONSET_TOL = 0.05
PITCH_TOL_CENTS = 50.0


# --------------------------------------------------------------------------- 1. f0
def f0_scores(ref_t, ref_f, est_t, est_f) -> dict:
    """Our f0 sampled at the reference frames (nearest frame), then mir_eval."""
    est_f = np.nan_to_num(est_f, nan=0.0)
    dt = est_t[1] - est_t[0]
    on_ref = est_f[np.clip(np.round(ref_t / dt).astype(int), 0, len(est_f) - 1)]
    rv, rc, ev, ec = mir_eval.melody.to_cent_voicing(ref_t, ref_f, ref_t, on_ref)
    m = mir_eval.melody
    both = (ref_f > 0) & (on_ref > 0)
    c = 1200 * np.log2(on_ref[both] / ref_f[both])
    return {"rpa": m.raw_pitch_accuracy(rv, rc, ev, ec), "rca": m.raw_chroma_accuracy(rv, rc, ev, ec),
            "voicing_recall": m.voicing_recall(rv, ev), "voicing_false_alarm": m.voicing_false_alarm(rv, ev),
            "overall_accuracy": m.overall_accuracy(rv, rc, ev, ec),
            "median_abs_cents": float(np.median(np.abs(c))) if c.size else np.nan,
            "octave_err_frac": float(np.mean(np.abs(c) > 600)) if c.size else np.nan}


# --------------------------------------------------------------------------- 2. notes
def note_scores(ref: NoteAnnotation, est_iv, est_hz) -> dict:
    if len(ref) == 0 or len(est_iv) == 0:
        return {k: np.nan for k in ("onset_f", "onset_pitch_f", "onset_pitch_offset_f",
                                    "matched_pitch_median_abs_cents", "n_ref", "n_est")}
    t = mir_eval.transcription
    _, _, f_on = t.onset_precision_recall_f1(ref.intervals, est_iv, onset_tolerance=ONSET_TOL)
    _, _, f_onp, _ = t.precision_recall_f1_overlap(ref.intervals, ref.pitch_hz, est_iv, est_hz,
                                                   onset_tolerance=ONSET_TOL,
                                                   pitch_tolerance=PITCH_TOL_CENTS, offset_ratio=None)
    _, _, f_onpoff, _ = t.precision_recall_f1_overlap(ref.intervals, ref.pitch_hz, est_iv, est_hz,
                                                      onset_tolerance=ONSET_TOL,
                                                      pitch_tolerance=PITCH_TOL_CENTS)
    pairs = np.array(t.match_note_onsets(ref.intervals, est_iv, onset_tolerance=ONSET_TOL)).reshape(-1, 2)
    dc = 1200 * np.log2(est_hz[pairs[:, 1]] / ref.pitch_hz[pairs[:, 0]]) if len(pairs) else np.zeros(0)
    return {"onset_f": f_on, "onset_pitch_f": f_onp, "onset_pitch_offset_f": f_onpoff,
            "matched_pitch_median_abs_cents": float(np.median(np.abs(dc))) if dc.size else np.nan,
            "n_ref": len(ref), "n_est": len(est_iv)}


# --------------------------------------------------------------------------- 3. tuning
def robust_sd(x) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else np.nan


def tuning_stats(pitch_midi, onset, duration, kalman: KalmanParams) -> tuple[dict, dict]:
    res = {m.name: m.fit_predict(pitch_midi, onset, duration) for m in all_models(kalman)}
    k = res["kalman"]
    out = {"global_offset_cents": float(res["global"].reference[0]),
           "kalman_range_cents": float(np.max(k.posterior) - np.min(k.posterior)),
           "kalman_end_minus_start_cents": float(k.posterior[-1] - k.reference[0]),
           "disagree_standard_kalman": float(np.mean(res["standard"].intended != k.intended)),
           "disagree_global_kalman": float(np.mean(res["global"].intended != k.intended))}
    for name, r in res.items():
        out[f"{name}_mean_abs_dev"] = float(np.mean(np.abs(r.deviation)))
        out[f"{name}_median_abs_dev"] = float(np.median(np.abs(r.deviation)))   # what the singer sees
        out[f"{name}_robust_sd"] = robust_sd(r.deviation)    # spread only; a constant offset cancels
        out[f"{name}_ambiguous_frac"] = float(np.mean(r.ambiguous()))
    return out, res


def decision_consistency(ref: NoteAnnotation, res_ref, est_iv, res_est) -> dict:
    """Share of onset-matched notes where a model decides the same intended note
    from our measured notes as from the annotator's notes."""
    pairs = np.array(mir_eval.transcription.match_note_onsets(
        ref.intervals, est_iv, onset_tolerance=ONSET_TOL)).reshape(-1, 2)
    out = {"matched_notes": len(pairs)}
    for name in res_ref:
        same = res_ref[name].intended[pairs[:, 0]] == res_est[name].intended[pairs[:, 1]]
        out[f"same_decision_{name}"] = float(np.mean(same)) if len(pairs) else np.nan
    return out


# --------------------------------------------------------------------------- figures
def fig_notes(rows, path):
    import matplotlib.pyplot as plt
    paper_style()
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    x = np.array([r.get("A2_vs_A1_onset_pitch_f", np.nan) for r in rows], float)
    y = np.array([r.get("ours_vs_A1_onset_pitch_f", np.nan) for r in rows], float)
    ax.plot([0, 1], [0, 1], color=FAINT, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.scatter(x, y, s=14, color=BLUE, edgecolor="white", lw=0.5, zorder=2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("ujemanje anotatorjev A2 z A1 (F, začetek + višina)")
    ax.set_ylabel("naš sistem z A1 (F)")
    ax.text(0.04, 0.95, f"mediana: naš {np.nanmedian(y):.2f}, A2 {np.nanmedian(x):.2f}",
            transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_deviation(devs: dict[str, np.ndarray], path, full_cents: float = 20.0):
    """Cumulative share of notes within |deviation| <= x of the intended note."""
    import matplotlib.pyplot as plt
    paper_style()
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    ax.axvline(full_cents, color=FAINT, lw=0.8, ls=(0, (3, 2)), zorder=0)
    for name in ("standard", "global", "kalman"):
        a = np.sort(np.abs(devs[name]))
        share = 100 * np.arange(1, a.size + 1) / a.size
        within = 100 * np.mean(a <= full_cents)
        ax.step(np.concatenate([[0], a]), np.concatenate([[0], share]), where="post", lw=1.4,
                color=MODEL_COLOR[name], label=f"{MODEL_LABEL[name]}: {within:.0f} % do {full_cents:.0f} c")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 101)
    ax.set_xlabel("|odstopanje od nameravane note| [cent]")
    ax.set_ylabel("delež not [%]")
    ax.legend(loc="lower right", borderpad=0.1, fontsize=6.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(str(path).replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def _agg(rows, key):
    v = np.array([r[key] for r in rows
                  if isinstance(r.get(key), (int, float)) and r[key] == r[key]], float)
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "min": float(np.min(v)), "max": float(np.max(v))} if v.size else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "vocadito"))
    ap.add_argument("--out", default=str(ROOT / "results" / "vocadito"))
    ap.add_argument("--example-track", type=int, default=None,
                    help="track for the analysis plot (default: the one whose Kalman reference moves most)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pp, sp, kp = PyinParams(), SegmentParams(), KalmanParams()
    save_run_info(out, {"dataset": "vocadito", "root": args.root, "pyin": asdict(pp),
                        "segmentation": asdict(sp), "kalman": asdict(kp),
                        "onset_tolerance_s": ONSET_TOL, "pitch_tolerance_cents": PITCH_TOL_CENTS,
                        "offset_ratio": 0.2})

    tracks = load_vocadito(args.root)
    rows, pooled_dev, cache = [], {m: [] for m in ("standard", "global", "kalman")}, {}
    for tr in tracks:
        y, sr = load_audio(tr.audio_path, pp.sr)
        row = {"track": tr.track_id, "singer": tr.meta.get("singer_id", ""),
               "language": tr.meta.get("language", ""), "duration_s": round(len(y) / sr, 2)}
        track = estimate_pyin(y, sr, pp)
        raw = estimate_pyin(y, sr, replace(pp, refine=False))
        for tag, t in (("f0", track), ("f0raw", raw)):
            for k, v in f0_scores(tr.f0_times, tr.f0_hz, t.times, t.f0).items():
                row[f"{tag}_{k}"] = v
        notes = segment_notes(track, sp)
        na = notes_arrays(notes)
        est_iv = np.column_stack([na["onset"], na["offset"]]) if notes else np.zeros((0, 2))
        est_hz = midi_to_hz(na["pitch"]) if notes else np.zeros(0)
        a1 = tr.notes["A1"]
        for k, v in note_scores(a1, est_iv, est_hz).items():
            row[f"ours_vs_A1_{k}"] = v
        if "A2" in tr.notes:
            a2 = tr.notes["A2"]
            for k, v in note_scores(a1, a2.intervals, a2.pitch_hz).items():
                row[f"A2_vs_A1_{k}"] = v
            for k, v in note_scores(a2, est_iv, est_hz).items():
                row[f"ours_vs_A2_{k}"] = v
        a1_midi = hz_to_midi(a1.pitch_hz)
        st_a1, res_a1 = tuning_stats(a1_midi, a1.onset, a1.duration, kp)
        row.update({f"A1_{k}": v for k, v in st_a1.items()})
        if len(notes) >= 2:
            st_us, res_us = tuning_stats(na["pitch"], na["onset"], na["duration"], kp)
            row.update({f"ours_{k}": v for k, v in st_us.items()})
            row.update(decision_consistency(a1, res_a1, est_iv, res_us))
            cache[tr.track_id] = (track, notes, res_us["kalman"])
        for m in pooled_dev:
            pooled_dev[m].append(res_a1[m].deviation)
        rows.append(row)
        print(f"track {tr.track_id:2d}: notes ours {len(notes):3d} / A1 {len(a1):3d}, "
              f"onset+pitch F {row['ours_vs_A1_onset_pitch_f']:.2f} "
              f"(A2: {row.get('A2_vs_A1_onset_pitch_f', np.nan):.2f}), "
              f"f0 median {row['f0_median_abs_cents']:.1f} c", flush=True)

    fields = list({k: None for r in rows for k in r})
    with open(out / "per_track.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    keys = [k for k in fields if k not in ("track", "singer", "language")]
    summary = {"n_tracks": len(rows), "per_track": {k: _agg(rows, k) for k in keys}}
    dev = {m: np.concatenate(v) for m, v in pooled_dev.items()}
    summary["pooled_A1_deviation"] = {m: {"n_notes": int(d.size),
                                          "median_abs_cents": float(np.median(np.abs(d))),
                                          "mean_abs_cents": float(np.mean(np.abs(d))),
                                          "robust_sd_cents": robust_sd(d)}
                                      for m, d in dev.items()}
    dump_json(out / "summary.json", summary)

    med = lambda k: summary["per_track"].get(k, {}).get("median", np.nan)  # noqa: E731
    lines = [f"# vocadito ({len(rows)} tracks) - medians over tracks\n",
             "## 1. f0 vs hand-corrected annotation\n",
             "| | RPA | RCA | voicing recall | voicing false alarm | median abs cents | octave err |",
             "|---|---|---|---|---|---|---|"]
    for tag, name in (("f0", "ours (refined pYIN)"), ("f0raw", "librosa pYIN as is")):
        lines.append(f"| {name} | {med(tag + '_rpa'):.3f} | {med(tag + '_rca'):.3f} | "
                     f"{med(tag + '_voicing_recall'):.3f} | {med(tag + '_voicing_false_alarm'):.3f} | "
                     f"{med(tag + '_median_abs_cents'):.2f} | {med(tag + '_octave_err_frac'):.3f} |")
    lines += ["\n## 2. Notes (onset 50 ms, pitch 50 cents, offset 20 %)\n",
              "| comparison | onset F | onset+pitch F | onset+pitch+offset F | matched pitch, median abs cents |",
              "|---|---|---|---|---|"]
    for tag in ("ours_vs_A1", "ours_vs_A2", "A2_vs_A1"):
        lines.append(f"| {tag.replace('_', ' ')} | {med(tag + '_onset_f'):.3f} | "
                     f"{med(tag + '_onset_pitch_f'):.3f} | {med(tag + '_onset_pitch_offset_f'):.3f} | "
                     f"{med(tag + '_matched_pitch_median_abs_cents'):.1f} |")
    lines += ["\n## 3. Tuning of real singers\n",
              "Typical deviation = median |deviation from the intended note|; singer spread = robust sd "
              "of the deviations around their median (a constant offset does not count).\n",
              "| input | global offset abs | Kalman range | typical dev. A440 | typical dev. global | "
              "typical dev. Kalman | singer spread (global) | A440 vs Kalman disagree | "
              "global vs Kalman disagree |",
              "|---|---|---|---|---|---|---|---|---|"]
    for tag in ("A1", "ours"):
        go = np.median([abs(r[f"{tag}_global_offset_cents"]) for r in rows
                        if f"{tag}_global_offset_cents" in r])
        lines.append(f"| {tag} notes | {go:.1f} c | {med(tag + '_kalman_range_cents'):.1f} c | "
                     f"{med(tag + '_standard_median_abs_dev'):.1f} c | "
                     f"{med(tag + '_global_median_abs_dev'):.1f} c | "
                     f"{med(tag + '_kalman_median_abs_dev'):.1f} c | {med(tag + '_global_robust_sd'):.1f} c | "
                     f"{100 * med(tag + '_disagree_standard_kalman'):.1f} % | "
                     f"{100 * med(tag + '_disagree_global_kalman'):.1f} % |")
    lines += ["\nSame decision from our notes as from A1's notes (onset-matched notes): " +
              ", ".join(f"{m} {100 * med('same_decision_' + m):.1f} %" for m in ("standard", "global", "kalman")),
              "\nPooled over all A1 notes, median |deviation from the intended note|: " +
              ", ".join(f"{m} {v['median_abs_cents']:.1f} c" for m, v in summary["pooled_A1_deviation"].items())]
    (out / "summary.md").write_text("\n".join(lines) + "\n", "utf-8")

    fig_notes(rows, out / "fig_vocadito_notes.pdf")
    fig_deviation(dev, out / "fig_vocadito_deviation.pdf")
    ex = args.example_track
    if ex is None and cache:
        ex = max(cache, key=lambda t: next(r for r in rows if r["track"] == t)["ours_kalman_range_cents"])
    if ex in cache:
        track, notes, res = cache[ex]
        plot_analysis(track, notes, res, out / f"fig_vocadito_{ex}_analysis.pdf",
                      title=f"vocadito {ex}")
    print((out / "summary.md").read_text("utf-8"))


if __name__ == "__main__":
    main()
