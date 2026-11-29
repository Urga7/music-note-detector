"""Figures (labels in Slovene, sized for an IEEE two-column paper)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .notes import Note  # noqa: E402
from .pitch import PitchTrack, midi_to_name  # noqa: E402
from .tuning import TuningResult  # noqa: E402

# categorical slots 1-3 (validated all-pairs for CVD), neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, FAINT = "#191919", "#666666", "#e3e3e3", "#b8b8b8"
MODEL_COLOR = {"standard": AQUA, "global": ORANGE, "kalman": BLUE, "kalman_nonrobust": INK2}
MODEL_LABEL = {"standard": "A440", "global": "globalna", "kalman": "Kalman",
               "kalman_nonrobust": "Kalman brez omejitve"}

COL_W, PAGE_W = 3.45, 7.16   # inches


def paper_style() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "legend.fontsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 220,
    })


def _note_steps(notes: list[Note], values: np.ndarray, t_end: float):
    """Step curve: value k holds from onset k to onset k+1."""
    t = np.array([n.onset for n in notes] + [t_end])
    v = np.concatenate([values, values[-1:]])
    return t, v


def plot_analysis(track: PitchTrack, notes: list[Note], res: TuningResult, path,
                  true_tuning: tuple[np.ndarray, np.ndarray] | None = None,
                  title: str | None = None, tol_cents: float = 20.0,
                  ambiguity_cents: float = 10.0, xlim=None) -> None:
    """Common analysis plot: measured pitch, estimated tuning, intended notes, deviations."""
    paper_style()
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(PAGE_W, 4.2), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.1, 1.4], "hspace": 0.12})
    t_end = float(track.times[-1])
    p = np.array([n.pitch for n in notes])
    on = np.array([n.onset for n in notes])
    off = np.array([n.offset for n in notes])
    mid = 0.5 * (on + off)
    amb = res.ambiguous(ambiguity_cents)

    # (a) pitch -------------------------------------------------------------------
    lo, hi = int(np.floor(np.nanmin(p))) - 1, int(np.ceil(np.nanmax(p))) + 1
    ts, rs = _note_steps(notes, res.reference, t_end)
    for m in range(lo, hi + 1):   # semitone grid in the singer's (estimated) tuning
        a1.step(ts, m + rs / 100.0, where="post", color=GRID, lw=0.5, zorder=0)
    a1.scatter(track.times, track.midi, s=1.0, color=FAINT, lw=0, zorder=1,
               label="f0 (pYIN)")
    for k in range(len(notes)):
        tgt = res.intended[k] + res.reference[k] / 100.0
        a1.plot([on[k], off[k]], [tgt, tgt], color=ORANGE, lw=2.2, solid_capstyle="butt",
                zorder=2, label="nameravana nota" if k == 0 else None)
        a1.plot([on[k], off[k]], [p[k], p[k]], color=BLUE, lw=1.4, solid_capstyle="butt",
                zorder=3, label="izmerjena nota" if k == 0 else None)
        if amb[k]:
            a1.plot(mid[k], p[k] + 0.55, marker="v", ms=3.5, color=INK, zorder=4, lw=0,
                    label="dvoumna nota" if not amb[:k].any() else None)
    yt = np.arange(lo, hi + 1)
    a1.set_yticks(yt[::2] if len(yt) > 14 else yt)
    a1.set_yticklabels([midi_to_name(m) for m in a1.get_yticks()])
    a1.set_ylim(lo, hi)
    a1.set_ylabel("višina")
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handlelength=1.6,
              borderpad=0.1, columnspacing=1.2)
    if title:
        a1.set_title(title, loc="right", fontsize=8, color=INK2, pad=2)

    # (b) tuning reference ----------------------------------------------------------
    a2.axhline(0, color=GRID, lw=0.6)
    a2.step(ts, rs, where="post", color=ORANGE if res.model == "global" else BLUE, lw=1.3,
            label=f"ocenjena uglasitev ({res.model})")
    if true_tuning is not None:
        a2.plot(true_tuning[0], true_tuning[1], color=AQUA, lw=1.1, ls=(0, (3, 1.5)),
                label="dejanska uglasitev")
    a2.set_ylabel("uglasitev\n[cent]")
    lo2, hi2 = a2.get_ylim()
    a2.set_ylim(lo2, hi2 + 0.45 * (hi2 - lo2))     # headroom so the legend never covers the curve
    a2.legend(loc="upper left", ncol=2, borderpad=0.1)

    # (c) deviation ------------------------------------------------------------------
    a3.axhspan(-tol_cents, tol_cents, color="#eef4fb", lw=0)
    a3.axhline(0, color=GRID, lw=0.6)
    for y in (-50, 50):
        a3.axhline(y, color=FAINT, lw=0.6, ls=(0, (3, 2)))
    a3.vlines(mid, 0, res.deviation, color=BLUE, lw=0.8)
    a3.scatter(mid, res.deviation, s=10, color=BLUE, edgecolor="white", lw=0.5, zorder=3)
    a3.set_ylim(-55, 55)
    a3.set_yticks([-50, -20, 0, 20, 50])
    a3.set_ylabel("odstopanje\n[cent]")
    a3.set_xlabel("čas [s]")
    if xlim:
        a3.set_xlim(*xlim)
    for ax in (a1, a2, a3):
        ax.tick_params(pad=1.5)
    fig.align_ylabels([a1, a2, a3])
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    if str(path).endswith(".pdf"):
        fig.savefig(str(path)[:-4] + ".png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
