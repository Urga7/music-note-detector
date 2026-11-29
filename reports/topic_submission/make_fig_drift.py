"""Figure 1 for the topic proposal: note offsets from the nearest A440 semitone
in pyin/testdata/bob_02.wav (notes = pYIN plugin's expected regression output)."""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

notes_csv, out = sys.argv[1], sys.argv[2]
rows = [r for r in csv.reader(open(notes_csv)) if len(r) >= 3]
onset = np.array([float(r[0]) for r in rows])
dur = np.array([float(r[1]) for r in rows])
hz = np.array([float(r[2]) for r in rows])
midi = 69 + 12 * np.log2(hz / 440.0)
cents = 100 * (midi - np.round(midi))
t = onset + dur / 2

# running mean over 15 notes (centered, shrinking at the edges)
w = 15
rm = np.array([cents[max(0, i - w // 2): i + w // 2 + 1].mean() for i in range(len(cents))])

print(f"notes={len(cents)}  |c|>35: {(abs(cents) > 35).sum()}  "
      f"running mean range: {rm.min():.1f} .. {rm.max():.1f}")

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
fig, ax = plt.subplots(figsize=(3.45, 1.85))
ax.axhspan(35, 55, color="#e7e6e2", lw=0)
ax.axhspan(-55, -35, color="#e7e6e2", lw=0)
for y in (-50, 50):
    ax.axhline(y, color="#8a8984", lw=0.6, ls=(0, (3, 2)))
ax.axhline(0, color="#c9c8c3", lw=0.5)
ax.scatter(t, cents, s=9, color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.4,
           zorder=3, label="nota")
ax.plot(t, rm, color="#eb6834", lw=1.6, zorder=4, label="drseče povprečje (15 not)")
ax.set_xlim(0, 56)
ax.set_ylim(-55, 55)
ax.set_yticks([-50, -25, 0, 25, 50])
ax.set_xlabel("čas [s]", labelpad=1)
ax.set_ylabel("odmik [cent]", labelpad=1)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=2.5, pad=1.5)
leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7,
                frameon=False, handlelength=1.4, borderpad=0.1, columnspacing=1.2)
fig.tight_layout(pad=0.2)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
