#!/usr/bin/env python3
"""
54_fig4_longitudinal_celsius.py: manuscript Fig. 4 (within-lake long difference by zone; drought split),
redrawn with temperature units in °C (round 3, 2026-11-16). Code, data and style are copied
unchanged from the Fig 6 block of 41_figs_5ring.py; only the axis labels and the output name differ.
Output: figures/fig4_longitudinal_5ring_celsius.png
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
A = PROJ / "results"
FIG = PROJ / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, GREY, RED, ORANGE = "#0072B2", "#999999", "#D55E00", "#E69F00"
RINGS = [300, 600, 1000, 5000, 10000]
RING_LAB = ["0-300", "300-600", "600-1000", "1-5k", "5-10k"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200})
ld = pd.read_csv(A / "longdiff_5ring_2017_2024.csv")
def errbar(ax, x, y, lo, hi, color, ms=5):
    ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)],
                fmt="o", color=color, ecolor=color, capsize=3, ms=ms, lw=1.4)

zones = ["tropical", "subtropical", "temperate", "boreal"]
# ---- Fig 6 longitudinal ----
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
la = ld[ld.subset == "all"].set_index("zone").reindex(zones)
cols = [BLUE if z in ("subtropical", "tropical") else GREY for z in zones]
for i, z in enumerate(zones):
    errbar(ax[0], [i], [la.loc[z, "beta_K_per_0.10built"]], [la.loc[z, "ci_lo"]], [la.loc[z, "ci_hi"]], cols[i])
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(zones, rotation=25, ha="right")
ax[0].set_ylabel("Δ°C per +0.10 built-up (long-diff)")
ax[0].text(0.02, 0.98, "a  within-lake, by zone", transform=ax[0].transAxes, va="top", fontsize=8)
# drought split subtropical + temperate
dr = ld[ld.subset.isin(["drying", "wetting"])]
groups = [("subtropical", BLUE), ("temperate", RED)]
xpos = 0; xt = []; xl = []
for z, c in groups:
    for sub in ["drying", "wetting"]:
        r = dr[(dr.zone == z) & (dr.subset == sub)]
        if len(r):
            r = r.iloc[0]
            errbar(ax[1], [xpos], [r["beta_K_per_0.10built"]], [r["ci_lo"]], [r["ci_hi"]], c)
            xt.append(xpos); xl.append(f"{z[:4]}\n{sub}")
        xpos += 1
    xpos += 0.5
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xticks(xt); ax[1].set_xticklabels(xl, fontsize=7)
ax[1].set_ylabel("Δ°C per +0.10 built-up")
ax[1].text(0.02, 0.98, "b  drought split", transform=ax[1].transAxes, va="top", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig4_longitudinal_5ring_celsius.png"); plt.close(fig)
