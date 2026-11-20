#!/usr/bin/env python3
"""
41_figs_5ring.py — regenerate the manuscript figures from the POLYGON-ACCURATE
5-ring result files. Clean minimal style (colourblind-safe, no titles, CIs shown).
Outputs to figures/*_5ring.png (new names; old figs preserved).

Fig 4 (fig4_headline_5ring):   a) zone x day/night partial-r @1km; b) scale-dependence
                               (subtropical-night rho vs ring); c) size classes.
Fig 5 (fig5_mechanism_5ring):  depth interaction + Q5-Q1 effect (K).
Fig 6 (fig6_longitudinal_5ring): long-diff by zone; drought split.
ED3  (fig_distance_decay_5ring): subtropical-night rho across rings (all zones, night).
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

dd = pd.read_csv(A / "distance_decay_composite_2010_2024.csv")
ld = pd.read_csv(A / "longdiff_5ring_2017_2024.csv")
rob = json.loads((A / "robustness_5ring.json").read_text())


def errbar(ax, x, y, lo, hi, color, ms=5):
    ax.errorbar(x, y, yerr=[np.array(y) - np.array(lo), np.array(hi) - np.array(y)],
                fmt="o", color=color, ecolor=color, capsize=3, ms=ms, lw=1.4)


# ---- Fig 4 ----
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
# a) zone x day/night @1km
d1 = dd[(dd.buffer_m == 1000) & (dd.zone != "all")]
zones = ["tropical", "subtropical", "temperate", "boreal"]
xs = np.arange(len(zones))
for j, meas in enumerate(["day", "night"]):
    sub = d1[d1.measure == meas].set_index("zone").reindex(zones)
    off = (j - 0.5) * 0.18
    col = ORANGE if meas == "day" else BLUE
    errbar(ax[0], xs + off, sub.partial_r.values, sub.ci_lo.values, sub.ci_hi.values, col)
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xticks(xs); ax[0].set_xticklabels(zones, rotation=25, ha="right")
ax[0].set_ylabel("partial ρ (GLSUI vs LST)"); ax[0].set_title("")
ax[0].text(0.02, 0.98, "a  night (blue) / day (orange)", transform=ax[0].transAxes, va="top", fontsize=8)
# b) scale dependence subtropical-night
sn = dd[(dd.zone == "subtropical") & (dd.measure == "night")].set_index("buffer_m").reindex(RINGS)
errbar(ax[1], np.arange(5), sn.partial_r.values, sn.ci_lo.values, sn.ci_hi.values, BLUE)
ax[1].plot(np.arange(5), sn.partial_r.values, color=BLUE, lw=1)
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(RING_LAB, rotation=25, ha="right")
ax[1].set_xlabel("ring distance from shore (m)"); ax[1].set_ylabel("subtropical-night partial ρ")
ax[1].text(0.02, 0.98, "b  scale-dependence", transform=ax[1].transAxes, va="top", fontsize=8)
# c) size classes
ss = rob["size_stratified"]
labs = list(ss.keys())
errbar(ax[2], np.arange(len(labs)), [ss[k]["partial_r"] for k in labs],
       [ss[k]["ci"][0] for k in labs], [ss[k]["ci"][1] for k in labs], BLUE)
ax[2].axhline(0, color="k", lw=0.6)
ax[2].set_xticks(range(len(labs))); ax[2].set_xticklabels(labs, rotation=25, ha="right")
ax[2].set_xlabel("lake area (km²)"); ax[2].set_ylabel("subtropical-night partial ρ")
ax[2].text(0.02, 0.98, "c  size classes", transform=ax[2].transAxes, va="top", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig4_headline_5ring.png"); plt.close(fig)

# ---- Fig 5 mechanism ----
fig, ax = plt.subplots(1, 2, figsize=(7, 3.3))
di = rob["depth_interaction_K"]
errbar(ax[0], [0], [di["beta"]], [di["ci"][0]], [di["ci"][1]], BLUE)
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlim(-0.6, 0.6); ax[0].set_xticks([0]); ax[0].set_xticklabels(["depth"])
ax[0].set_ylabel("GLSUI × depth interaction (K/SD/SD)")
ax[0].text(0.02, 0.02, "a  thermal-inertia interaction", transform=ax[0].transAxes, fontsize=8)
q = rob["q5q1_effect_K"]
ax[1].bar([0], [q["delta_K"]], width=0.5, color=BLUE)
ax[1].errorbar([0], [q["delta_K"]], yerr=[[q["delta_K"] - q["ci"][0]], [q["ci"][1] - q["delta_K"]]],
               fmt="none", ecolor="k", capsize=4)
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlim(-0.6, 0.6); ax[1].set_xticks([0]); ax[1].set_xticklabels(["Q5−Q1"])
ax[1].set_ylabel("climate-adjusted night ΔLST (K)")
ax[1].text(0.02, 0.98, "b  physical effect size", transform=ax[1].transAxes, va="top", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig5_mechanism_5ring.png"); plt.close(fig)

# ---- Fig 6 longitudinal ----
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
la = ld[ld.subset == "all"].set_index("zone").reindex(zones)
cols = [BLUE if z in ("subtropical", "tropical") else GREY for z in zones]
for i, z in enumerate(zones):
    errbar(ax[0], [i], [la.loc[z, "beta_K_per_0.10built"]], [la.loc[z, "ci_lo"]], [la.loc[z, "ci_hi"]], cols[i])
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(zones, rotation=25, ha="right")
ax[0].set_ylabel("ΔK per +0.10 built-up (long-diff)")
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
ax[1].set_ylabel("ΔK per +0.10 built-up")
ax[1].text(0.02, 0.98, "b  drought split", transform=ax[1].transAxes, va="top", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig6_longitudinal_5ring.png"); plt.close(fig)

# ---- ED Fig 3 distance decay (all zones, night) ----
fig, ax = plt.subplots(figsize=(5, 3.6))
for z, c in [("subtropical", BLUE), ("tropical", ORANGE), ("temperate", GREY), ("boreal", "#000000")]:
    s = dd[(dd.zone == z) & (dd.measure == "night")].set_index("buffer_m").reindex(RINGS)
    ax.plot(np.arange(5), s.partial_r.values, "-o", color=c, ms=4, label=z, lw=1.2)
    ax.fill_between(np.arange(5), s.ci_lo.values, s.ci_hi.values, color=c, alpha=0.12)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(RING_LAB, rotation=25, ha="right")
ax.set_xlabel("ring distance from shore (m)"); ax.set_ylabel("nighttime partial ρ")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_distance_decay_5ring.png"); plt.close(fig)

print("FIGS_5RING_DONE:", [p.name for p in FIG.glob("*_5ring.png")])
