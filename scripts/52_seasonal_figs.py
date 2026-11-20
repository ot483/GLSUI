#!/usr/bin/env python3
"""52_seasonal_figs.py — figure + table from seasonal_signal.json (zone x season partial
rho of GLSUI vs night-LST climatology, season-matched controls). Produces:
  figures/fig_seasonal_signal.png  (grouped bars, CI whiskers, by zone)
  results/seasonal_signal_table.md    (markdown table)
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
# Round 3: the manuscript uses hemisphere-aligned (local) seasons, seasonal_signal_hemi.json
# (51_seasonal_signal.py with HEMI=1). CAL=1 draws the calendar-season version as *_calendar.
import os
CAL = os.environ.get("CAL") == "1"
SUF = "_calendar" if CAL else ""
JSON_IN = "seasonal_signal.json" if CAL else "seasonal_signal_hemi.json"
res = json.load(open(f"{BP}/results/{JSON_IN}"))
LAB = ["DJF", "MAM", "JJA", "SON"] if CAL else ["Winter", "Spring", "Summer", "Autumn"]
SEAS = ["DJF", "MAM", "JJA", "SON"]
ZONES = ["subtropical", "tropical", "temperate", "boreal"]
# Okabe-Ito colourblind-safe
COL = {"subtropical": "#0072B2", "tropical": "#E69F00", "temperate": "#009E73", "boreal": "#999999"}

Z = res["zones"]

# ---- figure: grouped bars, x=season, one bar per zone, CI whiskers ----
fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(SEAS)); w = 0.2
for i, z in enumerate(ZONES):
    rhos = [Z[z][s]["rho"] if Z[z].get(s) and Z[z][s]["rho"] is not None else np.nan for s in SEAS]
    cis = [Z[z][s]["ci95"] if Z[z].get(s) and Z[z][s]["ci95"] else [np.nan, np.nan] for s in SEAS]
    lo = [r - c[0] for r, c in zip(rhos, cis)]; hi = [c[1] - r for r, c in zip(rhos, cis)]
    ax.bar(x + (i - 1.5) * w, rhos, w, label=z, color=COL[z],
           yerr=[np.abs(lo), np.abs(hi)], capsize=2, error_kw={"lw": 0.8})
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(LAB)
ax.set_ylabel("partial ρ (GLSUI vs night-LST)")
ax.set_xlabel("calendar season" if CAL else "local season")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{BP}/figures/fig_seasonal_signal{SUF}.png", dpi=300, bbox_inches="tight")
print("WROTE fig_seasonal_signal.png")

# ---- markdown table ----
lines = ["| Climate zone | " + " | ".join(LAB) + " |", "|---|---|---|---|---|"]
def cell(e):
    if not e or e["rho"] is None:
        return "—"
    ci = e.get("ci95")
    star = " *" if ci and (ci[0] > 0 or ci[1] < 0) else ""
    return f"{e['rho']:+.2f}{star}" + (f" [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "")
for z in ZONES:
    lines.append(f"| {z} | " + " | ".join(cell(Z[z].get(s)) for s in SEAS) + " |")
lines += ["", "\\* CI excludes zero. Partial Spearman ρ between GLSUI (1 km) and the per-season "
          "water-pixel night-LST climatology (2010–2024), controlling season-matched ERA5 "
          "(air temp, precipitation, solar, wind u/v, dewpoint) + log area, depth, elevation, "
          "reservoir; 1° spatial-block bootstrap 95% CI.",
          f"n per (zone,season) ≈ " + ", ".join(
              f"{z}: {Z[z]['DJF']['n']:,}" for z in ZONES if Z[z].get('DJF'))]
open(f"{BP}/results/seasonal_signal_table{SUF}.md", "w").write("\n".join(lines))
print("WROTE seasonal_signal_table.md")
print("\n".join(lines))
