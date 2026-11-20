#!/usr/bin/env python3
"""53_trend_fig.py — figure for the warming-rate trend analysis.
Panel b: partial rho(excess warming vs GLSUI) by zone, MODIS 1km night + Landsat 30m day, CIs.
Panel a: mean lake night-warming vs air-warming trend by zone (°C/decade), showing lakes warm
faster than air (positive excess).
Reads results/trend_lake_vs_air_urbanization.json (+ landsat_daytime_tropical.json).
Round 3 (2026-11-16): panels swapped at G. Gal's request, units in °C.
"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
A = json.load(open(f"{BP}/results/trend_lake_vs_air_urbanization.json"))["zones"]
L = json.load(open(f"{BP}/results/trend_landsat_daytime_tropical.json"))
ZONES = ["tropical", "subtropical", "temperate", "boreal"]
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#999999"

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

# panel a: partial rho by zone, MODIS night vs Landsat day
x = np.arange(len(ZONES)); w = 0.38
mod = [A[z]["partial_rho_excess_vs_GLSUI"] for z in ZONES]
mod_ci = [A[z]["GLSUI_ci95"] for z in ZONES]
mlo = [m - c[0] for m, c in zip(mod, mod_ci)]; mhi = [c[1] - m for m, c in zip(mod, mod_ci)]
ax[1].bar(x - w/2, mod, w, label="MODIS 1 km night", color=BLUE,
          yerr=[np.abs(mlo), np.abs(mhi)], capsize=3, error_kw={"lw": 0.8})
lan = [L.get(z, {}).get("partial_rho_excess_vs_GLSUI") for z in ZONES]
lan_ci = [L.get(z, {}).get("ci95") for z in ZONES]
lval = [v if v is not None else np.nan for v in lan]
llo = [(v - c[0]) if (c and v is not None) else np.nan for v, c in zip(lval, lan_ci)]
lhi = [(c[1] - v) if (c and v is not None) else np.nan for v, c in zip(lval, lan_ci)]
ax[1].bar(x + w/2, lval, w, label="Landsat 30 m day", color=ORANGE,
          yerr=[np.abs(llo), np.abs(lhi)], capsize=3, error_kw={"lw": 0.8})
ax[1].axhline(0, color="#444", lw=0.8)
ax[1].set_xticks(x); ax[1].set_xticklabels(ZONES, rotation=20)
ax[1].set_ylabel("partial ρ (excess warming vs GLSUI)")
ax[1].set_title("b  urbanization–warming-rate association", loc="left", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
ax[1].spines["top"].set_visible(False); ax[1].spines["right"].set_visible(False)

# panel b: lake vs air warming rate (K/decade)
lake = [A[z]["mean_trend_LST_K_per_yr"] * 10 for z in ZONES]
air = [A[z]["mean_trend_Tair_K_per_yr"] * 10 for z in ZONES]
ax[0].bar(x - w/2, lake, w, label="lake night surface", color=BLUE)
ax[0].bar(x + w/2, air, w, label="air (ERA5)", color=GREY)
ax[0].set_xticks(x); ax[0].set_xticklabels(ZONES, rotation=20)
ax[0].set_ylabel("warming rate (°C decade⁻¹)")
ax[0].set_title("a  lake vs air warming rate", loc="left", fontsize=10)
ax[0].legend(frameon=False, fontsize=8)
ax[0].spines["top"].set_visible(False); ax[0].spines["right"].set_visible(False)

fig.tight_layout()
fig.savefig(f"{BP}/figures/fig_trend_warming_rate.png", dpi=300, bbox_inches="tight")
print("WROTE fig_trend_warming_rate.png")
print("MODIS night rho:", {z: A[z]["partial_rho_excess_vs_GLSUI"] for z in ZONES})
print("Landsat day rho:", {z: L.get(z, {}).get("partial_rho_excess_vs_GLSUI") for z in ZONES})
