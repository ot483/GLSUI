#!/usr/bin/env python3
"""60_fig1_supp_fig1_dataset_stats.py: dataset overview.
  Fig. 1             global map of the GLSUI (1 km ring)          -> figures/fig1_global_map_5ring.png
  Suppl. Fig. 1      inter-indicator Spearman agreement (1 km)    -> figures/fig3_heatmap_5ring.png
  Results text       continental mean (SD) and median GLSUI (1 km) and the inter-indicator rho
                                                                  -> results/dataset_summary_stats.json
The plotting code is taken unchanged from the notebook that produced the published figures."""
import json
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parents[1]
D, RES, FIGDIR = PROJ / "data", PROJ / "results", PROJ / "figures"
RES.mkdir(exist_ok=True); FIGDIR.mkdir(exist_ok=True)
snap = pd.read_csv(D / "glsui_5ring_snapshot.csv")
att = pd.read_csv(D / "lake_attributes.csv")[["Hylak_id", "lat", "lon", "Continent"]]
s1k = snap[snap.buffer_m == 1000]

# ---- Fig. 1: global map ----
m = s1k[["Hylak_id", "glsui"]].merge(att[["Hylak_id", "lat", "lon"]], on="Hylak_id").dropna()
m = m.sort_values("glsui")  # draw urban lakes on top
fig, ax = plt.subplots(figsize=(11, 5.2))
sc = ax.scatter(m.lon, m.lat, c=m.glsui, s=2, cmap="cividis", vmin=0, vmax=m.glsui.quantile(0.99), linewidths=0)
ax.set_xlim(-180, 180); ax.set_ylim(-60, 80); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
ax.set_title("Global Lake Shoreline Urbanization Index (1 km ring)")
fig.colorbar(sc, ax=ax, shrink=0.7, label="GLSUI (structural composite)")
fig.tight_layout(); fig.savefig(FIGDIR / "fig1_global_map_5ring.png", dpi=200); plt.close(fig)

# ---- Suppl. Fig. 1: inter-indicator agreement ----
s1 = s1k[["esri_built_fraction", "built_up_fraction", "pop_density_per_km2"]].dropna()
s1.columns = ["ESRI built", "GHS-BUILT", "GHS-POP"]
corr = s1.corr(method="spearman")
fig, ax = plt.subplots(figsize=(4, 3.4)); im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(3)); ax.set_xticklabels(corr.columns, rotation=25, ha="right")
ax.set_yticks(range(3)); ax.set_yticklabels(corr.index)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="k")
fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ"); ax.set_title("Inter-indicator agreement"); fig.tight_layout()
fig.savefig(FIGDIR / "fig3_heatmap_5ring.png", dpi=200); plt.close(fig)

# ---- numbers quoted in the Results ----
c = s1k[["Hylak_id", "glsui"]].merge(att[["Hylak_id", "Continent"]], on="Hylak_id")
cont = c.groupby("Continent").glsui.agg(["count", "mean", "std", "median"]).round(4)
out = {"n_lakes_mapped": int(len(m)), "n_lakes_indicator_corr": int(len(s1)),
       "spearman_inter_indicator_1km": corr.round(4).to_dict(),
       "continental_glsui_1km": cont.to_dict(orient="index")}
(RES / "dataset_summary_stats.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
