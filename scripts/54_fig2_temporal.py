#!/usr/bin/env python3
"""54_fig2_temporal.py — regenerate Figure 2 from CANONICAL polygon-accurate data as a
2-panel figure, using TRUE cumulative 0-1 km built-up ("within 1 km" = union of the 300/600/
1000 m annuli, area-weighted), so the label is honest.
  a: global mean cumulative-0-1km GHS-BUILT-S built-up fraction by 5-year epoch
  b: relative growth 2000->2020 by continent
Prints numbers to reconcile the caption/text. Clean style (no title, integer epochs).
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
g = pd.read_csv(f"{BP}/data/ghs_built_5ring.csv.gz",
                usecols=["Hylak_id", "buffer_m", "epoch", "built_up_area_m2"])
g = g[g.buffer_m.isin([300, 600, 1000])]                      # the three sub-km annuli = 0-1 km
areas = pd.read_csv(f"{BP}/data/ring_areas_5ring.csv.gz")   # ring areas from the ring geometries
g = g.merge(areas, on=["Hylak_id", "buffer_m"], how="left")
# per lake x epoch cumulative 0-1 km built-up fraction
cum = g.groupby(["Hylak_id", "epoch"]).agg(built=("built_up_area_m2", "sum"),
                                           area=("buffer_area_km2", "sum")).reset_index()
cum["frac01"] = cum.built / (cum.area * 1e6)
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[["Hylak_id", "Continent"]]
cum = cum.merge(att, on="Hylak_id", how="left")

glob_s = cum.groupby("epoch").frac01.mean() * 100
print("GLOBAL cumulative 0-1km mean built-up %% by epoch:", glob_s.round(4).to_dict())
print("2000->2020 relative growth: %.1f%%" % (100 * (glob_s[2020] / glob_s[2000] - 1)))
cont = cum.pivot_table(index="Continent", columns="epoch", values="frac01", aggfunc="mean")
grow = (100 * (cont[2020] / cont[2000] - 1)).sort_values(ascending=False)
print("Continental growth 2000->2020 (%):", grow.round(1).to_dict())

BLUE = "#0072B2"
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax[0].plot(glob_s.index, glob_s.values, "-o", color=BLUE, lw=1.6)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("mean built-up fraction within 1 km (%)")
ax[0].set_xticks([2000, 2005, 2010, 2015, 2020])
ax[0].set_title("a  global trend", loc="left", fontsize=10)
ax[0].spines["top"].set_visible(False); ax[0].spines["right"].set_visible(False)
gb = grow.dropna()
ax[1].bar(range(len(gb)), gb.values, color=BLUE)
ax[1].set_xticks(range(len(gb))); ax[1].set_xticklabels(gb.index, rotation=30, ha="right")
ax[1].set_ylabel("relative growth 2000–2020 (%)")
ax[1].set_title("b  by continent", loc="left", fontsize=10)
ax[1].spines["top"].set_visible(False); ax[1].spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{BP}/figures/fig2_temporal_5ring.png", dpi=300, bbox_inches="tight")
print("WROTE fig2_temporal_5ring.png (2-panel, cumulative 0-1km)")
