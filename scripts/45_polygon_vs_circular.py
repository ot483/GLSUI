#!/usr/bin/env python3
"""45_polygon_vs_circular.py — quantify the polygon-accurate vs circular-centroid
extraction divergence for the ESSD data paper (technical validation of the extraction
method + justification of the polygon-accurate innovation).

Compares, per lake, the 0-1 km near-shore zone computed two ways for GHS-BUILT-S (epoch 2020):
  f_circ : circular-centroid band [R_eq, R_eq+1km]  (deposited as circular_ghs_built_1km_2020.csv.gz)
  f_poly : polygon-accurate cumulative 0-1km = union of the 300/600/1000 m true-shoreline annuli
and relates the divergence to shoreline irregularity (HydroLAKES Shore_dev) and lake area.
Also reports the pure-geometry near-shore-zone AREA mis-sizing (independent of built-up values).
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BP  = str(__import__("pathlib").Path(__file__).resolve().parents[1])
OUT = f"{BP}/results"
FIG = f"{BP}/figures"
EPOCH = 2020

# ---- polygon GHS-BUILT (concat shards), epoch 2020 -------------------------------
poly = pd.read_csv(f"{BP}/data/ghs_built_5ring.csv.gz")   # deposited concatenation of the GHS-BUILT-S ring shards
poly = poly[poly.epoch == EPOCH].copy()

# ---- polygon ring areas (attribute table only, no geometry) ----------------------
areas = pd.read_csv(f"{BP}/data/ring_areas_5ring.csv.gz")   # ring areas from the ring geometries
poly = poly.merge(areas[["Hylak_id", "buffer_m", "buffer_area_km2"]],
                  on=["Hylak_id", "buffer_m"], how="left")

# cumulative polygon 0-1 km
sub = poly[poly.buffer_m.isin([300, 600, 1000])]
g = sub.groupby("Hylak_id").agg(built_m2=("built_up_area_m2", "sum"),
                                poly_area_km2=("buffer_area_km2", "sum")).reset_index()
g["f_poly"] = g.built_m2 / (g.poly_area_km2 * 1e6)

# ---- circular band [R_eq, R_eq+1km] ---------------------------------------------
circ = pd.read_csv(f"{BP}/data/circular_ghs_built_1km_2020.csv.gz")   # circular-centroid 0-1 km band, GHS-BUILT-S 2020

m = g.merge(circ, on="Hylak_id", how="inner")

# ---- lake attributes (Shore_dev, area) ------------------------------------------
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[["Hylak_id", "Lake_area", "Shore_dev"]]
m = m.merge(att, on="Hylak_id", how="left")
m = m.dropna(subset=["f_poly", "f_circ", "Shore_dev", "Lake_area"])

# ---- pure-geometry near-shore-zone area mis-sizing --------------------------------
# circular band area (km^2) = pi*((R_eq+1)^2 - R_eq^2), R_eq = sqrt(A/pi) km
Req = np.sqrt(m.Lake_area / np.pi)
m["circ_area_km2"] = np.pi * ((Req + 1.0) ** 2 - Req ** 2)
m["area_ratio"] = m.poly_area_km2 / m.circ_area_km2     # >1 => circular under-sizes near-shore zone

# ---- divergence metrics ----------------------------------------------------------
n = len(m)
r_p, _ = pearsonr(m.f_circ, m.f_poly)
rho, _ = spearmanr(m.f_circ, m.f_poly)
signed = m.f_poly - m.f_circ
abs_div = signed.abs()
built = m[m.f_poly > 1e-3].copy()                        # lakes with real near-shore built-up
built["rel_div"] = (built.f_poly - built.f_circ).abs() / built.f_poly

def q_table(df, col, by, label):
    df = df.copy()
    df["_q"] = pd.qcut(df[by], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    return df.groupby("_q").agg(n=(col, "size"), median=(col, "median"),
                                mean=(col, "mean")).reset_index().assign(metric=label, by=by)

summary = {
    "epoch": EPOCH, "indicator": "GHS-BUILT-S", "zone": "0-1km near-shore",
    "n_lakes": int(n),
    "pearson_fcirc_fpoly": round(float(r_p), 4),
    "spearman_fcirc_fpoly": round(float(rho), 4),
    "median_signed_diff_fpoly_minus_fcirc": float(np.median(signed)),
    "median_abs_diff": float(np.median(abs_div)),
    "median_area_ratio_poly_over_circ": float(np.median(m.area_ratio)),
    "area_ratio_by_shoredev_quartile": {
        str(k): round(float(v), 3) for k, v in
        m.groupby(pd.qcut(m.Shore_dev, 4, duplicates="drop"))["area_ratio"].median().items()},
    "n_built_lakes": int(len(built)),
    "median_rel_div_built": float(built.rel_div.median()),
    "median_rel_div_by_shoredev_quartile": {
        str(k): round(float(v), 3) for k, v in
        built.groupby(pd.qcut(built.Shore_dev, 4, duplicates="drop"))["rel_div"].median().items()},
}
with open(f"{OUT}/polygon_vs_circular_ghsbuilt_2020.json", "w") as fh:
    json.dump(summary, fh, indent=2)
m.to_csv(f"{OUT}/polygon_vs_circular_ghsbuilt_2020.csv", index=False)
print(json.dumps(summary, indent=2))

# ---- figure (3 panels) -----------------------------------------------------------
BLUE, GREY = "#0072B2", "#999999"
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.0))

# (a) f_circ vs f_poly, hexbin + 1:1
mx = float(np.percentile(np.concatenate([m.f_circ, m.f_poly]), 99.5)) or 0.01
hb = ax[0].hexbin(m.f_circ, m.f_poly, gridsize=45, bins="log",
                  extent=(0, mx, 0, mx), cmap="Blues", mincnt=1)
ax[0].plot([0, mx], [0, mx], color=GREY, lw=1, ls="--")
ax[0].set_xlim(0, mx); ax[0].set_ylim(0, mx)
ax[0].set_xlabel("circular-centroid built-up fraction (0-1 km)")
ax[0].set_ylabel("polygon-accurate built-up fraction (0-1 km)")
ax[0].set_title(f"a  per-lake agreement (n={n:,})", loc="left", fontsize=10)

# (b) near-shore zone area ratio vs Shore_dev quartile  (pure geometry)
qb = q_table(m, "area_ratio", "Shore_dev", "area_ratio")
ax[1].bar(qb["_q"].astype(str), qb["median"], color=BLUE)
ax[1].axhline(1.0, color=GREY, lw=1, ls="--")
ax[1].set_xlabel("shoreline irregularity (Shore_dev quartile)")
ax[1].set_ylabel("near-shore zone area\n(polygon / circular)")
ax[1].set_title("b  circular mis-sizes the near-shore zone", loc="left", fontsize=10)

# (c) relative built-up divergence vs Shore_dev quartile
qc = q_table(built, "rel_div", "Shore_dev", "rel_div")
ax[2].bar(qc["_q"].astype(str), qc["median"], color=BLUE)
ax[2].set_xlabel("shoreline irregularity (Shore_dev quartile)")
ax[2].set_ylabel("relative built-up divergence\n|poly-circ| / poly")
ax[2].set_title(f"c  divergence grows with irregularity (n={len(built):,})", loc="left", fontsize=10)

for a in ax:
    a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_polygon_vs_circular.png", dpi=300, bbox_inches="tight")
print("WROTE", f"{FIG}/fig_polygon_vs_circular.png")
