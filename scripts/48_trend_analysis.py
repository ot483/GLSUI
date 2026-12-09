#!/usr/bin/env python3
"""48_trend_analysis.py — long-term lake-warming trends vs air-temperature trends vs
urbanization, by climate zone (2010-2024). Answers: is lake surface-temperature change
correlated with air-temperature change and with urbanization uniformly across regions,
or is the urbanization signal clearer in the subtropics?

Per lake (>=8 common night-LST & air-temp years, 2010-2024):
  trend_LST_night, trend_Tair (OLS K/yr); excess = trend_LST - trend_Tair.
Then by climate zone: (A) OLS trend_LST ~ trend_Tair (slope<1 => lakes warm slower than air);
(B) partial-Spearman of excess-warming vs urbanization (GLSUI 1km; and Δbuilt-up 2017-24),
controlling log-area + mean depth, with 1-degree spatial-block bootstrap 95% CIs.
"""
import numpy as np, pandas as pd, json
from scipy.stats import rankdata

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
OUT = f"{BP}/results"

def per_lake_slope(df, ycol, key="Hylak_id", xcol="year"):
    """Vectorized OLS slope of ycol on xcol within each key group."""
    d = df[[key, xcol, ycol]].dropna()
    n = d.groupby(key)[xcol].transform("size")
    d = d[n >= 8]
    xm = d.groupby(key)[xcol].transform("mean")
    ym = d.groupby(key)[ycol].transform("mean")
    num = ((d[xcol] - xm) * (d[ycol] - ym)).groupby(d[key]).sum()
    den = ((d[xcol] - xm) ** 2).groupby(d[key]).sum()
    slope = (num / den).replace([np.inf, -np.inf], np.nan).dropna()
    return slope.rename(ycol + "_slope")

# ---- load annual series ----
lst = pd.read_csv(f"{BP}/data/lst_lake_annual_wateronly.csv.gz",
                  usecols=["Hylak_id", "year", "lst_night_mean_K", "used_low_water_fallback"])
lst = lst[lst.used_low_water_fallback == 0].drop(columns="used_low_water_fallback")  # clean water pixels only
era = pd.read_csv(f"{BP}/data/era5_lake_annual.csv.gz",
                  usecols=["Hylak_id", "year", "value_mean_air_temp_K"])
# restrict to the LST window and align to common (lake,year)
lst = lst[(lst.year >= 2010) & (lst.year <= 2024)]
era = era[(era.year >= 2010) & (era.year <= 2024)]
m = lst.merge(era, on=["Hylak_id", "year"], how="inner").dropna(
    subset=["lst_night_mean_K", "value_mean_air_temp_K"])

sl_lst = per_lake_slope(m, "lst_night_mean_K")
sl_air = per_lake_slope(m, "value_mean_air_temp_K")
trends = pd.concat([sl_lst, sl_air], axis=1).dropna()
trends.columns = ["trend_LST", "trend_Tair"]
trends["excess"] = trends.trend_LST - trends.trend_Tair
trends = trends.reset_index()

# ---- urbanization + morphometry + location ----
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[
    ["Hylak_id", "Lake_area", "Depth_avg", "lat", "lon"]]
snap = pd.read_csv(f"{BP}/data/glsui_5ring_snapshot.csv",
                   usecols=["Hylak_id", "buffer_m", "glsui"])
glsui1k = snap[snap.buffer_m == 1000][["Hylak_id", "glsui"]]
# built-up change 2017->2024 (ESRI @1km, cumulative 0-1km via the 3 sub-km annuli)
esri = pd.read_csv(f"{BP}/data/esri_built_5ring.csv.gz",
                   usecols=["Hylak_id", "buffer_m", "year", "esri_built_fraction", "esri_built_area_m2"])
sub = esri[esri.buffer_m.isin([300, 600, 1000])]
def cum01(yr):
    s = sub[sub.year == yr].groupby("Hylak_id").esri_built_area_m2.sum()
    return s
# use fraction at 1km ring as a simple built-up proxy change (robust, no area join needed)
e1k = esri[(esri.buffer_m == 1000)][["Hylak_id", "year", "esri_built_fraction"]]
d = (e1k[e1k.year == 2024].set_index("Hylak_id").esri_built_fraction
     - e1k[e1k.year == 2017].set_index("Hylak_id").esri_built_fraction).rename("dbuilt_1724")

df = (trends.merge(att, on="Hylak_id", how="left")
      .merge(glsui1k, on="Hylak_id", how="left")
      .merge(d.reset_index(), on="Hylak_id", how="left"))
df = df.dropna(subset=["trend_LST", "trend_Tair", "lat", "Lake_area", "Depth_avg"])

# ---- climate zone by |lat| (paper bands) ----
al = df.lat.abs()
df["zone"] = np.select(
    [al < 23.5, (al >= 23.5) & (al < 40), (al >= 40) & (al < 60), al >= 60],
    ["tropical", "subtropical", "temperate", "boreal"], default="other")
df["logarea"] = np.log10(df.Lake_area)

def partial_spearman(sub, y, x, controls):
    """Spearman corr of residuals of y and x after OLS on rank-controls."""
    s = sub[[y, x] + controls].dropna()
    if len(s) < 50:
        return np.nan, 0
    R = {c: rankdata(s[c]) for c in [y, x] + controls}
    C = np.column_stack([R[c] for c in controls] + [np.ones(len(s))])
    def resid(v):
        beta, *_ = np.linalg.lstsq(C, R[v], rcond=None)
        return R[v] - C @ beta
    ry, rx = resid(y), resid(x)
    r = np.corrcoef(ry, rx)[0, 1]
    return r, len(s)

def block_boot_ci(sub, y, x, controls, nboot=400):
    sub = sub.copy()
    sub["blk"] = (np.floor(sub.lat).astype(int).astype(str) + "_"
                  + np.floor(sub.lon).astype(int).astype(str))
    blocks = sub.blk.unique()
    groups = {b: sub.index[sub.blk == b].to_numpy() for b in blocks}  # precompute once
    rng = np.random.RandomState(42)
    est = []
    for _ in range(nboot):
        pick = rng.choice(blocks, size=len(blocks), replace=True)
        idx = np.concatenate([groups[b] for b in pick])
        r, n = partial_spearman(sub.loc[idx], y, x, controls)
        if not np.isnan(r):
            est.append(r)
    return (np.nanpercentile(est, 2.5), np.nanpercentile(est, 97.5)) if est else (np.nan, np.nan)

controls = ["logarea", "Depth_avg", "trend_Tair"]
results = {"window": "2010-2024", "n_lakes_total": int(len(df)), "zones": {}}
for z in ["subtropical", "tropical", "temperate", "boreal"]:
    s = df[df.zone == z]
    if len(s) < 50:
        continue
    # (A) lake vs air warming
    a = s[["trend_LST", "trend_Tair"]].dropna()
    A = np.column_stack([a.trend_Tair, np.ones(len(a))])
    slope, intercept = np.linalg.lstsq(A, a.trend_LST, rcond=None)[0]
    r2 = np.corrcoef(a.trend_Tair, a.trend_LST)[0, 1] ** 2
    # (B) excess vs urbanization
    r_glsui, n_g = partial_spearman(s, "excess", "glsui", ["logarea", "Depth_avg"])
    ci_g = block_boot_ci(s, "excess", "glsui", ["logarea", "Depth_avg"])
    r_db, n_d = partial_spearman(s.dropna(subset=["dbuilt_1724"]), "excess", "dbuilt_1724", ["logarea", "Depth_avg"])
    results["zones"][z] = {
        "n": int(len(s)),
        "mean_trend_LST_K_per_yr": round(float(s.trend_LST.mean()), 4),
        "mean_trend_Tair_K_per_yr": round(float(s.trend_Tair.mean()), 4),
        "lake_vs_air_slope": round(float(slope), 3), "lake_vs_air_R2": round(float(r2), 3),
        "excess_mean_K_per_yr": round(float(s.excess.mean()), 4),
        "partial_rho_excess_vs_GLSUI": round(float(r_glsui), 4),
        "GLSUI_ci95": [round(float(ci_g[0]), 4), round(float(ci_g[1]), 4)], "n_GLSUI": int(n_g),
        "partial_rho_excess_vs_dbuilt1724": round(float(r_db), 4) if not np.isnan(r_db) else None,
    }

with open(f"{OUT}/trend_lake_vs_air_urbanization.json", "w") as f:
    json.dump(results, f, indent=2)
df[["Hylak_id", "zone", "trend_LST", "trend_Tair", "excess", "glsui", "dbuilt_1724",
    "Lake_area", "Depth_avg", "lat", "lon"]].to_csv(f"{OUT}/trend_lake_vs_air_urbanization_perlake.csv.gz",
                                                     index=False, compression="gzip")
print(json.dumps(results, indent=2))
