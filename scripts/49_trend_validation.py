#!/usr/bin/env python3
"""49_trend_validation.py — validate the TROPICAL excess-warming vs urbanization signal
(partial rho = +0.30 at baseline) against (A) water-pixel contamination and (B) MODIS
sampling drift.

(A) PURITY: recompute per-lake night-LST trend using only lake-years with water_frac_used
    >= {0.5, 0.7, 0.8}; a real water signal should PERSIST/STRENGTHEN with purer water,
    warm-land contamination should COLLAPSE toward zero.
(B) SAMPLING STABILITY: (i) is trend_LST correlated with the per-lake trend in observation
    count / water fraction? (ii) does the tropical partial rho survive adding those sampling
    trends as controls? (iii) does it survive requiring a minimum obs count per lake-year?
"""
import numpy as np, pandas as pd, json
from scipy.stats import rankdata

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
OUT = f"{BP}/results"
MINYR = 8

def slopes(df, ycol, key="Hylak_id", x="year"):
    d = df[[key, x, ycol]].dropna()
    n = d.groupby(key)[x].transform("size")
    d = d[n >= MINYR]
    xm = d.groupby(key)[x].transform("mean"); ym = d.groupby(key)[ycol].transform("mean")
    num = ((d[x] - xm) * (d[ycol] - ym)).groupby(d[key]).sum()
    den = ((d[x] - xm) ** 2).groupby(d[key]).sum()
    return (num / den).replace([np.inf, -np.inf], np.nan).dropna().rename(ycol + "_sl")

def partial_spearman(s, y, x, controls):
    s = s[[y, x] + controls].dropna()
    if len(s) < 50:
        return np.nan, 0
    R = {c: rankdata(s[c]) for c in [y, x] + controls}
    C = np.column_stack([R[c] for c in controls] + [np.ones(len(s))])
    res = lambda v: R[v] - C @ np.linalg.lstsq(C, R[v], rcond=None)[0]
    return float(np.corrcoef(res(y), res(x))[0, 1]), len(s)

def block_ci(s, y, x, controls, nboot=400):
    s = s.copy()
    s["blk"] = np.floor(s.lat).astype(int).astype(str) + "_" + np.floor(s.lon).astype(int).astype(str)
    blocks = s.blk.unique(); groups = {b: s.index[s.blk == b].to_numpy() for b in blocks}
    rng = np.random.RandomState(42); est = []
    for _ in range(nboot):
        idx = np.concatenate([groups[b] for b in rng.choice(blocks, len(blocks), replace=True)])
        r, _ = partial_spearman(s.loc[idx], y, x, controls)
        if not np.isnan(r):
            est.append(r)
    return [round(float(np.nanpercentile(est, 2.5)), 4), round(float(np.nanpercentile(est, 97.5)), 4)]

# ---- load ----
lst = pd.read_csv(f"{BP}/data/lst_lake_annual_wateronly.csv.gz",
                  usecols=["Hylak_id", "year", "lst_night_mean_K", "lst_night_count",
                           "water_frac_used", "used_low_water_fallback"])
lst = lst[(lst.year >= 2010) & (lst.year <= 2024)]
era = pd.read_csv(f"{BP}/data/era5_lake_annual.csv.gz",
                  usecols=["Hylak_id", "year", "value_mean_air_temp_K"])
era = era[(era.year >= 2010) & (era.year <= 2024)]
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[
    ["Hylak_id", "Lake_area", "Depth_avg", "lat", "lon"]]
snap = pd.read_csv(f"{BP}/data/glsui_5ring_snapshot.csv",
                   usecols=["Hylak_id", "buffer_m", "glsui"])
glsui1k = snap[snap.buffer_m == 1000][["Hylak_id", "glsui"]]

def make_trends(lst_rows):
    m = lst_rows[["Hylak_id", "year", "lst_night_mean_K"]].merge(era, on=["Hylak_id", "year"]).dropna()
    sL, sA = slopes(m, "lst_night_mean_K"), slopes(m, "value_mean_air_temp_K")
    t = pd.concat([sL, sA], axis=1).dropna()
    t.columns = ["trend_LST", "trend_Tair"]; t["excess"] = t.trend_LST - t.trend_Tair
    t = t.reset_index().merge(att, on="Hylak_id").merge(glsui1k, on="Hylak_id")
    t = t.dropna(subset=["excess", "glsui", "Lake_area", "Depth_avg", "lat"])
    al = t.lat.abs()
    t["zone"] = np.select([al < 23.5, (al >= 23.5) & (al < 40), (al >= 40) & (al < 60), al >= 60],
                          ["tropical", "subtropical", "temperate", "boreal"], default="other")
    t["logarea"] = np.log10(t.Lake_area)
    return t

results = {"baseline_note": "tropical partial rho was +0.30 at water_frac_used>=0.5"}

# ===== (A) PURITY =====
results["purity"] = {}
for thr in [0.5, 0.7, 0.8]:
    rows = lst[(lst.lst_night_mean_K.notna()) & (lst.water_frac_used >= thr)]
    t = make_trends(rows)
    entry = {}
    for z in ["tropical", "subtropical"]:
        s = t[t.zone == z]
        r, n = partial_spearman(s, "excess", "glsui", ["logarea", "Depth_avg"])
        entry[z] = {"rho": round(r, 4), "n": n, "ci95": block_ci(s, "excess", "glsui", ["logarea", "Depth_avg"]) if n > 50 else None}
    results["purity"][f"wfrac>={thr}"] = entry
    print("purity", thr, entry)

# ===== (B) SAMPLING STABILITY =====
# per-lake trends in obs count and water fraction
sObs = slopes(lst[lst.lst_night_count.notna()], "lst_night_count").rename("trend_obscount")
sWF = slopes(lst[lst.water_frac_used.notna()], "water_frac_used").rename("trend_wfrac")
base = make_trends(lst[lst.lst_night_mean_K.notna()]).merge(
    sObs, on="Hylak_id", how="left").merge(sWF, on="Hylak_id", how="left")

samp = {}
# (i) does trend_LST correlate with sampling trends, by zone?
for z in ["tropical", "subtropical", "temperate", "boreal"]:
    s = base[base.zone == z]
    samp[z] = {
        "corr_trendLST_vs_trend_obscount": round(float(s[["trend_LST", "trend_obscount"]].dropna().corr().iloc[0, 1]), 3),
        "corr_trendLST_vs_trend_wfrac": round(float(s[["trend_LST", "trend_wfrac"]].dropna().corr().iloc[0, 1]), 3),
    }
# (ii) tropical partial rho ADDING sampling-trend controls
trop = base[base.zone == "tropical"]
r_ctrl, n_ctrl = partial_spearman(trop, "excess", "glsui", ["logarea", "Depth_avg", "trend_obscount", "trend_wfrac"])
samp["tropical_rho_with_sampling_controls"] = {"rho": round(r_ctrl, 4), "n": n_ctrl,
    "ci95": block_ci(trop.dropna(subset=["trend_obscount", "trend_wfrac"]), "excess", "glsui",
                     ["logarea", "Depth_avg", "trend_obscount", "trend_wfrac"])}
# (iii) require lst_night_count >= median per lake-year, redo tropical
med = lst.lst_night_count.median()
rows_hi = lst[(lst.lst_night_mean_K.notna()) & (lst.lst_night_count >= med)]
t_hi = make_trends(rows_hi)
s = t_hi[t_hi.zone == "tropical"]
r_hi, n_hi = partial_spearman(s, "excess", "glsui", ["logarea", "Depth_avg"])
samp["tropical_rho_mincount"] = {"min_night_count": float(med), "rho": round(r_hi, 4), "n": n_hi,
                                 "ci95": block_ci(s, "excess", "glsui", ["logarea", "Depth_avg"]) if n_hi > 50 else None}
results["sampling"] = samp

with open(f"{OUT}/trend_validation_tropical.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
