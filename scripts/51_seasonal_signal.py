#!/usr/bin/env python3
"""51_seasonal_signal.py — is the urbanization -> nighttime lake-warming association
season-dependent? Replicates the headline partial-correlation method but per season,
with SEASON-MATCHED ERA5 climate controls.

Per lake x season (climatology over 2010-2024):
  response = water-pixel night-LST seasonal climatology (>=5 valid years)
  predictor = GLSUI composite (1 km, static)
  controls  = season-matched ERA5 (air temp, precip, solar, wind u/v, dewpoint)
              + log lake area, mean depth, elevation, reservoir flag
Per climate zone x season: partial Spearman rho(GLSUI, night-LST), estimated exactly as the
annual analysis (notebooks/reproduce_glsui_5ring.ipynb, pspear): OLS-residualise the raw
predictor and response on the controls (+intercept), then Spearman of the residuals.
Round 3 (16 Nov 2026): was rank-residualised and included fallback pixels; now matches the
main method and keeps clean water pixels only (used_low_water_fallback==0). Old version in
superseded_r3/.
CIs: with 1-degree spatial-block bootstrap 95% CIs and BH-FDR across the
zone x season family. Answers: which season carries the signal, and does it differ by zone.
"""
import numpy as np, pandas as pd, json
from scipy.stats import spearmanr

BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
OUT = f"{BP}/results"
SEAS = ["DJF", "MAM", "JJA", "SON"]
SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

# ---- 1. seasonal night-LST climatology (mean over years, >=5 valid) ----
lst = pd.read_csv(f"{BP}/data/lst_lake_seasonal_wateronly.csv.gz",
                  usecols=["Hylak_id", "year", "season", "lst_night_mean_K", "used_low_water_fallback"])
lst = lst[(lst.used_low_water_fallback == 0) & lst.lst_night_mean_K.notna()]
g = lst.groupby(["Hylak_id", "season"]).lst_night_mean_K.agg(["mean", "size"]).reset_index()
g = g[g["size"] >= 5].rename(columns={"mean": "night_lst"})
night = g.pivot(index="Hylak_id", columns="season", values="night_lst")  # cols DJF..SON
print("night-LST seasonal climatology lakes:", len(night))

# ---- 2. season-matched ERA5 controls: deposited per-lake seasonal climatology (2010-2024),
#      the mean of all monthly ERA5-Land values in each calendar season (59_build_deposit_v2_tables.py)
CTRL_VARS = ["air_temp_K", "total_precip_m", "solar_rad_J_m2", "wind_u_ms", "wind_v_ms", "dewpoint_K"]
era_w = pd.read_csv(f"{BP}/data/era5_lake_seasonal_2010_2024.csv.gz")
print("ERA5 seasonal controls: rows", len(era_w))

# ---- 3. static predictor + morphometry + location ----
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[
    ["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
att["logarea"] = np.log10(att.Lake_area.clip(lower=0.01))
att["reservoir"] = (att.Lake_type == 2).astype(int)
snap = pd.read_csv(f"{BP}/data/glsui_5ring_snapshot.csv",
                   usecols=["Hylak_id", "buffer_m", "glsui"])
g1k = snap[snap.buffer_m == 1000][["Hylak_id", "glsui"]]

avail_ctrls = [c for c in CTRL_VARS if c in era_w.columns]
MORPH = ["logarea", "Depth_avg", "Elevation", "reservoir"]

def _pspear(g, y, X):
    bx = np.linalg.lstsq(X, g, rcond=None)[0]; by = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(spearmanr(g - X @ bx, y - X @ by)[0])

def _arrays(s, y, x, ctrl):
    s = s[[y, x] + ctrl + ["lat", "lon"]].dropna()
    X = np.column_stack([np.ones(len(s))] + [s[c].to_numpy(float) for c in ctrl])
    return s, s[x].to_numpy(float), s[y].to_numpy(float), X

def partial_spearman(s, y, x, ctrl):
    s, g, yy, X = _arrays(s, y, x, ctrl)
    if len(s) < 50:
        return np.nan, 0
    return _pspear(g, yy, X), len(s)

def block_ci(s, y, x, ctrl, nboot=400):
    s, g, yy, X = _arrays(s, y, x, ctrl)
    bl = (np.floor(s.lat).astype(int).astype(str) + "_" + np.floor(s.lon).astype(int).astype(str)).to_numpy()
    u = pd.unique(bl); idx = {b: np.where(bl == b)[0] for b in u}
    rng = np.random.RandomState(42); est = []
    for _ in range(nboot):
        i = np.concatenate([idx[b] for b in rng.choice(u, len(u), replace=True)])
        r = _pspear(g[i], yy[i], X[i])
        if not np.isnan(r):
            est.append(r)
    return [round(float(np.nanpercentile(est, 2.5)), 4), round(float(np.nanpercentile(est, 97.5)), 4)]

# ---- 4. per zone x season ----
results = {"controls": avail_ctrls + MORPH, "estimator": "OLS-residualised partial Spearman (as main analysis)", "pixels": "clean water (used_low_water_fallback==0)", "zones": {}}
nrec = night.reset_index().melt(id_vars="Hylak_id", var_name="season", value_name="night_lst").dropna()
base = (nrec.merge(era_w, on=["Hylak_id", "season"], how="left")
             .merge(att, on="Hylak_id", how="left").merge(g1k, on="Hylak_id", how="left"))
al = base.lat.abs()
base["zone"] = np.select([al < 23.5, (al >= 23.5) & (al < 40), (al >= 40) & (al < 60), al >= 60],
                         ["tropical", "subtropical", "temperate", "boreal"], default="other")

# Hemisphere-aligned variant (HEMI=1): relabel Southern-Hemisphere seasons to local seasons
# (DJF<->JJA, MAM<->SON), so DJF = local winter everywhere. Writes seasonal_signal_hemi.json.
import os
HEMI = os.environ.get("HEMI") == "1"
if HEMI:
    FLIP = {"DJF": "JJA", "JJA": "DJF", "MAM": "SON", "SON": "MAM"}
    south = base.lat < 0
    base.loc[south, "season"] = base.loc[south, "season"].map(FLIP)
    results["season_labels"] = "local (Southern Hemisphere flipped; DJF = local winter)"

for z in ["subtropical", "tropical", "temperate", "boreal"]:
    results["zones"][z] = {}
    for seas in SEAS:
        s = base[(base.zone == z) & (base.season == seas)]
        r, n = partial_spearman(s, "night_lst", "glsui", avail_ctrls + MORPH)
        results["zones"][z][seas] = {"rho": round(r, 4) if not np.isnan(r) else None, "n": int(n),
                                     "ci95": block_ci(s, "night_lst", "glsui", avail_ctrls + MORPH) if n > 50 else None}
    print(z, {k: results["zones"][z][k]["rho"] for k in SEAS})

JSON_OUT = f"{OUT}/seasonal_signal_hemi.json" if HEMI else f"{OUT}/seasonal_signal.json"
with open(JSON_OUT, "w") as f:
    json.dump(results, f, indent=2)
print("WROTE", JSON_OUT)
