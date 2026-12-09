#!/usr/bin/env python3
"""61_rank_residual_estimator.py - estimator sensitivity for the zone x night association.

The main estimator (script 37) removes the controls from the raw values by OLS and then takes the
Spearman correlation of the residuals. Here the controls are instead removed from ranks: GLSUI,
night LST and every control are rank-transformed first, the rank of GLSUI and the rank of LST are
each regressed on the control ranks by OLS, and the Spearman correlation of the two residual vectors
is reported. 1 km ring composite GLSUI, 2010-2024 climatology, clean water pixels only, same
sample and controls as script 37, 1 deg spatial-block bootstrap.
Output: results/rank_residual_estimator.json
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm

PROJ = Path(os.environ.get("GLSUI_ROOT", Path(__file__).resolve().parents[1]))
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint", "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
N_BOOT, SEED, Y0, Y1 = 400, 20260709, 2010, 2024

def zone(a):
    return np.select([a < 23.5, a < 40, a < 60], ["tropical", "subtropical", "temperate"], "boreal")

def rank_partial(g, y, C):
    R = lambda a: stats.rankdata(a)
    X = sm.add_constant(np.column_stack([R(c) for c in C.T])); gr, yr = R(g), R(y)
    eg = gr - X @ np.linalg.lstsq(X, gr, rcond=None)[0]; ey = yr - X @ np.linalg.lstsq(X, yr, rcond=None)[0]
    return float(stats.spearmanr(eg, ey)[0])

ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
ann = ann[ann.year.between(Y0, Y1) & (ann.used_low_water_fallback == 0)]
clim = ann.groupby("Hylak_id").agg(y=("lst_night_mean_K", "mean"), ny=("lst_night_mean_K", "count")).reset_index()
at = pd.read_csv(PROJ / "data/lake_attributes.csv")[["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
e = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz"); e = e[e.year.between(Y0, Y1)]
ec = e.groupby("Hylak_id", as_index=False).agg(t2m_K=("value_mean_air_temp_K", "mean"), precip=("value_mean_total_precip_m", "mean"),
     ssrd=("value_mean_solar_rad_J_m2", "mean"), u10=("value_mean_wind_u_ms", "mean"), v10=("value_mean_wind_v_ms", "mean"),
     dewpoint=("value_mean_dewpoint_K", "mean"))
g = pd.read_csv(PROJ / "data/glsui_5ring_snapshot.csv"); g = g[g.buffer_m == 1000][["Hylak_id", "glsui"]]
d = clim.merge(at, on="Hylak_id").merge(ec, on="Hylak_id").merge(g, on="Hylak_id")
d["log_lake_area"] = np.log10(d.Lake_area.clip(lower=0.01)); d["is_reservoir"] = (d.Lake_type == 2).astype(int)
d["zone"] = zone(d.lat.abs().to_numpy())
d["block"] = np.floor(d.lat).astype(int).astype(str) + "_" + np.floor(d.lon).astype(int).astype(str)
d = d[d.ny >= 5].dropna(subset=["y", "glsui", *CONTROLS])
rng = np.random.default_rng(SEED); out = {}
for z in ["tropical", "subtropical", "temperate", "boreal"]:
    s = d[d.zone == z]; gg, yy, CC = s.glsui.to_numpy(float), s.y.to_numpy(float), s[CONTROLS].to_numpy(float)
    pt = rank_partial(gg, yy, CC)
    b = s.block.to_numpy(); u = pd.unique(b); idx = {k: np.where(b == k)[0] for k in u}; bs = []
    for _ in range(N_BOOT):
        r = np.concatenate([idx[k] for k in rng.choice(u, len(u))]); bs.append(rank_partial(gg[r], yy[r], CC[r]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out[z] = {"rank_partial_rho": round(pt, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(s)}
    print(z, out[z], flush=True)
(PROJ / "results").mkdir(exist_ok=True)
json.dump(out, open(PROJ / "results/rank_residual_estimator.json", "w"), indent=2)
