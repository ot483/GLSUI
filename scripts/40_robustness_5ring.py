#!/usr/bin/env python3
"""
40_robustness_5ring.py — remaining polygon-accurate robustness numbers for the
manuscript, subtropical-night @1km anchor (canonical structural composite):
  (A) per-indicator decomposition (composite, ESRI, GHS-BUILT, GHS-POP single)
  (B) size-stratified partial-r (composite, by lake-area class)
  (C) Q5-Q1 climate-adjusted nighttime-LST effect size in KELVIN (composite quintiles)
  (D) depth (thermal-inertia) interaction: GLSUI x depth on night LST
1deg spatial-block bootstrap throughout. Output: results/robustness_5ring.json
"""
from __future__ import annotations
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint", "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
NB = 1000; SEED = 20260711


def pspear(g, y, X):
    bx = np.linalg.lstsq(X, g, rcond=None)[0]; by = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(stats.spearmanr(g - X @ bx, y - X @ by)[0])


def boot_ci(fn, blocks):
    uniq = pd.unique(blocks); idxby = {b: np.where(blocks == b)[0] for b in uniq}
    rng = np.random.default_rng(SEED); out = np.empty(NB)
    for it in range(NB):
        ridx = np.concatenate([idxby[b] for b in rng.choice(uniq, size=len(uniq), replace=True)])
        try: out[it] = fn(ridx)
        except Exception: out[it] = np.nan
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
    ann = ann[(ann.year.between(2010, 2024)) & (ann.used_low_water_fallback == 0)]
    clim = ann.groupby("Hylak_id").agg(lst_night_clim=("lst_night_mean_K", "mean"),
                                        n_night=("lst_night_mean_K", "count")).reset_index()
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[
        ["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
    era = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    erac = (era[era.year.between(2010, 2024)].groupby("Hylak_id", as_index=False)
            .agg(t2m_K=("value_mean_air_temp_K", "mean"), precip=("value_mean_total_precip_m", "mean"),
                 ssrd=("value_mean_solar_rad_J_m2", "mean"), u10=("value_mean_wind_u_ms", "mean"),
                 v10=("value_mean_wind_v_ms", "mean"), dewpoint=("value_mean_dewpoint_K", "mean")))
    snap = pd.read_csv(PROJ / "data/glsui_5ring_snapshot.csv")
    snap = snap[snap.buffer_m == 1000][["Hylak_id", "esri_built_fraction", "built_up_fraction",
                                        "pop_density_per_km2", "glsui"]]
    df = clim.merge(attrs, on="Hylak_id").merge(erac, on="Hylak_id", how="left").merge(snap, on="Hylak_id")
    df["abs_lat"] = df.lat.abs()
    df = df[(df.abs_lat >= 23.5) & (df.abs_lat < 40)]           # subtropical
    df["log_lake_area"] = np.log10(df.Lake_area.clip(lower=0.01))
    df["is_reservoir"] = (df.Lake_type == 2).astype(int)
    df["block"] = np.floor(df.lat).astype(int).astype(str) + "_" + np.floor(df.lon).astype(int).astype(str)
    df = df[df.n_night >= 5].dropna(subset=["lst_night_clim", "glsui", *CONTROLS]).reset_index(drop=True)
    logger.info(f"subtropical-night sample: n={len(df):,}")
    res = {"n": int(len(df))}

    y = df.lst_night_clim.to_numpy(float)
    X = sm.add_constant(df[CONTROLS]).to_numpy(float)
    blocks = df.block.to_numpy()

    # (A) per-indicator
    res["per_indicator"] = {}
    for name, col in [("composite_glsui", "glsui"), ("esri_built", "esri_built_fraction"),
                      ("ghs_built", "built_up_fraction"), ("ghs_pop", "pop_density_per_km2")]:
        # round 3 fix: some lakes lack an ESRI value at 1 km; a NaN made the point estimate NaN
        # (and silently dropped bootstrap draws). Use the lakes with a value for this indicator.
        g = df[col].to_numpy(float); ok = np.isfinite(g)
        gg, yy, XX, bb = g[ok], y[ok], X[ok], blocks[ok]
        r = pspear(gg, yy, XX)
        lo, hi = boot_ci(lambda ridx, gg=gg, yy=yy, XX=XX: pspear(gg[ridx], yy[ridx], XX[ridx]), bb)
        res["per_indicator"][name] = {"partial_r": round(r, 4), "ci": [round(lo, 4), round(hi, 4)],
                                      "excl0": bool(lo > 0 or hi < 0), "n": int(ok.sum())}
        logger.info(f"  (A) {name:<16s}: r={r:+.3f} [{lo:+.3f},{hi:+.3f}]")

    # (B) size-stratified (composite)
    res["size_stratified"] = {}
    g = df.glsui.to_numpy(float)
    for lab, m in [("1-3", (df.Lake_area >= 1) & (df.Lake_area < 3)), ("3-10", (df.Lake_area >= 3) & (df.Lake_area < 10)),
                   ("10-100", (df.Lake_area >= 10) & (df.Lake_area < 100)), (">100", df.Lake_area >= 100)]:
        m = m.to_numpy()
        if m.sum() < 50: continue
        rr = pspear(g[m], y[m], X[m])
        lo, hi = boot_ci(lambda ridx, m=m: pspear(g[m][ridx], y[m][ridx], X[m][ridx]), blocks[m])
        res["size_stratified"][lab] = {"partial_r": round(rr, 4), "ci": [round(lo, 4), round(hi, 4)], "n": int(m.sum())}
        logger.info(f"  (B) size {lab:<7s}: r={rr:+.3f} [{lo:+.3f},{hi:+.3f}] n={int(m.sum()):,}")

    # (C) Q5-Q1 climate-adjusted night-LST effect in K (residualize LST on controls; quintiles of glsui)
    by = np.linalg.lstsq(X, y, rcond=None)[0]; y_res = y - X @ by
    q = pd.qcut(df.glsui.rank(method="first"), 5, labels=False)
    def q5q1(ridx=None):
        yy = y_res if ridx is None else y_res[ridx]; qq = q.to_numpy() if ridx is None else q.to_numpy()[ridx]
        return float(np.nanmean(yy[qq == 4]) - np.nanmean(yy[qq == 0]))
    eff = q5q1(); lo, hi = boot_ci(lambda ridx: q5q1(ridx), blocks)
    res["q5q1_effect_K"] = {"delta_K": round(eff, 3), "ci": [round(lo, 3), round(hi, 3)]}
    logger.info(f"  (C) Q5-Q1 climate-adjusted night LST = {eff:+.3f} K [{lo:+.3f},{hi:+.3f}]")

    # (D) depth (thermal-inertia) interaction: night LST ~ z(glsui)+z(depth)+z(glsui)*z(depth)+controls(minus depth)
    def z(a): a = a.astype(float); return (a - np.nanmean(a)) / np.nanstd(a)
    zc = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint", "log_lake_area", "Elevation", "is_reservoir"]  # depth removed
    zg = z(df.glsui.to_numpy()); zd = z(df.Depth_avg.to_numpy())
    Xi = sm.add_constant(np.column_stack([zg, zd, zg * zd] + [z(df[c].to_numpy()) for c in zc]))
    def inter(ridx=None):
        xi = Xi if ridx is None else Xi[ridx]; yy = y if ridx is None else y[ridx]
        return float(np.linalg.lstsq(xi, yy, rcond=None)[0][3])  # interaction coef
    bi = inter(); lo, hi = boot_ci(lambda ridx: inter(ridx), blocks)
    res["depth_interaction_K"] = {"beta": round(bi, 4), "ci": [round(lo, 4), round(hi, 4)], "excl0": bool(lo > 0 or hi < 0)}
    logger.info(f"  (D) depth interaction beta = {bi:+.3f} K/SD/SD [{lo:+.3f},{hi:+.3f}]")

    (OUT / "robustness_5ring.json").write_text(json.dumps(res, indent=2))
    logger.info("wrote robustness_5ring.json  ROBUSTNESS_5RING_DONE")


if __name__ == "__main__":
    main()
