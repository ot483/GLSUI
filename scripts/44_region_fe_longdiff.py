#!/usr/bin/env python3
"""
44_region_fe_longdiff.py — Referee 2.4 check: does the within-lake (long-difference)
subtropical night-warming signal survive REGION fixed effects that absorb region-specific
time-varying trends (regional heat/drought), not just the global year effect?

Long-difference (2017-19 -> 2022-24) of d(night LST) on d(ESRI built-up @1km) + d(ERA5
climate), with region fixed effects at increasing granularity (none -> continent -> 10deg
-> 5deg -> 3deg). Region FE = within-region demeaning: the estimator now asks whether the
lakes that urbanized MORE warmed MORE than other lakes IN THE SAME REGION. 1deg spatial-
block bootstrap CIs. If the coefficient survives finer region FE, the within-lake signal is
not merely regional co-trending; if it collapses, it is.

Output: results/region_fe_longdiff.json
"""
from __future__ import annotations
import glob, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
BASE_YRS, END_YRS = [2017, 2018, 2019], [2022, 2023, 2024]
SEED, N_BOOT, DBUILT = 20260714, 1000, 0.10
CTRL = ["d_value_mean_air_temp_K", "d_value_mean_total_precip_m",
        "d_value_mean_solar_rad_J_m2", "d_value_mean_wind_u_ms", "d_value_mean_wind_v_ms"]


def fe_beta(s, region_col):
    """within-region-demeaned OLS slope of d_lst on d_esri + climate deltas; per +0.10."""
    cols = ["d_lst_night_mean_K", "d_esri_built_fraction", *CTRL]
    if region_col is None:
        dem = s[cols]
    else:
        cnt = s.groupby(region_col)["d_esri_built_fraction"].transform("count")
        s = s[cnt >= 2]
        if len(s) < 50:
            return None
        dem = s[cols] - s.groupby(region_col)[cols].transform("mean")
    X = sm.add_constant(np.column_stack([dem["d_esri_built_fraction"].to_numpy(float)]
                        + [dem[c].to_numpy(float) for c in CTRL]))
    b = np.linalg.lstsq(X, dem["d_lst_night_mean_K"].to_numpy(float), rcond=None)[0]
    return float(b[1]) * DBUILT, s


def block_ci(s, region_col):
    res = fe_beta(s, region_col)
    if res is None:
        return None
    point, s2 = res
    blocks = s2.block.to_numpy(); uniq = pd.unique(blocks)
    idxby = {b: np.where(blocks == b)[0] for b in uniq}
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT)
    for it in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ridx = np.concatenate([idxby[b] for b in pick])
        sb = s2.iloc[ridx]
        try:
            r = fe_beta(sb, region_col)
            boots[it] = r[0] if r else np.nan
        except Exception:
            boots[it] = np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    n_reg = int(s2[region_col].nunique()) if region_col else 0
    return {"beta_K_per_0.10": round(point, 4), "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4), "n": int(len(s2)), "n_regions": n_reg,
            "excludes_zero": bool((lo > 0) or (hi < 0))}


def main():
    ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
    ann = ann[ann.used_low_water_fallback == 0][["Hylak_id", "year", "lst_night_mean_K"]]
    files = [str(PROJ / "data/esri_built_5ring.csv.gz")]  # deposited concatenation of the ESRI ring shards
    esri = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    esri = esri[esri.buffer_m == 1000][["Hylak_id", "year", "esri_built_fraction"]]
    era = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")[
        ["Hylak_id", "year", "value_mean_air_temp_K", "value_mean_total_precip_m",
         "value_mean_solar_rad_J_m2", "value_mean_wind_u_ms", "value_mean_wind_v_ms"]]
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[["Hylak_id", "lat", "lon", "Continent"]]

    def win(df, col, yrs): return df[df.year.isin(yrs)].groupby("Hylak_id")[col].mean()
    def delta(df, col): return (win(df, col, END_YRS) - win(df, col, BASE_YRS)).rename("d_" + col)

    d = pd.concat([delta(ann, "lst_night_mean_K"), delta(esri, "esri_built_fraction"),
                   delta(era, "value_mean_air_temp_K"), delta(era, "value_mean_total_precip_m"),
                   delta(era, "value_mean_solar_rad_J_m2"), delta(era, "value_mean_wind_u_ms"),
                   delta(era, "value_mean_wind_v_ms")], axis=1).dropna().reset_index()
    d = d.merge(attrs, on="Hylak_id")
    d["abs_lat"] = d.lat.abs()
    ds = d[(d.abs_lat >= 23.5) & (d.abs_lat < 40)].dropna(
        subset=["d_lst_night_mean_K", "d_esri_built_fraction", *CTRL]).copy()
    ds["block"] = np.floor(ds.lat).astype(int).astype(str) + "_" + np.floor(ds.lon).astype(int).astype(str)
    for s in (10, 5, 3):
        ds[f"reg{s}"] = (np.floor(ds.lat / s).astype(int).astype(str) + "_" +
                         np.floor(ds.lon / s).astype(int).astype(str))
    logger.info(f"subtropical long-diff sample n={len(ds):,}")

    schemes = [("no_region_FE", None), ("continent_FE", "Continent"),
               ("region_10deg_FE", "reg10"), ("region_5deg_FE", "reg5"), ("region_3deg_FE", "reg3")]
    out = {"note": ("within-lake long-difference of d(night LST) on d(ESRI built-up @1km) + d(climate), "
                    "subtropical; region FE via within-region demeaning; 1deg block bootstrap"),
           "results": {}}
    for name, col in schemes:
        r = block_ci(ds, col)
        out["results"][name] = r
        logger.info(f"  {name:<18s}: {r['beta_K_per_0.10']:+.3f} K/+0.10 [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] "
                    f"n={r['n']:,} regions={r['n_regions']} excl0={r['excludes_zero']}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "region_fe_longdiff.json").write_text(json.dumps(out, indent=2, default=str))
    logger.info("wrote region_fe_longdiff.json")
    logger.info("REGION_FE_DONE")


if __name__ == "__main__":
    main()
