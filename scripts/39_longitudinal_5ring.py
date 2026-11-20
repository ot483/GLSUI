#!/usr/bin/env python3
"""
39_longitudinal_5ring.py — within-lake long-difference on POLYGON-ACCURATE annual
ESRI built-up (1 km ring), 2017-2024. Refreshes the manuscript's causal-direction
result (old Fig 6) on the new 5-ring data.

Long-difference: per lake, change in mean night-LST (2022-2024 minus 2017-2019)
regressed on change in ESRI built-up fraction (same windows) + change in ERA5
climate, by climate zone, with a 1deg spatial-block bootstrap. Also a drought split
(sign of dprecip) to test the static-water-mask shrinkage confound.

Output: results/longdiff_5ring_2017_2024.{csv,json}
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
ZONES = ["tropical", "subtropical", "temperate", "boreal"]
BASE_YRS, END_YRS = [2017, 2018, 2019], [2022, 2023, 2024]
SEED = 20260711
DBUILT = 0.10  # report coefficient per +0.10 built-up fraction


def zone_of(abs_lat):
    o = pd.Series(index=abs_lat.index, dtype=object)
    o[abs_lat < 23.5] = "tropical"; o[(abs_lat >= 23.5) & (abs_lat < 40)] = "subtropical"
    o[(abs_lat >= 40) & (abs_lat < 60)] = "temperate"; o[abs_lat >= 60] = "boreal"
    return o


def longdiff_beta(dX, dY, ctrl):
    """OLS slope of dY on dX controlling for climate deltas; returns coef on dX (per unit)."""
    X = sm.add_constant(np.column_stack([dX] + ctrl))
    b = np.linalg.lstsq(X, dY, rcond=None)[0]
    return float(b[1])


def main():
    # annual night LST
    ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
    ann = ann[ann.used_low_water_fallback == 0][["Hylak_id", "year", "lst_night_mean_K"]]
    # annual ESRI built-up @1km (polygon-accurate)
    files = [str(PROJ / "data/esri_built_5ring.csv.gz")]  # deposited concatenation of the ESRI ring shards
    esri = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    esri = esri[esri.buffer_m == 1000][["Hylak_id", "year", "esri_built_fraction"]]
    # annual ERA5
    era = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    era = era[["Hylak_id", "year", "value_mean_air_temp_K", "value_mean_total_precip_m",
               "value_mean_solar_rad_J_m2", "value_mean_wind_u_ms", "value_mean_wind_v_ms"]]
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[["Hylak_id", "lat", "lon"]]

    def win(df, col, yrs):
        return df[df.year.isin(yrs)].groupby("Hylak_id")[col].mean()

    def delta(df, col):
        return (win(df, col, END_YRS) - win(df, col, BASE_YRS)).rename("d_" + col)

    d = pd.concat([
        delta(ann, "lst_night_mean_K"), delta(esri, "esri_built_fraction"),
        delta(era, "value_mean_air_temp_K"), delta(era, "value_mean_total_precip_m"),
        delta(era, "value_mean_solar_rad_J_m2"), delta(era, "value_mean_wind_u_ms"),
        delta(era, "value_mean_wind_v_ms"),
    ], axis=1).dropna().reset_index()
    d = d.merge(attrs, on="Hylak_id")
    d["abs_lat"] = d.lat.abs(); d["zone"] = zone_of(d.abs_lat)
    d["block"] = np.floor(d.lat).astype(int).astype(str) + "_" + np.floor(d.lon).astype(int).astype(str)
    ctrl_cols = ["d_value_mean_air_temp_K", "d_value_mean_total_precip_m",
                 "d_value_mean_solar_rad_J_m2", "d_value_mean_wind_u_ms", "d_value_mean_wind_v_ms"]

    rng = np.random.default_rng(SEED)
    results = []
    for zone in ZONES:
        for label, sub in [("all", d[d.zone == zone]),
                           ("drying", d[(d.zone == zone) & (d.d_value_mean_total_precip_m < 0)]),
                           ("wetting", d[(d.zone == zone) & (d.d_value_mean_total_precip_m >= 0)])]:
            sub = sub.dropna(subset=["d_lst_night_mean_K", "d_esri_built_fraction", *ctrl_cols])
            n_urb = int((sub.d_esri_built_fraction > 0.001).sum())
            if len(sub) < 100:
                continue
            dX = sub.d_esri_built_fraction.to_numpy(float)
            dY = sub.d_lst_night_mean_K.to_numpy(float)
            ctrl = [sub[c].to_numpy(float) for c in ctrl_cols]
            beta = longdiff_beta(dX, dY, ctrl) * DBUILT  # K per +0.10 built-up
            blocks = sub.block.to_numpy(); uniq = pd.unique(blocks)
            idxby = {b: np.where(blocks == b)[0] for b in uniq}
            boots = np.empty(1000)
            for it in range(1000):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                ridx = np.concatenate([idxby[b] for b in pick])
                try:
                    boots[it] = longdiff_beta(dX[ridx], dY[ridx], [c[ridx] for c in ctrl]) * DBUILT
                except Exception:
                    boots[it] = np.nan
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            results.append({"zone": zone, "subset": label, "beta_K_per_0.10built": round(beta, 4),
                            "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                            "n": len(sub), "n_urbanized": n_urb, "excludes_zero": bool((lo > 0) or (hi < 0))})
            if label == "all":
                logger.info(f"  {zone:<11s}: {beta:+.3f} K per +0.10 built-up [{lo:+.3f},{hi:+.3f}] "
                            f"n={len(sub):,} (urb {n_urb:,})")
    tab = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "longdiff_5ring_2017_2024.csv", index=False)
    (OUT / "longdiff_5ring_2017_2024.json").write_text(json.dumps(
        {"predictor": "polygon-accurate annual ESRI built-up @1km", "windows": [BASE_YRS, END_YRS],
         "results": tab.to_dict(orient="records")}, indent=2, default=str))
    logger.info("wrote longdiff_5ring_2017_2024.csv")
    logger.info("LONGDIFF_5RING_DONE")


if __name__ == "__main__":
    main()
