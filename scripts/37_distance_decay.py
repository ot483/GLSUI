#!/usr/bin/env python3
"""
37_distance_decay.py — does the urbanization -> nighttime-warming association
STRENGTHEN toward the shoreline? Runs the same climate-adjusted partial-Spearman
+ 1deg spatial-block bootstrap as 19_*, but for the polygon-accurate 5-ring
predictor (ESRI 10 m built-up fraction) at EACH ring distance
{0-300, 300-600, 600-1000, 1000-5000, 5000-10000 m}, so the coefficient can be
plotted against distance from shore.

ESRI built-up fraction is the near-shore predictor (resolution-valid at 300 m, the
headline-carrying structural indicator). Uses ESRI 2024 by default to match the
cross-sectional snapshot. Reads the sharded 5-ring CSVs directly.

Usage:
  python 37_distance_decay.py --clim-years 2010-2024 --n-boot 1000 --esri-year 2024
Output:
  results/distance_decay_esri_<clim>.{csv,json}
"""
from __future__ import annotations
import argparse, glob, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
ZONES = ["tropical", "subtropical", "temperate", "boreal"]
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint",
            "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
BUFFERS = [300, 600, 1000, 5000, 10000]
MIN_YEARS = 5
SEED = 20260709


def bh_fdr(pvals):
    p = np.asarray(pvals, float); n = len(p)
    if n == 0: return p
    order = np.argsort(p); ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[order] = np.clip(q, 0, 1)
    return out


def climate_zone(abs_lat):
    out = pd.Series(index=abs_lat.index, dtype="object")
    out[abs_lat < 23.5] = "tropical"
    out[(abs_lat >= 23.5) & (abs_lat < 40)] = "subtropical"
    out[(abs_lat >= 40) & (abs_lat < 60)] = "temperate"
    out[abs_lat >= 60] = "boreal"
    return out


def partial_spearman(g, y, X):
    bx = np.linalg.lstsq(X, g, rcond=None)[0]
    by = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(stats.spearmanr(g - X @ bx, y - X @ by)[0])


def load_predictor(kind, esri_year):
    """Return df[Hylak_id, buffer_m, pred]. kind: 'esri' (built-up fraction) or
    'composite' (canonical structural GLSUI from glsui_5ring_snapshot)."""
    if kind == "composite":
        f = PROJ / "data/glsui_5ring_snapshot.csv"
        df = pd.read_csv(f)[["Hylak_id", "buffer_m", "glsui"]].rename(columns={"glsui": "pred"})
        logger.info(f"composite GLSUI: {df.Hylak_id.nunique():,} lakes, buffers {sorted(df.buffer_m.unique())}")
        return df
    files = [str(PROJ / "data/esri_built_5ring.csv.gz")]  # deposited concatenation of the ESRI ring shards
    if not files:
        raise FileNotFoundError("no esri 5-ring shards found")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.year == esri_year][["Hylak_id", "buffer_m", "esri_built_fraction"]].rename(
        columns={"esri_built_fraction": "pred"})
    logger.info(f"ESRI {esri_year}: {df.Hylak_id.nunique():,} lakes, buffers {sorted(df.buffer_m.unique())}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clim-years", default="2010-2024")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--esri-year", type=int, default=2024)
    ap.add_argument("--predictor", default="composite", choices=["composite", "esri"])
    ap.add_argument("--annual", default="data/lst_lake_annual_wateronly.csv.gz")
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.clim_years.split("-"))

    ann = pd.read_csv(PROJ / args.annual)
    ann = ann[(ann.year >= y0) & (ann.year <= y1) & (ann.used_low_water_fallback == 0)]
    clim = (ann.groupby("Hylak_id")
            .agg(lst_day_clim=("lst_day_mean_K", "mean"), lst_night_clim=("lst_night_mean_K", "mean"),
                 n_years_day=("lst_day_mean_K", "count"), n_years_night=("lst_night_mean_K", "count")).reset_index())

    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[
        ["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
    era5 = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    era5c = (era5[era5.year.between(y0, y1)].groupby("Hylak_id", as_index=False)
             .agg(t2m_K=("value_mean_air_temp_K", "mean"), precip=("value_mean_total_precip_m", "mean"),
                  ssrd=("value_mean_solar_rad_J_m2", "mean"), u10=("value_mean_wind_u_ms", "mean"),
                  v10=("value_mean_wind_v_ms", "mean"), dewpoint=("value_mean_dewpoint_K", "mean")))
    pred_df = load_predictor(args.predictor, args.esri_year)

    base = (clim.merge(attrs, on="Hylak_id").merge(era5c, on="Hylak_id", how="left"))
    base["abs_lat"] = base.lat.abs()
    base["climate_zone"] = climate_zone(base.abs_lat)
    base["log_lake_area"] = np.log10(base.Lake_area.clip(lower=0.01))
    base["is_reservoir"] = (base.Lake_type == 2).astype(int)
    base["block"] = (np.floor(base.lat).astype(int).astype(str) + "_" + np.floor(base.lon).astype(int).astype(str))

    rng = np.random.default_rng(SEED)
    results = []
    for buf in BUFFERS:
        pred = pred_df[pred_df.buffer_m == buf][["Hylak_id", "pred"]]
        df = base.merge(pred, on="Hylak_id")
        for zone in ["all"] + ZONES:
            sub0 = df if zone == "all" else df[df.climate_zone == zone]
            for ycol, meas, ycount in (("lst_day_clim", "day", "n_years_day"),
                                       ("lst_night_clim", "night", "n_years_night")):
                sub = sub0[sub0[ycount] >= MIN_YEARS].dropna(subset=[ycol, "pred", *CONTROLS]).copy()
                if len(sub) < 50:
                    continue
                g = sub["pred"].to_numpy(float); y = sub[ycol].to_numpy(float)
                X = sm.add_constant(sub[CONTROLS]).to_numpy(float)
                point = partial_spearman(g, y, X)
                blocks = sub["block"].to_numpy(); uniq = pd.unique(blocks)
                idx_by = {b: np.where(blocks == b)[0] for b in uniq}
                boots = np.empty(args.n_boot)
                for it in range(args.n_boot):
                    pick = rng.choice(uniq, size=len(uniq), replace=True)
                    ridx = np.concatenate([idx_by[b] for b in pick])
                    try: boots[it] = partial_spearman(g[ridx], y[ridx], X[ridx])
                    except Exception: boots[it] = np.nan
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                fpos = float(np.nanmean(boots > 0)); fneg = float(np.nanmean(boots < 0))
                results.append({"buffer_m": buf, "zone": zone, "measure": meas,
                                "partial_r": round(point, 4), "ci_lo": round(float(lo), 4),
                                "ci_hi": round(float(hi), 4), "p_boot": round(float(min(1, 2*min(fpos, fneg))), 4),
                                "n": len(sub), "excludes_zero": bool((lo > 0) or (hi < 0))})
                if zone == "subtropical" and meas == "night":
                    logger.info(f"  buffer {buf:>5d} m  SUBTROPICAL-NIGHT: r={point:+.3f} [{lo:+.3f},{hi:+.3f}] n={len(sub):,}")

    tab = pd.DataFrame(results)
    fam = tab.zone != "all"
    tab["q_bh"] = np.nan
    if fam.any(): tab.loc[fam, "q_bh"] = bh_fdr(tab.loc[fam, "p_boot"].to_numpy())
    tag = args.clim_years.replace("-", "_")
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / f"distance_decay_{args.predictor}_{tag}.csv", index=False)
    (OUT / f"distance_decay_{args.predictor}_{tag}.json").write_text(json.dumps(
        {"predictor": (f"ESRI built-up fraction {args.esri_year}" if args.predictor == "esri"
                       else "canonical structural GLSUI composite (5-ring)"),
         "clim_years": args.clim_years, "n_boot": args.n_boot, "buffers_m": BUFFERS,
         "results": tab.to_dict(orient="records")}, indent=2, default=str))
    logger.info("\n=== SUBTROPICAL-NIGHT distance decay (ESRI built-up) ===")
    sn = tab[(tab.zone == "subtropical") & (tab.measure == "night")].sort_values("buffer_m")
    for _, r in sn.iterrows():
        logger.info(f"  {int(r.buffer_m):>6d} m: r={r.partial_r:+.3f} [{r.ci_lo:+.3f},{r.ci_hi:+.3f}] "
                    f"q={r.q_bh:.4f} n={int(r.n):,}")
    logger.info(f"wrote distance_decay_{args.predictor}_{tag}.csv")


if __name__ == "__main__":
    main()
