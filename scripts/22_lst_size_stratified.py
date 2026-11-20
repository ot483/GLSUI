#!/usr/bin/env python3
"""
22_lst_size_stratified.py — is the urbanization->nighttime-LST signal
scale-dependent? Honest, fully-reported size stratification.

Two competing physical effects: smaller lakes should couple MORE strongly to
shoreline urbanization (larger near-shore fraction, less thermal inertia), but
their LST is measured WORSE (mixed pixels, fewer clean water pixels). We test
whether the partial-r varies monotonically with lake size, reporting EVERY bin
(no cherry-picking). A monotonic gradient = a real scale-dependence finding; a
single lucky bin = noise.

Same clean water-pixel climatology + FULL ERA5 controls + 1deg block bootstrap
as script 19. Fixed area bins (km^2): [1,3), [3,10), [10,100), [100, inf).

Usage: python 22_lst_size_stratified.py --clim-years 2010-2024 --n-boot 800
Output: results/lst_size_stratified_<clim>.{csv,json}
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from loguru import logger
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint",
            "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
MIN_YEARS = 5
SEED = 20260612
BINS = [(1, 3), (3, 10), (10, 100), (100, 1e12)]
# which zone x measure to bootstrap (the survivors); others point-estimate only
BOOT_CELLS = {("subtropical", "night"), ("tropical", "day"),
              ("subtropical", "day"), ("tropical", "night")}


def zone_of(abs_lat):
    out = pd.Series(index=abs_lat.index, dtype="object")
    out[abs_lat < 23.5] = "tropical"
    out[(abs_lat >= 23.5) & (abs_lat < 40)] = "subtropical"
    out[(abs_lat >= 40) & (abs_lat < 60)] = "temperate"
    out[abs_lat >= 60] = "boreal"
    return out


def presid_spearman(p, y, X):
    bp = np.linalg.lstsq(X, p, rcond=None)[0]
    by = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(stats.spearmanr(p - X @ bp, y - X @ by)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clim-years", default="2010-2024")
    ap.add_argument("--n-boot", type=int, default=800)
    ap.add_argument("--min-water-frac", type=float, default=0.5,
                    help="Require used pixels to average >= this water fraction "
                         "(0.5 = baseline; 0.7/0.8 test residual mixed-pixel contamination)")
    ap.add_argument("--annual", default="data/lst_lake_annual_wateronly.csv.gz")
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.clim_years.split("-"))

    ann = pd.read_csv(PROJ / args.annual)
    ann = ann[(ann.year >= y0) & (ann.year <= y1) & (ann.used_low_water_fallback == 0)
              & (ann.water_frac_used >= args.min_water_frac)]
    logger.info(f"water-purity filter >= {args.min_water_frac}: {len(ann):,} clean lake-years")
    clim = (ann.groupby("Hylak_id")
            .agg(lst_day_clim=("lst_day_mean_K", "mean"),
                 lst_night_clim=("lst_night_mean_K", "mean"),
                 n_years=("lst_day_mean_K", "count")).reset_index())
    clim = clim[clim.n_years >= MIN_YEARS]

    glsui = pd.read_csv(PROJ / "data/glsui_5ring_snapshot.csv")
    glsui = glsui[glsui.buffer_m == 1000][["Hylak_id", "glsui"]].rename(columns={"glsui": "glsui_2024"})  # round 3: 5-ring GLSUI (column name kept)
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[
        ["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
    era5 = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    era5c = (era5[era5.year.between(y0, y1)].groupby("Hylak_id", as_index=False)
             .agg(t2m_K=("value_mean_air_temp_K", "mean"),
                  precip=("value_mean_total_precip_m", "mean"),
                  ssrd=("value_mean_solar_rad_J_m2", "mean"),
                  u10=("value_mean_wind_u_ms", "mean"),
                  v10=("value_mean_wind_v_ms", "mean"),
                  dewpoint=("value_mean_dewpoint_K", "mean")))
    df = clim.merge(glsui, on="Hylak_id").merge(attrs, on="Hylak_id").merge(era5c, on="Hylak_id", how="left")
    df["abs_lat"] = df.lat.abs()
    df["zone"] = zone_of(df.abs_lat)
    df["log_lake_area"] = np.log10(df.Lake_area.clip(lower=0.01))
    df["is_reservoir"] = (df.Lake_type == 2).astype(int)
    df["block"] = (np.floor(df.lat).astype("Int64").astype(str) + "_"
                   + np.floor(df.lon).astype("Int64").astype(str))
    logger.info(f"clean set {args.clim_years}: {len(df):,} lakes")

    rng = np.random.default_rng(SEED)
    rows = []
    for zone in ["tropical", "subtropical", "temperate", "boreal"]:
        for meas, ycol in (("day", "lst_day_clim"), ("night", "lst_night_clim")):
            for (lo_a, hi_a) in BINS:
                sub = df[(df.zone == zone) & (df.Lake_area >= lo_a) & (df.Lake_area < hi_a)]
                sub = sub.dropna(subset=[ycol, "glsui_2024", *CONTROLS])
                rec = {"zone": zone, "measure": meas, "size_km2": f"{lo_a:g}-{hi_a:g}",
                       "n": len(sub), "partial_r": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
                if len(sub) >= 80:
                    p = sub["glsui_2024"].to_numpy(float)
                    yv = sub[ycol].to_numpy(float)
                    X = sm.add_constant(sub[CONTROLS]).to_numpy(float)
                    rec["partial_r"] = round(presid_spearman(p, yv, X), 4)
                    if (zone, meas) in BOOT_CELLS:
                        blocks = sub["block"].to_numpy()
                        uniq = pd.unique(blocks)
                        idxby = {b: np.where(blocks == b)[0] for b in uniq}
                        bt = np.empty(args.n_boot)
                        for it in range(args.n_boot):
                            pick = rng.choice(uniq, len(uniq), replace=True)
                            r = np.concatenate([idxby[b] for b in pick])
                            try: bt[it] = presid_spearman(p[r], yv[r], X[r])
                            except Exception: bt[it] = np.nan
                        rec["ci_lo"], rec["ci_hi"] = [round(float(v), 4) for v in np.nanpercentile(bt, [2.5, 97.5])]
                rows.append(rec)
                ci = f"[{rec['ci_lo']:+.3f},{rec['ci_hi']:+.3f}]" if rec["ci_lo"] == rec["ci_lo"] else ""
                pr = f"{rec['partial_r']:+.3f}" if rec["partial_r"] == rec["partial_r"] else "  n/a"
                logger.info(f"  {zone:<11s} {meas:<5s} {rec['size_km2']:>9s} km2: r={pr} {ci} n={len(sub):,}")
    tab = pd.DataFrame(rows)
    tag = f"{args.clim_years.replace('-', '_')}_wf{int(round(args.min_water_frac*100))}"
    tab.to_csv(OUT / f"lst_size_stratified_{tag}.csv", index=False)
    (OUT / f"lst_size_stratified_{tag}.json").write_text(json.dumps(rows, indent=2, default=str))
    logger.info(f"wrote lst_size_stratified_{tag}.csv")


if __name__ == "__main__":
    main()
