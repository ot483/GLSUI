#!/usr/bin/env python3
"""
24_landsat_modis_agreement.py — Landsat 30 m vs MODIS 1 km daytime LST.

Two analyses on the tropical+subtropical lakes that have Landsat ST coverage:

  A. AGREEMENT — does the 30 m water-pixel Landsat daytime ST climatology agree
     with the 1 km MODIS water-only daytime LST climatology, lake by lake?
     Reports n, Pearson, Spearman, mean bias (Landsat-MODIS), MAE, RMSE, overall
     and by lake-area bin. (Different overpass times/products, so a mean bias is
     expected; what matters is the correlation and whether it holds for SMALL lakes.)

  B. PARTIAL-r — the urbanization->daytime-warming partial Spearman using the
     30 m Landsat climatology as the response, same controls + 1deg spatial-block
     bootstrap as script 19, by climate zone AND by size bin. MODIS daytime
     partial-r is recomputed on the IDENTICAL lake set for an apples-to-apples
     "does 30 m change the small-lake story?" comparison.

Climatology: clean years only (MODIS used_low_water_fallback==0), >= MIN_YEARS
valid years within --clim-years. Landsat is water-pixel-only by construction.

Usage:
    python 24_landsat_modis_agreement.py --clim-years 2010-2024 --n-boot 1000

Output:
    results/landsat_modis_agreement_<clim>.csv
    results/landsat_partial_r_<clim>.csv
    results/landsat_modis_agreement_<clim>.json
"""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
ZONES = ["tropical", "subtropical"]            # Landsat extraction was these zones only
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint",
            "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
MIN_YEARS = 5
SIZE_BINS = [(1, 3), (3, 10), (10, 100), (100, np.inf)]
SEED = 20260622


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def climate_zone(abs_lat):
    out = pd.Series(index=abs_lat.index, dtype="object")
    out[abs_lat < 23.5] = "tropical"
    out[(abs_lat >= 23.5) & (abs_lat < 40)] = "subtropical"
    out[(abs_lat >= 40) & (abs_lat < 60)] = "temperate"
    out[abs_lat >= 60] = "boreal"
    return out


def partial_spearman_arrays(g, y, X):
    bx = np.linalg.lstsq(X, g, rcond=None)[0]
    by = np.linalg.lstsq(X, y, rcond=None)[0]
    rx = g - X @ bx
    ry = y - X @ by
    return float(stats.spearmanr(rx, ry)[0])


def block_bootstrap_partial(sub, ycol, rng, n_boot):
    """Return (point, lo, hi, p_boot, n_blocks) for partial Spearman of
    glsui_2024 vs ycol controlling for CONTROLS, 1deg-block cluster bootstrap."""
    g = sub["glsui_2024"].to_numpy(float)
    y = sub[ycol].to_numpy(float)
    X = sm.add_constant(sub[CONTROLS]).to_numpy(float)
    point = partial_spearman_arrays(g, y, X)
    blocks = sub["block"].to_numpy()
    uniq = pd.unique(blocks)
    idx_by_block = {b: np.where(blocks == b)[0] for b in uniq}
    boots = np.empty(n_boot)
    for it in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ridx = np.concatenate([idx_by_block[b] for b in pick])
        try:
            boots[it] = partial_spearman_arrays(g[ridx], y[ridx], X[ridx])
        except Exception:
            boots[it] = np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    fpos = float(np.nanmean(boots > 0)); fneg = float(np.nanmean(boots < 0))
    p_boot = float(min(1.0, 2 * min(fpos, fneg)))
    return point, float(lo), float(hi), p_boot, len(uniq)


def build_frame(args):
    y0, y1 = (int(x) for x in args.clim_years.split("-"))

    # --- Landsat daytime climatology (water-pixel-only by construction) ---
    lsat = pd.read_csv(PROJ / args.landsat)
    lsat = lsat[(lsat.year >= y0) & (lsat.year <= y1)]
    lsat_clim = (lsat.groupby("Hylak_id")
                 .agg(lst_day_landsat=("st_day_mean_K", "mean"),
                      n_years_lsat=("st_day_mean_K", "count")).reset_index())
    lsat_clim = lsat_clim[lsat_clim.n_years_lsat >= MIN_YEARS]
    logger.info(f"Landsat clean climatology {args.clim_years}: {len(lsat_clim):,} lakes")

    # --- MODIS daytime climatology (clean water pixels only) ---
    mod = pd.read_csv(PROJ / args.modis)
    mod = mod[(mod.year >= y0) & (mod.year <= y1) & (mod.used_low_water_fallback == 0)]
    mod_clim = (mod.groupby("Hylak_id")
                .agg(lst_day_modis=("lst_day_mean_K", "mean"),
                     n_years_modis=("lst_day_mean_K", "count")).reset_index())
    mod_clim = mod_clim[mod_clim.n_years_modis >= MIN_YEARS]
    logger.info(f"MODIS clean daytime climatology {args.clim_years}: {len(mod_clim):,} lakes")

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

    df = (lsat_clim.merge(mod_clim, on="Hylak_id", how="outer")
          .merge(glsui, on="Hylak_id").merge(attrs, on="Hylak_id")
          .merge(era5c, on="Hylak_id", how="left"))
    df["abs_lat"] = df.lat.abs()
    df["climate_zone"] = climate_zone(df.abs_lat)
    df["log_lake_area"] = np.log10(df.Lake_area.clip(lower=0.01))
    df["is_reservoir"] = (df.Lake_type == 2).astype(int)
    df["block"] = (np.floor(df.lat).astype(int).astype(str) + "_"
                   + np.floor(df.lon).astype(int).astype(str))
    return df


def analysis_A(df):
    """Lake-by-lake daytime agreement, overall + by size bin."""
    both = df.dropna(subset=["lst_day_landsat", "lst_day_modis"]).copy()
    rows = []

    def stats_for(sub, label):
        if len(sub) < 10:
            return {"subset": label, "n": len(sub), "pearson": np.nan,
                    "spearman": np.nan, "bias_K": np.nan, "mae_K": np.nan, "rmse_K": np.nan}
        a = sub["lst_day_landsat"].to_numpy(float)
        b = sub["lst_day_modis"].to_numpy(float)
        d = a - b
        return {"subset": label, "n": int(len(sub)),
                "pearson": round(float(stats.pearsonr(a, b)[0]), 4),
                "spearman": round(float(stats.spearmanr(a, b)[0]), 4),
                "bias_K": round(float(d.mean()), 3),
                "mae_K": round(float(np.abs(d).mean()), 3),
                "rmse_K": round(float(np.sqrt((d ** 2).mean())), 3)}

    rows.append(stats_for(both, "all"))
    for z in ZONES:
        rows.append(stats_for(both[both.climate_zone == z], f"zone:{z}"))
    for lo, hi in SIZE_BINS:
        sub = both[(both.Lake_area >= lo) & (both.Lake_area < hi)]
        rows.append(stats_for(sub, f"area[{lo},{hi})"))
    return pd.DataFrame(rows), len(both)


def analysis_B(df, args):
    """Landsat vs MODIS daytime partial-r on the IDENTICAL lake set, by zone and size."""
    rng = np.random.default_rng(SEED)
    need = ["glsui_2024", *CONTROLS, "block"]
    results = []

    def run(sub0, label, n_label):
        for ycol, sensor in (("lst_day_landsat", "landsat30m"), ("lst_day_modis", "modis1km")):
            sub = sub0.dropna(subset=[ycol, *need]).copy()
            if len(sub) < 50:
                results.append({"stratum": label, "sensor": sensor, "n": len(sub),
                                "partial_r": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                                "p_boot": np.nan, "n_blocks": 0})
                continue
            point, lo, hi, p_boot, nb = block_bootstrap_partial(sub, ycol, rng, args.n_boot)
            excl0 = (lo > 0) or (hi < 0)
            results.append({"stratum": label, "sensor": sensor, "n": int(len(sub)),
                            "partial_r": round(point, 4), "ci_lo": round(lo, 4),
                            "ci_hi": round(hi, 4), "p_boot": round(p_boot, 4),
                            "n_blocks": nb, "excludes_zero": bool(excl0)})
            logger.info(f"  {label:<18s} {sensor:<10s}: r={point:+.3f} "
                        f"[{lo:+.3f},{hi:+.3f}] p={p_boot:.4f} n={len(sub):,} "
                        f"{'*excl0*' if excl0 else 'incl0'}")

    # restrict to lakes that have BOTH sensors so day comparison is on the same lakes
    both = df.dropna(subset=["lst_day_landsat", "lst_day_modis"]).copy()
    logger.info(f"partial-r on common-sensor set: {len(both):,} lakes")
    run(both, "all", len(both))
    for z in ZONES:
        run(both[both.climate_zone == z], f"zone:{z}", None)
    for lo, hi in SIZE_BINS:
        sub = both[(both.Lake_area >= lo) & (both.Lake_area < hi)]
        run(sub, f"area[{lo},{hi})", None)

    tab = pd.DataFrame(results)
    # FDR within each sensor across the zone+size strata (exclude 'all')
    tab["q_bh"] = np.nan
    for sensor in tab.sensor.unique():
        m = (tab.sensor == sensor) & (tab.stratum != "all") & tab.p_boot.notna()
        if m.any():
            tab.loc[m, "q_bh"] = bh_fdr(tab.loc[m, "p_boot"].to_numpy())
    tab["fdr_sig_q05"] = tab["q_bh"] < 0.05
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clim-years", default="2010-2024")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--landsat", default="data/lst_lake_annual_landsat.csv.gz")
    ap.add_argument("--modis", default="data/lst_lake_annual_wateronly.csv.gz")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.clim_years.replace("-", "_")

    df = build_frame(args)

    logger.info("=== Analysis A: Landsat-vs-MODIS daytime agreement ===")
    agree, n_both = analysis_A(df)
    for _, r in agree.iterrows():
        logger.info(f"  {r.subset:<16s} n={int(r.n):>6} "
                    f"pearson={r.pearson} spearman={r.spearman} "
                    f"bias={r.bias_K}K rmse={r.rmse_K}K")
    agree.to_csv(OUT / f"landsat_modis_agreement_{tag}.csv", index=False)

    logger.info("=== Analysis B: urbanization->daytime partial-r (Landsat vs MODIS) ===")
    partial = analysis_B(df, args)
    partial.to_csv(OUT / f"landsat_partial_r_{tag}.csv", index=False)

    (OUT / f"landsat_modis_agreement_{tag}.json").write_text(json.dumps({
        "clim_years": args.clim_years, "n_boot": args.n_boot, "min_years": MIN_YEARS,
        "controls": CONTROLS, "n_common_sensor_lakes": int(n_both),
        "agreement": agree.to_dict(orient="records"),
        "partial_r": partial.to_dict(orient="records"),
    }, indent=2, default=str))
    logger.info(f"wrote landsat_modis_agreement_{tag}.csv / landsat_partial_r_{tag}.csv / .json")


if __name__ == "__main__":
    main()
