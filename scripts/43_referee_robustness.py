#!/usr/bin/env python3
"""
43_referee_robustness.py — robustness analyses requested by the two referee reports
(2026-07-13). Reuses the exact climate-adjusted partial-correlation + 1deg spatial-
block bootstrap machinery of 37_distance_decay.py / 39_longitudinal_5ring.py, on the
canonical polygon-accurate 5-ring data. Focus = subtropical-night headline.

Tests
  A. Regional-vs-local mutual adjustment: does the near-shore (300 m / 1 km) signal
     survive controlling for the broad-scale (5-10 km) GLSUI, and vice versa?
     (Referee 1.1 / Referee 2.1 — regional confounding vs regional mechanism.)
  B. Spatial-block-size sensitivity of the 1 km subtropical-night CI (1/2/3/5 deg).
  C. Climate-zone-boundary sensitivity of the 1 km subtropical-night point+CI.
  D. Partial-Pearson vs partial-Spearman at 1 km (rank-transform robustness).
  E. E-value (sensitivity to an unmeasured confounder) for the point estimate + CI.
  F. Longitudinal leverage diagnostics: distribution of delta-built-up, OLS vs Huber
     vs median slope, effect at a *realistic* delta, and top-1% leverage contribution.

Output: results/referee_robustness.json  (+ a diagnostic figure)
"""
from __future__ import annotations
import glob, json, warnings, math
from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "results"
FIG = PROJ / "figures"
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint",
            "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
BUFFERS = [300, 600, 1000, 5000, 10000]
MIN_YEARS = 5
SEED = 20260713
N_BOOT = 1000


def zone_of(abs_lat, lo=23.5, hi=40.0):
    """subtropical band [lo, hi); other zones fixed for completeness."""
    o = pd.Series(index=abs_lat.index, dtype=object)
    o[abs_lat < 23.5] = "tropical"
    o[(abs_lat >= 23.5) & (abs_lat < 40)] = "subtropical"
    o[(abs_lat >= 40) & (abs_lat < 60)] = "temperate"
    o[abs_lat >= 60] = "boreal"
    return o


def resid(v, X):
    b = np.linalg.lstsq(X, v, rcond=None)[0]
    return v - X @ b


def partial_corr(g, y, X, method="spearman"):
    rg, ry = resid(g, X), resid(y, X)
    if method == "spearman":
        return float(stats.spearmanr(rg, ry)[0])
    return float(stats.pearsonr(rg, ry)[0])


def block_ci(g, y, X, blocks, method="spearman", n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    point = partial_corr(g, y, X, method)
    uniq = pd.unique(blocks)
    idxby = {b: np.where(blocks == b)[0] for b in uniq}
    boots = np.empty(n_boot)
    for it in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ridx = np.concatenate([idxby[b] for b in pick])
        try:
            boots[it] = partial_corr(g[ridx], y[ridx], X[ridx], method)
        except Exception:
            boots[it] = np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return (round(point, 4), round(float(lo), 4), round(float(hi), 4),
            bool((lo > 0) or (hi < 0)), int(len(g)))


def e_value(r):
    """VanderWeele-Ding E-value for a partial correlation, via Cohen's d -> RR."""
    if r <= 0:
        return None
    d = 2 * r / math.sqrt(1 - r * r)
    rr = math.exp(0.91 * d)                      # Chinn (2000) d->log-OR/RR approx
    return round(rr + math.sqrt(rr * (rr - 1)), 3)


def build_base():
    ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
    ann = ann[(ann.year.between(2010, 2024)) & (ann.used_low_water_fallback == 0)]
    clim = (ann.groupby("Hylak_id")
            .agg(lst_night_clim=("lst_night_mean_K", "mean"),
                 n_years_night=("lst_night_mean_K", "count")).reset_index())
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[
        ["Hylak_id", "Lake_area", "Depth_avg", "Elevation", "Lake_type", "lat", "lon"]]
    era5 = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    era5c = (era5[era5.year.between(2010, 2024)].groupby("Hylak_id", as_index=False)
             .agg(t2m_K=("value_mean_air_temp_K", "mean"), precip=("value_mean_total_precip_m", "mean"),
                  ssrd=("value_mean_solar_rad_J_m2", "mean"), u10=("value_mean_wind_u_ms", "mean"),
                  v10=("value_mean_wind_v_ms", "mean"), dewpoint=("value_mean_dewpoint_K", "mean")))
    snap = pd.read_csv(PROJ / "data/glsui_5ring_snapshot.csv")[
        ["Hylak_id", "buffer_m", "glsui"]]
    wide = snap.pivot_table(index="Hylak_id", columns="buffer_m", values="glsui")
    wide.columns = [f"glsui_{int(c)}" for c in wide.columns]
    wide = wide.reset_index()
    base = (clim.merge(attrs, on="Hylak_id").merge(era5c, on="Hylak_id", how="left").merge(wide, on="Hylak_id"))
    base["abs_lat"] = base.lat.abs()
    base["log_lake_area"] = np.log10(base.Lake_area.clip(lower=0.01))
    base["is_reservoir"] = (base.Lake_type == 2).astype(int)
    return base


def block_key(lat, lon, size):
    return (np.floor(lat / size).astype(int).astype(str) + "_" +
            np.floor(lon / size).astype(int).astype(str))


def main():
    out = {}
    base = build_base()
    base["zone"] = zone_of(base.abs_lat)
    sub = base[(base.zone == "subtropical") & (base.n_years_night >= MIN_YEARS)].copy()
    need = ["lst_night_clim", *CONTROLS, "glsui_300", "glsui_1000", "glsui_5000", "glsui_10000"]
    sub = sub.dropna(subset=need)
    y = sub.lst_night_clim.to_numpy(float)
    Xc = sm.add_constant(sub[CONTROLS]).to_numpy(float)
    blk1 = block_key(sub.lat.values, sub.lon.values, 1)
    logger.info(f"subtropical-night working sample n={len(sub):,}")

    # ---- A. regional-vs-local mutual adjustment ----
    A = {}
    g1 = sub.glsui_1000.to_numpy(float)
    g10 = sub.glsui_10000.to_numpy(float)
    g03 = sub.glsui_300.to_numpy(float)
    A["ring1km_raw"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g1, y, Xc, blk1)))
    A["ring10km_raw"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g10, y, Xc, blk1)))
    A["ring300m_raw"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g03, y, Xc, blk1)))
    # 1 km controlling for 10 km (regional) and vice versa
    X_c10 = np.column_stack([Xc, g10])
    X_c1 = np.column_stack([Xc, g1])
    A["ring1km_given_10km"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g1, y, X_c10, blk1)))
    A["ring10km_given_1km"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g10, y, X_c1, blk1)))
    A["ring300m_given_10km"] = dict(zip(("r", "lo", "hi", "excl0", "n"), block_ci(g03, y, X_c10, blk1)))
    out["A_regional_vs_local"] = A
    logger.info(f"A: 1km raw {A['ring1km_raw']['r']} | 1km|10km {A['ring1km_given_10km']['r']} | "
                f"10km|1km {A['ring10km_given_1km']['r']}")

    # ---- B. block-size sensitivity (1 km) ----
    B = {}
    for s in (1, 2, 3, 5):
        blk = block_key(sub.lat.values, sub.lon.values, s)
        r, lo, hi, e, n = block_ci(g1, y, Xc, blk)
        B[f"{s}deg"] = {"r": r, "lo": lo, "hi": hi, "excl0": e, "n_blocks": int(pd.unique(blk).size)}
    out["B_block_size"] = B
    logger.info(f"B: block-size CIs {[ (k, v['lo'], v['hi']) for k,v in B.items() ]}")

    # ---- C. zone-boundary sensitivity (1 km) ----
    C = {}
    for lo_b, hi_b in [(20, 40), (23.5, 35), (23.5, 45), (25, 42), (30, 40), (23.5, 40)]:
        m = (base.abs_lat >= lo_b) & (base.abs_lat < hi_b) & (base.n_years_night >= MIN_YEARS)
        s2 = base[m].dropna(subset=need)
        if len(s2) < 100:
            continue
        r, l, h, e, n = block_ci(s2.glsui_1000.to_numpy(float), s2.lst_night_clim.to_numpy(float),
                                 sm.add_constant(s2[CONTROLS]).to_numpy(float),
                                 block_key(s2.lat.values, s2.lon.values, 1))
        C[f"{lo_b}-{hi_b}"] = {"r": r, "lo": l, "hi": h, "excl0": e, "n": n}
    out["C_zone_boundary"] = C
    logger.info(f"C: zone-boundary {[ (k, v['r'], v['n']) for k,v in C.items() ]}")

    # ---- D. partial-Pearson vs Spearman (1 km) ----
    rs = block_ci(g1, y, Xc, blk1, method="spearman")
    rp = block_ci(g1, y, Xc, blk1, method="pearson")
    out["D_rank_robustness"] = {"spearman": dict(zip(("r", "lo", "hi", "excl0", "n"), rs)),
                                "pearson": dict(zip(("r", "lo", "hi", "excl0", "n"), rp))}

    # ---- E. E-value ----
    a = out["A_regional_vs_local"]["ring1km_raw"]
    out["E_evalue"] = {"point_r": a["r"], "E_point": e_value(a["r"]),
                       "ci_lo_r": a["lo"], "E_ci_lo": e_value(a["lo"]),
                       "interpretation": ("an unmeasured confounder would need associations of at least "
                                          "RR=E_point with BOTH shoreline urbanization and night-LST, beyond "
                                          "the measured ERA5+morphometry controls, to fully explain the point "
                                          "estimate; RR=E_ci_lo to shift the CI to include zero.")}

    # ---- F. longitudinal leverage diagnostics ----
    ann = pd.read_csv(PROJ / "data/lst_lake_annual_wateronly.csv.gz")
    ann = ann[ann.used_low_water_fallback == 0][["Hylak_id", "year", "lst_night_mean_K"]]
    files = [str(PROJ / "data/esri_built_5ring.csv.gz")]  # deposited concatenation of the ESRI ring shards
    esri = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    esri = esri[esri.buffer_m == 1000][["Hylak_id", "year", "esri_built_fraction"]]
    era = pd.read_csv(PROJ / "data/era5_lake_annual.csv.gz")
    era = era[["Hylak_id", "year", "value_mean_air_temp_K", "value_mean_total_precip_m",
               "value_mean_solar_rad_J_m2", "value_mean_wind_u_ms", "value_mean_wind_v_ms"]]
    attrs = pd.read_csv(PROJ / "data/lake_attributes.csv")[["Hylak_id", "lat", "lon"]]
    BASE_YRS, END_YRS = [2017, 2018, 2019], [2022, 2023, 2024]

    def win(df, col, yrs): return df[df.year.isin(yrs)].groupby("Hylak_id")[col].mean()
    def delta(df, col): return (win(df, col, END_YRS) - win(df, col, BASE_YRS)).rename("d_" + col)

    d = pd.concat([delta(ann, "lst_night_mean_K"), delta(esri, "esri_built_fraction"),
                   delta(era, "value_mean_air_temp_K"), delta(era, "value_mean_total_precip_m"),
                   delta(era, "value_mean_solar_rad_J_m2"), delta(era, "value_mean_wind_u_ms"),
                   delta(era, "value_mean_wind_v_ms")], axis=1).dropna().reset_index()
    d = d.merge(attrs, on="Hylak_id")
    d["abs_lat"] = d.lat.abs(); d["zone"] = zone_of(d.abs_lat)
    ds = d[d.zone == "subtropical"].copy()
    ctrl_cols = ["d_value_mean_air_temp_K", "d_value_mean_total_precip_m",
                 "d_value_mean_solar_rad_J_m2", "d_value_mean_wind_u_ms", "d_value_mean_wind_v_ms"]
    ds = ds.dropna(subset=["d_lst_night_mean_K", "d_esri_built_fraction", *ctrl_cols])
    dX = ds.d_esri_built_fraction.to_numpy(float)
    dY = ds.d_lst_night_mean_K.to_numpy(float)
    Xm = sm.add_constant(np.column_stack([dX] + [ds[c].to_numpy(float) for c in ctrl_cols]))

    dist = {q: round(float(np.quantile(dX, q)), 5) for q in (0.5, 0.9, 0.95, 0.99, 1.0)}
    dist_pos = {q: round(float(np.quantile(dX[dX > 0], q)), 5) for q in (0.5, 0.9, 0.99)} if (dX > 0).any() else {}
    shares = {f">{t}": round(float((dX > t).mean()), 4) for t in (0.001, 0.01, 0.05, 0.10)}

    ols = sm.OLS(dY, Xm).fit()
    beta_ols = float(ols.params[1])
    huber = sm.RLM(dY, Xm, M=sm.robust.norms.HuberT()).fit()
    beta_huber = float(huber.params[1])
    med = sm.QuantReg(dY, Xm).fit(q=0.5)
    beta_med = float(med.params[1])
    # top-1% |dX| leverage: refit without them
    thr = np.quantile(np.abs(dX), 0.99)
    keep = np.abs(dX) < thr
    beta_no_top1 = float(sm.OLS(dY[keep], Xm[keep]).fit().params[1])

    realistic_delta = dist_pos.get(0.5, np.nan)  # median positive delta-built-up
    F = {"n": int(len(ds)), "n_urbanized_gt_0.001": int((dX > 0.001).sum()),
         "delta_builtup_quantiles_all": dist, "delta_builtup_quantiles_positive": dist_pos,
         "share_above": shares,
         "slope_per_unit_OLS": round(beta_ols, 4), "slope_per_0.10_OLS": round(beta_ols * 0.10, 4),
         "slope_per_0.10_Huber": round(beta_huber * 0.10, 4), "slope_per_0.10_median": round(beta_med * 0.10, 4),
         "slope_per_0.10_drop_top1pct_absdX": round(beta_no_top1 * 0.10, 4),
         "effect_K_at_median_positive_delta": (round(beta_ols * realistic_delta, 5)
                                               if realistic_delta == realistic_delta else None),
         "effect_K_at_p90_positive_delta": (round(beta_ols * dist_pos.get(0.9, np.nan), 5)
                                            if dist_pos else None)}
    out["F_longitudinal_leverage"] = F
    logger.info(f"F: OLS/0.10={F['slope_per_0.10_OLS']} Huber={F['slope_per_0.10_Huber']} "
                f"median={F['slope_per_0.10_median']} drop-top1%={F['slope_per_0.10_drop_top1pct_absdX']} "
                f"| median +delta={realistic_delta} -> {F['effect_K_at_median_positive_delta']} K")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "referee_robustness.json").write_text(json.dumps(out, indent=2, default=str))
    logger.info("wrote referee_robustness.json")

    # ---- diagnostic figure ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        BLUE, GREY, RED = "#0072B2", "#999999", "#D55E00"
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        # a) zone-boundary
        keys = list(C.keys()); xs = np.arange(len(keys))
        ax[0].errorbar(xs, [C[k]["r"] for k in keys],
                       yerr=[[C[k]["r"] - C[k]["lo"] for k in keys], [C[k]["hi"] - C[k]["r"] for k in keys]],
                       fmt="o", color=BLUE, capsize=3)
        ax[0].axhline(0, color="k", lw=.6); ax[0].set_xticks(xs); ax[0].set_xticklabels(keys, rotation=30, ha="right", fontsize=7)
        ax[0].set_ylabel("subtropical-night partial ρ (1 km)"); ax[0].set_title("a  zone-boundary sensitivity", fontsize=9, loc="left")
        # b) regional vs local
        labs = ["300 m", "1 km", "10 km", "1 km|10 km", "10 km|1 km", "300 m|10 km"]
        keys2 = ["ring300m_raw", "ring1km_raw", "ring10km_raw", "ring1km_given_10km", "ring10km_given_1km", "ring300m_given_10km"]
        xs2 = np.arange(len(keys2)); cols = [GREY, BLUE, BLUE, RED, RED, RED]
        for i, k in enumerate(keys2):
            ax[1].errorbar(xs2[i], A[k]["r"], yerr=[[A[k]["r"] - A[k]["lo"]], [A[k]["hi"] - A[k]["r"]]],
                           fmt="o", color=cols[i], ecolor=cols[i], capsize=3)
        ax[1].axhline(0, color="k", lw=.6); ax[1].set_xticks(xs2); ax[1].set_xticklabels(labs, rotation=30, ha="right", fontsize=7)
        ax[1].set_ylabel("partial ρ"); ax[1].set_title("b  regional vs local (mutual adj.)", fontsize=9, loc="left")
        # c) delta-built-up distribution
        ax[2].hist(dX[(dX > -0.02) & (dX < 0.10)], bins=60, color=GREY)
        ax[2].axvline(realistic_delta, color=RED, lw=1.2, label=f"median +Δ={realistic_delta:.3f}")
        ax[2].axvline(0.10, color=BLUE, lw=1.2, ls="--", label="reported +0.10")
        ax[2].set_xlabel("Δ shoreline built-up fraction (2017-19→2022-24)"); ax[2].set_ylabel("subtropical lakes")
        ax[2].set_title("c  longitudinal leverage", fontsize=9, loc="left"); ax[2].legend(frameon=False, fontsize=7)
        fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "fig_referee_robustness.png", dpi=170); plt.close(fig)
        logger.info("wrote fig_referee_robustness.png")
    except Exception as ex:
        logger.warning(f"figure skipped: {ex}")
    logger.info("REFEREE_ROBUSTNESS_DONE")


if __name__ == "__main__":
    main()
