#!/usr/bin/env python3
"""
26_mechanism_fingerprint.py — mechanistic fingerprinting of the subtropical
nighttime urbanization-warming signal, using data already on disk.

The headline (19_*) establishes *that* shoreline urbanization is associated with
nighttime warming of subtropical lake surface water (partial rho ~ +0.19). This
script asks *why* by testing whether that association is MODULATED by physical
covariates, each of which maps to a candidate mechanism:

  modulator        mechanism it probes                              prediction
  ---------------  ----------------------------------------------   ------------------
  wind speed       wind-sheltering / suppressed convective &        effect stronger at
  (sqrt(u10^2+v10^2)) evaporative nighttime heat loss               LOW wind
  solar (ssrd)     daytime heat storage -> nighttime release        effect stronger at
                   (canonical urban-heat-island energetics)         HIGH insolation
  lake area        shoreline-perimeter / edge-driven forcing        effect stronger in
                                                                    SMALL lakes
  mean depth       thermal inertia (shallow = less heat capacity,   effect stronger in
                   responds faster to shoreline forcing)            SHALLOW lakes

Two estimators per modulator, both with the project-standard 1deg spatial-block
bootstrap:
  (A) tertile-stratified partial Spearman (low/mid/high) -> monotone gradient = fingerprint
  (B) a formal glsui x modulator interaction term in an OLS of night LST on
      glsui, modulator, their product, and the full ERA5+morphometry control set
      -> sign/CI of the interaction coefficient is the quantitative test.

Also expresses the headline as an adjusted EFFECT SIZE in Kelvin/degC: the
climate-adjusted Q5-Q1 (top vs bottom urbanization quintile) nighttime LST
difference within subtropical lakes (roadmap item: "express effect physically").

Controls and zone definitions mirror 19_lst_partial_r_bootstrap.py exactly.

Usage:
    python 26_mechanism_fingerprint.py --clim-years 2010-2024 --n-boot 1000

Output:
    results/mechanism_fingerprint_<clim>.{csv,json}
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
# Same full ERA5 climate control set + morphometry as the headline (19_*).
CONTROLS = ["t2m_K", "precip", "ssrd", "u10", "v10", "dewpoint",
            "log_lake_area", "Depth_avg", "Elevation", "is_reservoir"]
# A modulator must NOT be partialled out of g and y while we also stratify on /
# interact with it (that compresses its within-stratum variance and can
# manufacture a gradient). For each modulator, the control columns that ARE that
# variable (or a deterministic function of it) are dropped from the control set.
MOD_OWN_CONTROLS = {"wind_speed": ["u10", "v10"], "ssrd": ["ssrd"],
                    "Lake_area": ["log_lake_area"], "Depth_avg": ["Depth_avg"]}
MIN_YEARS = 5
SEED = 20260627
# focus zone/measure for the mechanism work = the validated headline
ZONE = "subtropical"
YCOL = "lst_night_clim"


def bh_fdr(pvals):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = (p[order] * n / np.arange(1, n + 1))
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
    """Spearman of (g | X) vs (y | X) after linear partialling of X."""
    bx = np.linalg.lstsq(X, g, rcond=None)[0]
    by = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(stats.spearmanr(g - X @ bx, y - X @ by)[0])


def block_boot_indices(blocks, rng, n_boot):
    """Yield row-index arrays for n_boot 1deg-block cluster resamples."""
    uniq = pd.unique(blocks)
    idx_by_block = {b: np.where(blocks == b)[0] for b in uniq}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([idx_by_block[b] for b in pick])


def ci_from_boot(boots):
    boots = np.asarray(boots, float)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    fpos = float(np.nanmean(boots > 0)); fneg = float(np.nanmean(boots < 0))
    p_boot = float(min(1.0, 2 * min(fpos, fneg)))
    return float(lo), float(hi), p_boot, bool((lo > 0) or (hi < 0))


def load_df(y0, y1, annual):
    ann = pd.read_csv(PROJ / annual)
    ann = ann[(ann.year >= y0) & (ann.year <= y1) & (ann.used_low_water_fallback == 0)]
    clim = (ann.groupby("Hylak_id")
            .agg(lst_day_clim=("lst_day_mean_K", "mean"),
                 lst_night_clim=("lst_night_mean_K", "mean"),
                 n_years=("lst_night_mean_K", "count")).reset_index())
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
    df = (clim.merge(glsui, on="Hylak_id").merge(attrs, on="Hylak_id")
          .merge(era5c, on="Hylak_id", how="left"))
    df["abs_lat"] = df.lat.abs()
    df["climate_zone"] = climate_zone(df.abs_lat)
    df["log_lake_area"] = np.log10(df.Lake_area.clip(lower=0.01))
    df["is_reservoir"] = (df.Lake_type == 2).astype(int)
    df["block"] = (np.floor(df.lat).astype(int).astype(str) + "_"
                   + np.floor(df.lon).astype(int).astype(str))
    # derived modulators
    df["wind_speed"] = np.sqrt(df.u10 ** 2 + df.v10 ** 2)
    return df


def stratified_partial_r(sub, modulator, controls, rng, n_boot):
    """Tertile-stratified partial Spearman of glsui->night LST within `sub`.
    `controls` excludes the modulator's own variable(s) so we don't partial out
    the variable we stratify on. DESCRIPTIVE: a monotone gradient is suggestive;
    the formal test of modulation is the interaction term (interaction_term)."""
    qs = sub[modulator].quantile([1 / 3, 2 / 3]).to_numpy()
    labels = pd.cut(sub[modulator], [-np.inf, qs[0], qs[1], np.inf],
                    labels=["low", "mid", "high"])
    rows = []
    for lab in ["low", "mid", "high"]:
        s = sub[labels == lab].dropna(subset=[YCOL, "glsui_2024", *controls]).copy()
        if len(s) < 50:
            rows.append({"modulator": modulator, "stratum": lab, "partial_r": np.nan,
                         "ci_lo": np.nan, "ci_hi": np.nan, "n": len(s)})
            continue
        g = s["glsui_2024"].to_numpy(float)
        y = s[YCOL].to_numpy(float)
        X = sm.add_constant(s[controls]).to_numpy(float)
        point = partial_spearman_arrays(g, y, X)
        boots = []
        for ridx in block_boot_indices(s["block"].to_numpy(), rng, n_boot):
            try:
                boots.append(partial_spearman_arrays(g[ridx], y[ridx], X[ridx]))
            except Exception:
                boots.append(np.nan)
        lo, hi, p_boot, excl0 = ci_from_boot(boots)
        rows.append({"modulator": modulator, "stratum": lab,
                     "stratum_mean": round(float(s[modulator].mean()), 4),
                     "partial_r": round(point, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "p_boot": p_boot,
                     "excludes_zero": excl0, "n": len(s)})
        logger.info(f"  [{modulator:>11s}] {lab:>4s}: r={point:+.3f} "
                    f"[{lo:+.3f},{hi:+.3f}] n={len(s):,}")
    return rows


def interaction_term(sub, modulator, controls, rng, n_boot):
    """OLS night LST ~ glsui + mod + glsui:mod + controls. Bootstrap the
    interaction coefficient. `controls` excludes the modulator's own variable(s)
    (the modulator enters explicitly as a main effect). Predictors standardized
    so the coefficient is in K per (1 SD glsui x 1 SD modulator).
    THIS is the primary, formal test of modulation."""
    s = sub.dropna(subset=[YCOL, "glsui_2024", modulator, *controls]).copy()
    z = lambda v: (v - v.mean()) / v.std(ddof=0)
    g = z(s["glsui_2024"]).to_numpy(float)
    m = z(s[modulator]).to_numpy(float)
    Xc = s[controls].apply(z).to_numpy(float)
    y = s[YCOL].to_numpy(float)
    # design: const, glsui, mod, glsui*mod, controls
    def design(gg, mm, XX):
        return np.column_stack([np.ones_like(gg), gg, mm, gg * mm, XX])
    X = design(g, m, Xc)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    inter_idx = 3
    point = float(beta[inter_idx])
    boots = []
    for ridx in block_boot_indices(s["block"].to_numpy(), rng, n_boot):
        try:
            b = np.linalg.lstsq(design(g[ridx], m[ridx], Xc[ridx]), y[ridx], rcond=None)[0]
            boots.append(float(b[inter_idx]))
        except Exception:
            boots.append(np.nan)
    lo, hi, p_boot, excl0 = ci_from_boot(boots)
    logger.info(f"  interaction glsui x {modulator:>11s}: "
                f"beta={point:+.4f} K [{lo:+.4f},{hi:+.4f}] "
                f"{'*excl 0*' if excl0 else 'incl 0'} (n={len(s):,})")
    return {"modulator": modulator, "interaction_beta_K": round(point, 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_boot": p_boot,
            "excludes_zero": excl0, "n": len(s),
            "units": "K per (1 SD glsui x 1 SD modulator)"}


def effect_size_kelvin(sub, rng, n_boot):
    """Climate-adjusted Q5-Q1 nighttime LST difference (K). Regress LST and glsui
    on controls, bin lakes by glsui-residual quintile, report mean LST-residual
    Q5 minus Q1 (adds back the grand mean for interpretability is unnecessary for
    a difference)."""
    s = sub.dropna(subset=[YCOL, "glsui_2024", *CONTROLS]).copy()
    g = s["glsui_2024"].to_numpy(float)
    y = s[YCOL].to_numpy(float)
    X = sm.add_constant(s[CONTROLS]).to_numpy(float)

    def q5q1(gg, yy, XX):
        ry = yy - XX @ np.linalg.lstsq(XX, yy, rcond=None)[0]
        rg = gg - XX @ np.linalg.lstsq(XX, gg, rcond=None)[0]
        qn = pd.qcut(pd.Series(rg), 5, labels=False, duplicates="drop")
        return float(ry[qn == qn.max()].mean() - ry[qn == 0].mean())

    point = q5q1(g, y, X)
    boots = []
    for ridx in block_boot_indices(s["block"].to_numpy(), rng, n_boot):
        try:
            boots.append(q5q1(g[ridx], y[ridx], X[ridx]))
        except Exception:
            boots.append(np.nan)
    lo, hi, p_boot, excl0 = ci_from_boot(boots)
    logger.info(f"  adjusted Q5-Q1 nighttime LST = {point:+.3f} K "
                f"[{lo:+.3f},{hi:+.3f}] (n={len(s):,})")
    return {"adjusted_q5_minus_q1_K": round(point, 4), "ci_lo": round(lo, 4),
            "ci_hi": round(hi, 4), "p_boot": p_boot, "excludes_zero": excl0,
            "n": len(s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clim-years", default="2010-2024")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--annual", default="data/lst_lake_annual_wateronly.csv.gz")
    args = ap.parse_args()
    y0, y1 = (int(x) for x in args.clim_years.split("-"))

    df = load_df(y0, y1, args.annual)
    sub = df[df.climate_zone == ZONE].copy()
    logger.info(f"{ZONE} nighttime mechanism set ({args.clim_years}): "
                f"{sub.dropna(subset=[YCOL, 'glsui_2024', *CONTROLS]).shape[0]:,} lakes")

    rng = np.random.default_rng(SEED)
    MODS = ["wind_speed", "ssrd", "Lake_area", "Depth_avg"]
    # per-modulator control set: full set minus the modulator's own variable(s)
    mod_controls = {m: [c for c in CONTROLS if c not in MOD_OWN_CONTROLS[m]] for m in MODS}

    logger.info("=== (A) tertile-stratified partial-r (descriptive; modulator dropped from controls) ===")
    strat = []
    for mod in MODS:
        strat += stratified_partial_r(sub, mod, mod_controls[mod], rng, args.n_boot)

    logger.info("=== (B) formal interaction coefficients (PRIMARY test; BH-FDR across the 4) ===")
    inter = [interaction_term(sub, mod, mod_controls[mod], rng, args.n_boot) for mod in MODS]
    q = bh_fdr([r["p_boot"] for r in inter])
    for r, qi in zip(inter, q):
        r["q_bh"] = round(float(qi), 4)
        r["fdr_sig_q05"] = bool(qi < 0.05)
        logger.info(f"  {r['modulator']:>11s}: beta={r['interaction_beta_K']:+.3f} "
                    f"p={r['p_boot']:.3f} q={qi:.3f} {'SIG' if qi < 0.05 else 'ns'}")

    logger.info("=== effect size in Kelvin (adjusted Q5-Q1, nighttime) ===")
    eff = effect_size_kelvin(sub, rng, args.n_boot)

    tag = args.clim_years.replace("-", "_")
    strat_df = pd.DataFrame(strat)
    strat_df.to_csv(OUT / f"mechanism_fingerprint_{tag}.csv", index=False)
    payload = {"clim_years": args.clim_years, "n_boot": args.n_boot, "zone": ZONE,
               "measure": "night", "controls": CONTROLS,
               "per_modulator_controls": mod_controls,
               "primary_test": "interaction_terms (BH-FDR across the 4 modulators); "
                               "tertile-stratified partial-r is descriptive only",
               "modulator_predictions": {
                   "wind_speed": "stronger (more +) effect at LOW wind = sheltering",
                   "ssrd": "stronger effect at HIGH insolation = daytime heat storage",
                   "Lake_area": "stronger effect in SMALL lakes = shoreline-perimeter forcing",
                   "Depth_avg": "stronger effect in SHALLOW lakes = low thermal inertia"},
               "stratified_partial_r": strat,
               "interaction_terms": inter,
               "effect_size_kelvin": eff}
    (OUT / f"mechanism_fingerprint_{tag}.json").write_text(json.dumps(payload, indent=2, default=str))
    logger.info(f"wrote mechanism_fingerprint_{tag}.{{csv,json}}")


if __name__ == "__main__":
    main()
