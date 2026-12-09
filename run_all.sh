#!/usr/bin/env bash
# Regenerate every analysis result, figure and table of the paper from the deposited dataset.
# Usage:  bash run_all.sh            (expects the Dataverse files in ./data, see data/README.md)
#         PYTHON=/path/to/python bash run_all.sh
# Each step logs to results/logs/<script>.log. Runtime on a 16-core workstation: a few hours,
# dominated by the spatial-block bootstraps.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p results/logs figures
step () { local s=$1; shift; echo "== $s $*"; env "$@" "$PY" "scripts/$s.py" > "results/logs/$s${LOGTAG:-}.log" 2>&1 || { echo "FAILED: $s (log: results/logs/$s${LOGTAG:-}.log)"; exit 1; }; }
args () { local s=$1; shift; echo "== $s $*"; "$PY" "scripts/$s.py" "$@" > "results/logs/$s${LOGTAG:-}.log" 2>&1 || { echo "FAILED: $s (log: results/logs/$s${LOGTAG:-}.log)"; exit 1; }; }


# 1. Dataset overview: Fig. 1, Fig. 2, Suppl. Fig. 1, continental statistics
step 60_fig1_supp_fig1_dataset_stats
step 54_fig2_temporal
# 2. Between-lake association: headline, scale dependence, robustness, mechanism
args 37_distance_decay --predictor composite
LOGTAG=_esri args 37_distance_decay --predictor esri
step 40_robustness_5ring
step 42_high_regime_5ring
step 26_mechanism_fingerprint
for w in 0.5 0.7 0.8; do LOGTAG=_wf$w args 22_lst_size_stratified --min-water-frac $w; done
# 3. Within-lake (longitudinal) analysis and leverage / region checks
step 39_longitudinal_5ring
step 44_region_fe_longdiff
step 43_referee_robustness
step 61_rank_residual_estimator
# 4. Warming-rate trends (Table 1, Fig. 5)
step 48_trend_analysis
step 49_trend_validation
step 50_landsat_trend_tropical
# 5. Seasonality (Table 2, Fig. 6): local (hemisphere-aligned) seasons, plus the calendar-season contrast
LOGTAG=_local step 51_seasonal_signal HEMI=1
LOGTAG=_calendar step 51_seasonal_signal HEMI=0
LOGTAG=_local step 52_seasonal_figs CAL=0
LOGTAG=_calendar step 52_seasonal_figs CAL=1
# 6. Validation: Landsat vs MODIS (Suppl. Fig. 2), buoys (Suppl. Fig. 3), polygon vs circular (Suppl. Fig. 6)
step 24_landsat_modis_agreement
step 58_supp_fig2_landsat
step 32_insitu_validation
step 45_polygon_vs_circular
# 7. Remaining figures: Fig. 3 and Suppl. Fig. 5, Fig. 4, Fig. 5, Suppl. Fig. 7
step 41_figs_5ring
step 54_fig4_longitudinal_celsius
step 53_trend_fig
step 57_workflow_schematic
echo "ALL DONE. Numbers in results/, figures in figures/. See README.md for the map to the paper."
