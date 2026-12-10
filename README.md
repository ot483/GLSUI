# GLSUI

Code that reproduces every figure, table and number in:

> Tal, O., Senders, S. and Gal, G. *Regional urbanization is associated with nighttime warming of subtropical lake surface water.*

The analyses run on the GLSUI dataset deposited on Harvard Dataverse (https://doi.org/10.7910/DVN/PAPZ5Y). The code starts from those per-lake tables. The code that extracted them from the satellite archives (HydroLAKES rings, ESRI and GHSL zonal statistics, MODIS and Landsat) is not part of this repository, and the Methods section of the paper describes those steps. The ERA5-Land extraction is included in `scripts/era5/`. `02_extract_era5_to_csv.py` sampled the CDS monthly-means product at the lake centroids. For September 2022 to February 2024 that product serves precipitation and solar radiation that are inconsistent with the hourly ERA5-Land record, and `03_era5_hourly_repair.py` recomputes those months from the hourly product and rebuilds the deposited climate tables. Both need a CDS API key and are not run by `run_all.sh`.

## Quick start

```bash
git clone https://github.com/ot483/GLSUI.git
cd GLSUI
conda env create -f environment.yml
conda activate glsui
# download all files of the Dataverse deposit into ./data  (see data/README.md)
bash run_all.sh
```

`run_all.sh` runs the scripts in the order below. Each script writes its numbers to `results/`, its figures to `figures/` and its log to `results/logs/`. The full run takes a few hours on a 16-core workstation, mostly in the spatial-block bootstraps. Each script can also be run on its own once the scripts it depends on have run.

## Layout

```
data/        the Dataverse files (not in the repository)
scripts/     analysis scripts; the number prefix is the script's ID in the project history
results/     numerical outputs (created by the run)
figures/     figures (created by the run)
run_all.sh   runs everything in order
```

## Where each result comes from

### Figures

| Item | Script | Output |
|---|---|---|
| Fig. 1 | `60_fig1_supp_fig1_dataset_stats.py` | `figures/fig1_global_map_5ring.png` |
| Fig. 2 | `54_fig2_temporal.py` | `figures/fig2_temporal_5ring.png` |
| Fig. 3 | `37_distance_decay.py`, `39_longitudinal_5ring.py`, `40_robustness_5ring.py`, then `41_figs_5ring.py` | `figures/fig4_headline_5ring.png` |
| Fig. 4 | `39_longitudinal_5ring.py`, then `54_fig4_longitudinal_celsius.py` | `figures/fig4_longitudinal_5ring_celsius.png` |
| Fig. 5 | `48_trend_analysis.py`, `50_landsat_trend_tropical.py`, then `53_trend_fig.py` | `figures/fig_trend_warming_rate.png` |
| Fig. 6 | `51_seasonal_signal.py` (HEMI=1), then `52_seasonal_figs.py` | `figures/fig_seasonal_signal.png` |
| Suppl. Fig. 1 | `60_fig1_supp_fig1_dataset_stats.py` | `figures/fig3_heatmap_5ring.png` |
| Suppl. Fig. 2 | `24_landsat_modis_agreement.py`, then `58_supp_fig2_landsat.py` | `figures/fig_landsat_crossval.png` |
| Suppl. Fig. 3 | `32_insitu_validation.py` | `figures/fig_insitu_validation.png` |
| Suppl. Fig. 4 | `43_referee_robustness.py` | `figures/fig_referee_robustness.png` |
| Suppl. Fig. 5 | `37_distance_decay.py`, then `41_figs_5ring.py` | `figures/fig_distance_decay_5ring.png` |
| Suppl. Fig. 6 | `45_polygon_vs_circular.py` | `figures/fig_polygon_vs_circular.png` |
| Suppl. Fig. 7 | `57_workflow_schematic.py` | `figures/fig_workflow.png` |

### Tables

| Item | Script | Output |
|---|---|---|
| Table 1 | `48_trend_analysis.py`, `50_landsat_trend_tropical.py` | `results/trend_lake_vs_air_urbanization.json`, `results/trend_landsat_daytime_tropical.json` |
| Table 2 | `51_seasonal_signal.py` (HEMI=1), `52_seasonal_figs.py` | `results/seasonal_signal_hemi.json`, `results/seasonal_signal_table.md` |

### Numbers in the text

| Result | Script | Output |
|---|---|---|
| Continental GLSUI statistics; agreement among the indicators | `60_fig1_supp_fig1_dataset_stats.py` | `results/dataset_summary_stats.json` |
| Shoreline built-up growth, 2000-2020 | `54_fig2_temporal.py` | printed to `results/logs/54_fig2_temporal.log` |
| Main estimate (subtropical night ρ at 1 km) and the five-ring profile | `37_distance_decay.py` | `results/distance_decay_composite_2010_2024.{csv,json}` |
| Per-indicator ρ, size classes, Q5-Q1 difference, depth interaction | `40_robustness_5ring.py` | `results/robustness_5ring.json` |
| Quintile difference at the 5-10 km ring; shallow lakes × broad ring | `42_high_regime_5ring.py` | `results/high_regime_5ring.json` |
| Four-modulator interaction test (FDR) | `26_mechanism_fingerprint.py` | `results/mechanism_fingerprint_2010_2024.{csv,json}` |
| Water-purity test (≥50, ≥70, ≥80% open water) | `22_lst_size_stratified.py` | `results/lst_size_stratified_2010_2024_wf{50,70,80}.{csv,json}` |
| Long-difference (within-lake) coefficients and drought split | `39_longitudinal_5ring.py` | `results/longdiff_5ring_2017_2024.{csv,json}` |
| Region fixed effects on the long difference | `44_region_fe_longdiff.py` | `results/region_fe_longdiff.json` |
| Joint near-shore and regional model, block sizes, zone boundaries, partial Pearson, E-value, long-difference leverage | `43_referee_robustness.py` | `results/referee_robustness.json` |
| Cold-zone values under rank-based adjustment of the controls | `61_rank_residual_estimator.py` | `results/rank_residual_estimator.json` |
| Warming-rate validation (purity, sampling drift) | `49_trend_validation.py` | `results/trend_validation_tropical.json` |
| Landsat vs MODIS agreement and partial ρ | `24_landsat_modis_agreement.py` | `results/landsat_modis_agreement_2010_2024.{csv,json}`, `results/landsat_partial_r_2010_2024.csv` |
| Buoy validation (R², slope, bias) | `32_insitu_validation.py` | `results/insitu_validation_summary.{csv,json}` |
| Polygon-accurate vs circular extraction | `45_polygon_vs_circular.py` | `results/polygon_vs_circular_ghsbuilt_2020.{csv,json}` |
| Calendar-season contrast (Methods) | `51_seasonal_signal.py` (HEMI=0) | `results/seasonal_signal.json` |

## Methods in the code

The main statistic is a partial Spearman correlation. The predictor (GLSUI) and the response (night surface temperature climatology, 2010-2024) are each regressed on the controls by ordinary least squares, and the Spearman correlation of the two residual vectors is reported. The controls are ERA5-Land air temperature, precipitation, solar radiation, the two 10 m wind components and dewpoint, plus log lake area, mean depth, elevation and a reservoir flag. Confidence intervals come from a bootstrap that resamples 1° × 1° spatial blocks. Climate zones are defined by absolute latitude: tropical below 23.5°, subtropical 23.5-40°, temperate 40-60°, boreal 60° and above. Random seeds are fixed in each script, so reruns give the same intervals.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (see the Dataverse deposit).
