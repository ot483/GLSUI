#!/usr/bin/env python3
"""
02_extract_era5_to_csv.py — ERA5-Land monthly means → 185K lake centroids → repo CSV.

Replaces the legacy Mongo-bound v4 extractor. No MongoDB; everything writes to
data/processed/era5/.

Workflow per (variable, year):
    1. CDS API request: ERA5-Land monthly_averaged_reanalysis, 0.1°, all 12 months
    2. Download NetCDF (the new CDS API serves ZIP-wrapped NetCDF — auto-detect)
    3. Open with xarray, extract nearest-neighbour at each lake centroid
    4. Append rows to data/processed/era5/era5_lake_monthly.csv.gz
    5. Delete the local NetCDF (~300 MB) to keep disk usage flat
After all (var, year) pairs, build the annual aggregate
    data/processed/era5/era5_lake_annual.csv.gz

Variables (CDS names → short names → output column):
    2m_temperature                      t2m   air_temp_K
    total_precipitation                 tp    total_precip_m   (monthly mean of daily totals)
    surface_solar_radiation_downwards   ssrd  solar_rad_J_m2   (monthly mean of accumulations)
    10m_u_component_of_wind             u10   wind_u_ms
    10m_v_component_of_wind             v10   wind_v_ms
    2m_dewpoint_temperature             d2m   dewpoint_K

Run:
    python scripts/era5/02_extract_era5_to_csv.py
    python scripts/era5/02_extract_era5_to_csv.py --years 2003-2024 --variables 2m_temperature
    python scripts/era5/02_extract_era5_to_csv.py --resume
"""
from __future__ import annotations
import argparse
import gzip
import io
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger

import cdsapi


PROJ = Path(__file__).resolve().parents[2]
LAKE_ATTRS = PROJ / "data/processed/lake_attributes.csv"
RAW_DIR = PROJ / "data/raw/era5"
OUT_DIR = PROJ / "data/processed/era5"
OUT_MONTHLY = OUT_DIR / "era5_lake_monthly.csv.gz"
OUT_ANNUAL = OUT_DIR / "era5_lake_annual.csv.gz"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = {
    # CDS variable name           : (short name in NetCDF, output column name)
    "2m_temperature":                ("t2m",  "air_temp_K"),
    "total_precipitation":           ("tp",   "total_precip_m"),
    "surface_solar_radiation_downwards": ("ssrd", "solar_rad_J_m2"),
    "10m_u_component_of_wind":       ("u10",  "wind_u_ms"),
    "10m_v_component_of_wind":       ("v10",  "wind_v_ms"),
    "2m_dewpoint_temperature":       ("d2m",  "dewpoint_K"),
}


def cds_download(client: cdsapi.Client, variable: str, year: int, out_nc: Path):
    """Download monthly-mean ERA5-Land grid for one (variable, year)."""
    target = out_nc.with_suffix(".download")
    client.retrieve(
        "reanalysis-era5-land-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [variable],
            "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": "00:00",
            "format": "netcdf",
        },
        str(target),
    )

    # CDS may return ZIP-wrapped NetCDF; detect and unwrap
    with open(target, "rb") as fh:
        magic = fh.read(4)
    if magic[:2] == b"PK":  # ZIP magic
        with zipfile.ZipFile(target) as zf:
            nc_names = [n for n in zf.namelist() if n.endswith(".nc")]
            if not nc_names:
                raise RuntimeError(f"ZIP at {target} contains no .nc file")
            zf.extract(nc_names[0], target.parent)
            (target.parent / nc_names[0]).rename(out_nc)
        target.unlink()
    else:
        target.rename(out_nc)


def extract_at_centroids(nc_path: Path, short_var: str, out_col: str,
                          lake_centroids: pd.DataFrame) -> pd.DataFrame:
    """Nearest-neighbour sample at every lake centroid, all 12 months.
    Uses direct numpy indexing on the regular 0.1° grid (skip xarray's
    slow general-purpose .sel(method='nearest')).
    """
    ds = xr.open_dataset(nc_path)
    if short_var not in ds.data_vars:
        short_var = list(ds.data_vars)[0]
    da = ds[short_var]
    lon_name = "longitude" if "longitude" in da.dims else "lon"
    lat_name = "latitude"  if "latitude"  in da.dims else "lat"
    time_dim = "valid_time" if "valid_time" in da.dims else "time"

    grid_lats = ds[lat_name].values.astype(np.float64)
    grid_lons = ds[lon_name].values.astype(np.float64)
    H, W = len(grid_lats), len(grid_lons)
    lat0 = grid_lats[0]; dlat = grid_lats[1] - grid_lats[0]
    lon0 = grid_lons[0]; dlon = grid_lons[1] - grid_lons[0]

    lake_lats = lake_centroids["lat"].values.astype(np.float64)
    lake_lons = lake_centroids["lon"].values.astype(np.float64)
    if grid_lons.min() >= 0 and grid_lons.max() > 180:
        lake_lons = lake_lons % 360

    # Direct index math on regular grid — O(L), not O(L * grid)
    lat_idx = np.round((lake_lats - lat0) / dlat).astype(np.int64).clip(0, H - 1)
    lon_idx = np.round((lake_lons - lon0) / dlon).astype(np.int64).clip(0, W - 1)

    # Load the (T, H, W) cube once and gather
    cube = da.values  # already in RAM after open
    if cube.ndim == 3:
        values = cube[:, lat_idx, lon_idx]  # (T, L)
    elif cube.ndim == 2:
        values = cube[lat_idx, lon_idx][None, :]
    else:
        raise RuntimeError(f"unexpected cube shape {cube.shape}")

    times = pd.to_datetime(ds[time_dim].values)
    T, L = values.shape
    hids = lake_centroids["Hylak_id"].values.astype(np.int64)
    years_arr = np.asarray([t.year for t in times], dtype=np.int16)
    months_arr = np.asarray([t.month for t in times], dtype=np.int8)

    hids_tiled = np.tile(hids, T)
    years_rep = np.repeat(years_arr, L)
    months_rep = np.repeat(months_arr, L)
    values_flat = values.ravel()
    mask = ~np.isnan(values_flat)

    df = pd.DataFrame({
        "Hylak_id": hids_tiled[mask],
        "year":     years_rep[mask],
        "month":    months_rep[mask],
        "variable": out_col,
        "value":    values_flat[mask].astype(np.float32),
    })
    ds.close()
    return df


def append_monthly(df: pd.DataFrame, out_path: Path):
    if df.empty: return
    write_header = not out_path.exists() or out_path.stat().st_size == 0
    with gzip.open(out_path, "at") as fh:
        df.to_csv(fh, header=write_header, index=False)


def load_resume_keys(out_path: Path) -> set:
    """Return set of (year, variable) pairs already extracted."""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return set()
    try:
        df = pd.read_csv(out_path, usecols=["year", "variable"])
        return set(zip(df.year.astype(int), df.variable.astype(str)))
    except Exception:
        return set()


def build_annual(monthly_path: Path, annual_path: Path):
    logger.info(f"Aggregating to annual: {monthly_path.name}")
    df = pd.read_csv(monthly_path)
    annual = (
        df.groupby(["Hylak_id", "year", "variable"], as_index=False)
          .agg(value_mean=("value", "mean"),
               value_sum=("value", "sum"),
               n_months=("value", "count"))
    )
    annual = annual.pivot_table(
        index=["Hylak_id", "year"],
        columns="variable",
        values=["value_mean", "n_months"],
    ).reset_index()
    annual.columns = ["_".join([c for c in col if c]).strip() if isinstance(col, tuple) else col
                      for col in annual.columns]
    annual.to_csv(annual_path, index=False, compression="gzip")
    logger.info(f"  wrote {annual_path} — {len(annual):,} (lake, year) rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2000-2024",
                    help="Year range YYYY-YYYY or comma list")
    ap.add_argument("--variables", default=",".join(VARIABLES.keys()),
                    help="Comma list of CDS variable names")
    ap.add_argument("--resume", action="store_true",
                    help="Skip (year, variable) pairs already in monthly CSV")
    ap.add_argument("--keep-nc", action="store_true",
                    help="Keep downloaded NetCDFs (default: delete after extraction)")
    args = ap.parse_args()

    # Parse years
    if "-" in args.years:
        a, b = args.years.split("-")
        years = list(range(int(a), int(b) + 1))
    else:
        years = [int(x) for x in args.years.split(",")]

    requested_vars = [v.strip() for v in args.variables.split(",")]
    var_pairs = [(v, *VARIABLES[v]) for v in requested_vars if v in VARIABLES]
    if not var_pairs:
        logger.error(f"No valid variables in {requested_vars}. Choices: {list(VARIABLES)}")
        sys.exit(1)

    lakes = pd.read_csv(LAKE_ATTRS, usecols=["Hylak_id", "lon", "lat"])
    logger.info(f"loaded {len(lakes):,} lake centroids from {LAKE_ATTRS.name}")

    done = load_resume_keys(OUT_MONTHLY) if args.resume else set()
    if done:
        logger.info(f"resume: {len(done):,} (year, variable) pairs already done")

    client = cdsapi.Client(quiet=True)
    total_pairs = len(years) * len(var_pairs)
    n = 0
    t_start = time.time()

    for variable, short_var, out_col in var_pairs:
        for year in years:
            n += 1
            if (year, out_col) in done:
                logger.info(f"[{n}/{total_pairs}] {variable} {year}: resume-skip")
                continue
            nc_path = RAW_DIR / f"era5_land_{short_var}_{year}.nc"
            t0 = time.time()
            try:
                if not nc_path.exists():
                    logger.info(f"[{n}/{total_pairs}] {variable} {year}: requesting from CDS")
                    cds_download(client, variable, year, nc_path)
                logger.info(f"  downloaded {nc_path.stat().st_size / 1e6:.1f} MB; extracting...")
                df = extract_at_centroids(nc_path, short_var, out_col, lakes)
                append_monthly(df, OUT_MONTHLY)
                logger.info(f"  -> {len(df):,} rows appended ({time.time()-t0:.1f}s)")
            except Exception as e:
                logger.error(f"[{n}/{total_pairs}] {variable} {year} FAILED: "
                             f"{type(e).__name__}: {str(e)[:200]}")
                continue
            finally:
                if not args.keep_nc and nc_path.exists():
                    nc_path.unlink()
        # After each variable, rebuild annual
        try:
            build_annual(OUT_MONTHLY, OUT_ANNUAL)
        except Exception as e:
            logger.warning(f"annual rebuild after {variable}: {type(e).__name__}: {e}")

    elapsed = (time.time() - t_start) / 60
    logger.info(f"\nDone. {elapsed:.1f} min for {n} (var,year) pairs.")
    logger.info(f"  monthly: {OUT_MONTHLY}")
    logger.info(f"  annual:  {OUT_ANNUAL}")


if __name__ == "__main__":
    main()
