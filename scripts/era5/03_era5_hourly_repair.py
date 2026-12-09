#!/usr/bin/env python3
"""03_era5_hourly_repair.py - recompute ERA5-Land precipitation and solar radiation for
September 2022 to February 2024 from the hourly product, and rebuild the climate tables.

Why: for those months the CDS product "reanalysis-era5-land-monthly-means" serves total
precipitation about two times too low and surface solar radiation too low by a factor that
depends on longitude (0.3 in the Americas to 0.8 in East Asia). The hourly product
"reanalysis-era5-land" is consistent with the surrounding years.

How: ERA5-Land accumulations stored at 00 UTC of day d+1 are the totals of day d. For each
affected month the script downloads the 00 UTC fields of every day d+1, averages the daily
totals into a monthly mean (the same quantity as the monthly-means product), and samples it
at each lake centroid by nearest grid cell, exactly as 02_extract_era5_to_csv.py does.
Applied to an unaffected month (July 2021, --check) it reproduces the monthly-means values
for every lake (ratio 1.0000).

Then the affected (year, month, variable) rows of era5_lake_monthly.csv.gz are replaced and
era5_lake_annual.csv.gz and era5_lake_seasonal_2010_2024.csv.gz are rebuilt with the same
aggregation as 02_extract_era5_to_csv.build_annual and the deposit builder.

Usage:
  python 03_era5_hourly_repair.py --lakes lake_attributes.csv --monthly era5_lake_monthly.csv.gz \
         --work work_dir --out out_dir            # download, sample, rebuild
  python 03_era5_hourly_repair.py --lakes lake_attributes.csv --work work_dir --check 202107
Requires a CDS API key (~/.cdsapirc).
"""
import argparse, calendar, datetime as dt, glob, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, xarray as xr

VARS = {"total_precipitation": ("tp", "total_precip_m"),
        "surface_solar_radiation_downwards": ("ssrd", "solar_rad_J_m2")}
BAD = [(2022, m) for m in range(9, 13)] + [(2023, m) for m in range(1, 13)] + [(2024, 1), (2024, 2)]
SEAS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
        6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
CTRL = ["air_temp_K", "total_precip_m", "solar_rad_J_m2", "wind_u_ms", "wind_v_ms", "dewpoint_K"]


def days_plus_one(y, m):
    """00 UTC time stamps whose accumulations are the totals of each day of month (y, m)."""
    return [dt.date(y, m, 1) + dt.timedelta(days=k + 1) for k in range(calendar.monthrange(y, m)[1])]


def monthly_mean_nc(var, y, m, work):
    import cdsapi
    out = f"{work}/{VARS[var][0]}_{y}{m:02d}.nc"
    if os.path.exists(out): return out
    ds = days_plus_one(y, m); parts = []
    client = cdsapi.Client(quiet=True, progress=False)
    for yy, mm in sorted({(d.year, d.month) for d in ds}):
        p = f"{out}.{yy}{mm:02d}.part"
        if not os.path.exists(p):
            client.retrieve("reanalysis-era5-land", {
                "variable": [var], "year": str(yy), "month": f"{mm:02d}",
                "day": [f"{d.day:02d}" for d in ds if (d.year, d.month) == (yy, mm)],
                "time": "00:00", "data_format": "netcdf", "download_format": "unarchived"}, p + ".tmp")
            os.rename(p + ".tmp", p)
        parts.append(p)
    da = xr.concat([xr.open_dataset(p)[VARS[var][0]] for p in parts], dim="valid_time")
    assert da.sizes["valid_time"] == len(ds), (var, y, m, da.sizes)
    da.mean("valid_time").to_dataset(name=VARS[var][0]).to_netcdf(out)
    for p in parts: os.remove(p)
    return out


def sample(nc, short, col, y, m, lakes):
    ds = xr.open_dataset(nc); la = ds.latitude.values.astype(float); lo = ds.longitude.values.astype(float)
    llon = lakes.lon.values.astype(float)
    if lo.min() >= 0 and lo.max() > 180: llon = llon % 360
    i = np.round((lakes.lat.values - la[0]) / (la[1] - la[0])).astype(int).clip(0, len(la) - 1)
    j = np.round((llon - lo[0]) / (lo[1] - lo[0])).astype(int).clip(0, len(lo) - 1)
    v = ds[short].values[i, j]; k = ~np.isnan(v)
    return pd.DataFrame({"Hylak_id": lakes.Hylak_id.values[k], "year": y, "month": m,
                         "variable": col, "value": v[k].astype(np.float32)})


def job(args):
    var, y, m, work, lakes = args
    out = f"{work}/csv_{VARS[var][0]}_{y}{m:02d}.csv"
    if not os.path.exists(out):
        sample(monthly_mean_nc(var, y, m, work), *VARS[var], y, m, lakes).to_csv(out + ".tmp", index=False)
        os.rename(out + ".tmp", out)
    return out


def rebuild(monthly, fix_csvs, out_dir):
    fix = pd.concat([pd.read_csv(f) for f in fix_csvs])
    bad = set(zip(fix.year, fix.month, fix.variable))
    ann, sea = [], []
    def eat(ch):
        ann.append(ch.groupby(["Hylak_id", "year", "variable"]).value.agg(s="sum", c="count").reset_index())
        w = ch[(ch.year >= 2010) & (ch.year <= 2024)].copy(); w["season"] = w.month.map(SEAS)
        sea.append(w.groupby(["Hylak_id", "season", "variable"]).value.agg(s="sum", c="count").reset_index())
    dropped = 0
    for ch in pd.read_csv(monthly, chunksize=10_000_000):
        k = pd.MultiIndex.from_arrays([ch.year, ch.month, ch.variable]).isin(list(bad))
        dropped += int(k.sum()); eat(ch[~k])
    assert dropped == len(fix), (dropped, len(fix))
    eat(fix[["Hylak_id", "year", "month", "variable", "value"]])
    a = pd.concat(ann).groupby(["Hylak_id", "year", "variable"], as_index=False).agg(s=("s", "sum"), c=("c", "sum"))
    a["value_mean"] = a.s / a.c; a["n_months"] = a.c
    a = a.pivot_table(index=["Hylak_id", "year"], columns="variable", values=["value_mean", "n_months"]).reset_index()
    a.columns = ["_".join([c for c in col if c]).strip() if isinstance(col, tuple) else col for col in a.columns]
    a.to_csv(f"{out_dir}/era5_lake_annual.csv.gz", index=False, compression="gzip")
    e = pd.concat(sea).groupby(["Hylak_id", "season", "variable"], as_index=False).agg(s=("s", "sum"), c=("c", "sum"))
    e["val"] = e.s / e.c
    w = e.pivot_table(index=["Hylak_id", "season"], columns="variable", values="val").reset_index(); w.columns.name = None
    w[["Hylak_id", "season"] + CTRL].sort_values(["Hylak_id", "season"]).to_csv(
        f"{out_dir}/era5_lake_seasonal_2010_2024.csv.gz", index=False, compression="gzip", float_format="%.7g")
    print("rebuilt", len(a), "annual and", len(w), "seasonal rows ->", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--monthly"); ap.add_argument("--out")
    ap.add_argument("--check", help="YYYYMM of an unaffected month to recompute for comparison")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); os.makedirs(a.work, exist_ok=True)
    lakes = pd.read_csv(a.lakes, usecols=["Hylak_id", "lon", "lat"])
    months = [(int(a.check[:4]), int(a.check[4:]))] if a.check else BAD
    jobs = [(v, y, m, a.work, lakes) for (y, m) in months for v in VARS]
    with ThreadPoolExecutor(a.threads) as ex: csvs = list(ex.map(job, jobs))
    if a.check: print("check month written:", csvs); return
    os.makedirs(a.out, exist_ok=True)
    rebuild(a.monthly, csvs, a.out)


if __name__ == "__main__":
    main()
