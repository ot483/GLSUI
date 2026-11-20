#!/usr/bin/env python3
"""
42_high_regime_5ring.py — where is the subtropical-night urbanization effect LARGEST?
Uses physically-motivated modulators already in the paper (depth = thermal inertia; ring
scale) rather than arbitrary subset mining. Reports partial ρ and the Q5-Q1 climate-adjusted
night-LST effect (K) for: baseline, depth tertiles, ring, and shallow×broad-ring combined.
"""
from __future__ import annotations
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from loguru import logger
PROJ = Path(__file__).resolve().parents[1]; D = PROJ/"data"
CONTROLS=["t2m_K","precip","ssrd","u10","v10","dewpoint","log_lake_area","Depth_avg","Elevation","is_reservoir"]

snap=pd.read_csv(D/"glsui_5ring_snapshot.csv")
att=pd.read_csv(D/"lake_attributes.csv")[["Hylak_id","Lake_area","Depth_avg","Elevation","Lake_type","lat","lon"]]
a=pd.read_csv(D/"lst_lake_annual_wateronly.csv.gz"); a=a[a.used_low_water_fallback==0]
lst=a.groupby("Hylak_id").agg(lst_night_clim=("lst_night_mean_K","mean"),n_night=("lst_night_mean_K","count")).reset_index()
e=pd.read_csv(D/"era5_lake_annual.csv.gz"); e=e[e.year.between(2010,2024)]
era=e.groupby("Hylak_id",as_index=False).agg(t2m_K=("value_mean_air_temp_K","mean"),precip=("value_mean_total_precip_m","mean"),
   ssrd=("value_mean_solar_rad_J_m2","mean"),u10=("value_mean_wind_u_ms","mean"),v10=("value_mean_wind_v_ms","mean"),dewpoint=("value_mean_dewpoint_K","mean"))

def prep(buf):
    d=lst.merge(att,on="Hylak_id").merge(era,on="Hylak_id",how="left").merge(
        snap[snap.buffer_m==buf][["Hylak_id","glsui"]],on="Hylak_id")
    d["abs_lat"]=d.lat.abs(); d=d[(d.abs_lat>=23.5)&(d.abs_lat<40)]
    d["log_lake_area"]=np.log10(d.Lake_area.clip(lower=0.01)); d["is_reservoir"]=(d.Lake_type==2).astype(int)
    d["block"]=np.floor(d.lat).astype(int).astype(str)+"_"+np.floor(d.lon).astype(int).astype(str)
    return d[d.n_night>=5].dropna(subset=["lst_night_clim","glsui",*CONTROLS]).reset_index(drop=True)

def stats_for(d, nboot=500):
    g=d.glsui.to_numpy(float); y=d.lst_night_clim.to_numpy(float)
    X=np.column_stack([np.ones(len(d))]+[d[c].to_numpy(float) for c in CONTROLS])
    def ps(ix):
        bx=np.linalg.lstsq(X[ix],g[ix],rcond=None)[0]; by=np.linalg.lstsq(X[ix],y[ix],rcond=None)[0]
        return float(stats.spearmanr(g[ix]-X[ix]@bx, y[ix]-X[ix]@by)[0])
    by=np.linalg.lstsq(X,y,rcond=None)[0]; yres=y-X@by
    q=pd.qcut(pd.Series(g).rank(method="first"),5,labels=False).to_numpy()
    def q5q1(ix): return float(np.nanmean(yres[ix][q[ix]==4])-np.nanmean(yres[ix][q[ix]==0]))
    bl=d.block.to_numpy(); u=pd.unique(bl); idx={b:np.where(bl==b)[0] for b in u}
    rng=np.random.default_rng(11); rr=np.empty(nboot); kk=np.empty(nboot)
    for i in range(nboot):
        ix=np.concatenate([idx[b] for b in rng.choice(u,len(u),True)])
        try: rr[i]=ps(ix); kk[i]=q5q1(ix)
        except Exception: rr[i]=kk[i]=np.nan
    return (round(ps(np.arange(len(d))),3), [round(float(x),3) for x in np.nanpercentile(rr,[2.5,97.5])],
            round(q5q1(np.arange(len(d))),3), [round(float(x),3) for x in np.nanpercentile(kk,[2.5,97.5])], len(d))

res={}
d1=prep(1000)
dep_t=d1.Depth_avg.quantile([1/3,2/3]).values
regimes={
 "baseline (1km, all subtropical)": d1,
 "shallow third (1km)": d1[d1.Depth_avg<=dep_t[0]],
 "deep third (1km)": d1[d1.Depth_avg>dep_t[1]],
}
d10=prep(10000); dep10=d10.Depth_avg.quantile(1/3)
regimes["broad ring 5-10km (all subtropical)"]=d10
regimes["shallow third × 5-10km ring"]=d10[d10.Depth_avg<=dep10]
for name,d in regimes.items():
    if len(d)<100: continue
    r,rci,k,kci,n=stats_for(d)
    res[name]={"partial_r":r,"r_ci":rci,"q5q1_K":k,"q5q1_ci":kci,"n":n}
    logger.info(f"{name:38s}: rho={r:+.3f} {rci}  Q5-Q1={k:+.3f} K {kci}  n={n:,}")
(PROJ/"results/high_regime_5ring.json").write_text(json.dumps(res,indent=2))
logger.info("HIGH_REGIME_DONE")
