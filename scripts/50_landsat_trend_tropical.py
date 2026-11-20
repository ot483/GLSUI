#!/usr/bin/env python3
"""50_landsat_trend_tropical.py — resolution cross-check of the tropical warming-rate vs
urbanization signal using LANDSAT 30 m DAYTIME surface temperature (2010-2024), 33x finer
than the MODIS 1 km product. Daytime-only (Landsat has no night thermal). If the 30 m
daytime trend-excess vs urbanization is also positive in the tropics, the MODIS-1km night
signal is not a mixed-pixel/resolution effect.

Per lake (>=8 common Landsat-day & air-temp years): trend_STday, trend_Tair (OLS K/yr);
excess = trend_STday - trend_Tair. Then tropical/subtropical partial-Spearman(excess, GLSUI)
controlling log-area + depth, 1-deg spatial-block bootstrap CI. Also per-lake agreement
between the MODIS-night excess and the Landsat-day excess where both exist.
"""
import numpy as np, pandas as pd, json
from scipy.stats import rankdata
BP = str(__import__("pathlib").Path(__file__).resolve().parents[1])
OUT = f"{BP}/results"; MINYR = 8

def slopes(df, ycol, key="Hylak_id", x="year"):
    d = df[[key, x, ycol]].dropna(); n = d.groupby(key)[x].transform("size"); d = d[n >= MINYR]
    xm = d.groupby(key)[x].transform("mean"); ym = d.groupby(key)[ycol].transform("mean")
    num = ((d[x]-xm)*(d[ycol]-ym)).groupby(d[key]).sum(); den = ((d[x]-xm)**2).groupby(d[key]).sum()
    return (num/den).replace([np.inf,-np.inf],np.nan).dropna().rename(ycol+"_sl")

def pspear(s, y, x, ctrl):
    s = s[[y,x]+ctrl].dropna()
    if len(s) < 50: return np.nan, 0
    R = {c: rankdata(s[c]) for c in [y,x]+ctrl}
    C = np.column_stack([R[c] for c in ctrl]+[np.ones(len(s))])
    res = lambda v: R[v]-C@np.linalg.lstsq(C,R[v],rcond=None)[0]
    return float(np.corrcoef(res(y),res(x))[0,1]), len(s)

def block_ci(s, y, x, ctrl, nboot=400):
    s = s.copy(); s["blk"]=np.floor(s.lat).astype(int).astype(str)+"_"+np.floor(s.lon).astype(int).astype(str)
    bl=s.blk.unique(); g={b:s.index[s.blk==b].to_numpy() for b in bl}; rng=np.random.RandomState(42); e=[]
    for _ in range(nboot):
        idx=np.concatenate([g[b] for b in rng.choice(bl,len(bl),replace=True)])
        r,_=pspear(s.loc[idx],y,x,ctrl)
        if not np.isnan(r): e.append(r)
    return [round(float(np.nanpercentile(e,2.5)),4), round(float(np.nanpercentile(e,97.5)),4)]

lan = pd.read_csv(f"{BP}/data/lst_lake_annual_landsat.csv.gz",
                  usecols=["Hylak_id","year","st_day_mean_K"])
lan = lan[(lan.year>=2010)&(lan.year<=2024)]
era = pd.read_csv(f"{BP}/data/era5_lake_annual.csv.gz",
                  usecols=["Hylak_id","year","value_mean_air_temp_K"])
era = era[(era.year>=2010)&(era.year<=2024)]
m = lan.merge(era, on=["Hylak_id","year"]).dropna()
sL, sA = slopes(m,"st_day_mean_K"), slopes(m,"value_mean_air_temp_K")
t = pd.concat([sL,sA],axis=1).dropna(); t.columns=["trend_STday","trend_Tair"]; t["excess"]=t.trend_STday-t.trend_Tair
att = pd.read_csv(f"{BP}/data/lake_attributes.csv")[["Hylak_id","Lake_area","Depth_avg","lat","lon"]]
snap = pd.read_csv(f"{BP}/data/glsui_5ring_snapshot.csv", usecols=["Hylak_id","buffer_m","glsui"])
g1k = snap[snap.buffer_m==1000][["Hylak_id","glsui"]]
t = t.reset_index().merge(att,on="Hylak_id").merge(g1k,on="Hylak_id").dropna(subset=["excess","glsui","Lake_area","Depth_avg","lat"])
al=t.lat.abs(); t["zone"]=np.select([al<23.5,(al>=23.5)&(al<40),(al>=40)&(al<60),al>=60],
                                    ["tropical","subtropical","temperate","boreal"],default="other")
t["logarea"]=np.log10(t.Lake_area)

res={"sensor":"Landsat 30 m DAYTIME ST","window":"2010-2024","n_total":int(len(t)),
     "note":"MODIS 1km NIGHT gave tropical partial rho = +0.28 (survives purity+sampling)"}
for z in ["tropical","subtropical","temperate","boreal"]:
    s=t[t.zone==z]
    if len(s)<50: continue
    a=s[["trend_STday","trend_Tair"]].dropna()
    slope=np.linalg.lstsq(np.column_stack([a.trend_Tair,np.ones(len(a))]),a.trend_STday,rcond=None)[0][0]
    r,n=pspear(s,"excess","glsui",["logarea","Depth_avg"])
    res[z]={"n":int(len(s)),"mean_trend_STday_K_yr":round(float(s.trend_STday.mean()),4),
            "mean_trend_Tair_K_yr":round(float(s.trend_Tair.mean()),4),
            "lake_vs_air_slope":round(float(slope),3),
            "partial_rho_excess_vs_GLSUI":round(r,4),
            "ci95":block_ci(s,"excess","glsui",["logarea","Depth_avg"]) if n>50 else None}

# sensor agreement: MODIS-night excess vs Landsat-day excess, per lake (tropical)
try:
    mod = pd.read_csv(f"{OUT}/trend_lake_vs_air_urbanization_perlake.csv.gz",
                      usecols=["Hylak_id","zone","excess"]).rename(columns={"excess":"excess_modis_night"})
    j = t[["Hylak_id","excess"]].rename(columns={"excess":"excess_landsat_day"}).merge(
        mod, on="Hylak_id")
    jt = j[j.zone=="tropical"].dropna()
    from scipy.stats import spearmanr
    rho,_=spearmanr(jt.excess_modis_night, jt.excess_landsat_day)
    res["sensor_agreement_tropical"]={"n":int(len(jt)),
        "spearman_MODISnight_vs_Landsatday_excess":round(float(rho),4)}
except Exception as ex:
    res["sensor_agreement_tropical"]={"error":str(ex)}

json.dump(res, open(f"{OUT}/trend_landsat_daytime_tropical.json","w"), indent=2)
print(json.dumps(res, indent=2))
