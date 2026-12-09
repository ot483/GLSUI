#!/usr/bin/env python3
"""
32_insitu_validation.py - validate MODIS LST against in-situ buoy water temp.

Matches each clear-sky MOD11A1 overpass (Terra, day ~10:30 / night ~22:30
local solar) at a Great Lakes buoy pixel to the nearest hourly NDBC water-
temperature reading within +/-MATCH_MIN minutes, then regresses MODIS LST
(skin) vs in-situ WTMP (bulk ~1 m). Reports R^2, slope, RMSE and mean bias
(MODIS - in-situ; expect a small negative 'cool-skin' bias, larger at night),
split by day/night, per-station and pooled.

Inputs:
  data/ndbc_wtmp_hourly.csv.gz   (station,time_utc,wtmp_c)
  data/mod11a1_buoy_daily.csv.gz
  data/ndbc_station_hylak.csv
Outputs:
  results/insitu_validation_matchups.csv.gz
  results/insitu_validation_summary.{csv,json}
  figures/fig_insitu_validation.{png,pdf}
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
INSITU = ROOT/"data/ndbc_wtmp_hourly.csv.gz"
MODIS  = ROOT/"data/mod11a1_buoy_daily.csv.gz"
STMETA = ROOT/"data/ndbc_station_hylak.csv"
OUTDIR = ROOT/"results"
FIGDIR = ROOT/"figures"
MATCH_MIN = 60          # +/- minutes for in-situ match to overpass
MAX_QA_ERR = 1          # keep LST err class <=1 (<=2 K)
MONTHS = range(5, 12)   # ice-free May-November

COORDS = {
 "45001":(48.061,-87.793),"45004":(47.583,-86.586),"45006":(47.335,-89.793),
 "45002":(45.344,-86.411),"45007":(42.674,-87.026),"45003":(45.351,-82.84),
 "45008":(44.283,-82.416),"45005":(41.677,-82.398),"45012":(43.621,-77.401),
}

def ols(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]
    n=len(x)
    if n<10: return dict(n=n, r2=np.nan, slope=np.nan, intercept=np.nan, rmse=np.nan, bias=np.nan, mae=np.nan)
    A=np.vstack([x,np.ones_like(x)]).T
    (slope,intercept),_,_,_=np.linalg.lstsq(A,y,rcond=None)
    pred=slope*x+intercept
    ss_res=np.sum((y-pred)**2); ss_tot=np.sum((y-np.mean(y))**2)
    r2=1-ss_res/ss_tot if ss_tot>0 else np.nan
    return dict(n=int(n), r2=float(r2), slope=float(slope), intercept=float(intercept),
                rmse=float(np.sqrt(np.mean((y-x)**2))),
                bias=float(np.mean(y-x)),   # y - x = MODIS - in-situ
                mae=float(np.mean(np.abs(y-x))),
                pearson=float(np.corrcoef(x,y)[0,1]))

def main():
    ins=pd.read_csv(INSITU, dtype={"station":str}, parse_dates=["time_utc"])
    ins["time_utc"]=pd.to_datetime(ins["time_utc"], utc=True)
    ins=ins.sort_values("time_utc")
    mod=pd.read_csv(MODIS, dtype={"station":str})
    mod["date"]=pd.to_datetime(mod["date"])
    mod=mod[mod.date.dt.month.isin(MONTHS)]
    # Terra and Aqua are separate rows on the same date (no sensor column), so every overpass is
    # kept as its own observation; only adjacent-tile duplicates (same period and view time) are merged.
    obs=[]
    for per,c,vt,qa in (("day","lst_day_K","day_view_time_h","qa_day_err"),
                        ("night","lst_night_K","night_view_time_h","qa_night_err")):
        s=mod[["station","date",c,vt,qa]].dropna(subset=[c,vt]).rename(columns={c:"lstk",vt:"vt",qa:"qa"})
        s["vt"]=s.vt.round(1); s["period"]=per
        obs.append(s.groupby(["station","date","period","vt"], as_index=False).agg(lstk=("lstk","mean"), qa=("qa","max")))
    mod=pd.concat(obs, ignore_index=True)

    rows=[]
    for st,(lat,lon) in COORDS.items():
        msub=mod[mod.station==st]
        isub=ins[ins.station==st].copy()
        if len(isub)==0 or len(msub)==0: continue
        isub=isub.set_index("time_utc")["wtmp_c"]
        utc_off=lon/15.0   # local_solar = utc + lon/15 ; utc = solar - lon/15
        for _,r in msub.iterrows():
            for per,lstk,vt,qa in ((r.period,r.lstk,r.vt,r.qa),):
                if np.isfinite(qa) and qa>MAX_QA_ERR: continue
                # overpass UTC = solar_time - lon/15 (hours); the file date is a UTC day, so an
                # overpass that would fall past its end (Terra night, ~22:30 solar) belongs to the previous evening
                h=vt-utc_off
                if h>=24: h-=24
                t_utc=r.date.tz_localize("UTC")+pd.to_timedelta(h, unit="h")
                lo=t_utc-pd.Timedelta(minutes=MATCH_MIN); hi=t_utc+pd.Timedelta(minutes=MATCH_MIN)
                win=isub.loc[lo:hi]
                if len(win)==0: continue
                # nearest in time
                nearest_idx=(win.index-t_utc).map(lambda d: abs(d.total_seconds())).argmin()
                wtmp=float(win.iloc[nearest_idx])
                rows.append(dict(station=st, lake_lat=lat, lake_lon=lon, date=r.date,
                                 period=per, modis_lst_C=lstk-273.15, insitu_wtmp_C=wtmp,
                                 overpass_utc=t_utc, dt_min=float(abs((win.index[nearest_idx]-t_utc).total_seconds())/60)))
    mu=pd.DataFrame(rows)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    mu.to_csv(OUTDIR/"insitu_validation_matchups.csv.gz", index=False, compression="gzip")
    print(f"matchups: {len(mu)}  (day={ (mu.period=='day').sum() }, night={ (mu.period=='night').sum() })")

    summ={}
    for per in ("day","night","both"):
        sub=mu if per=="both" else mu[mu.period==per]
        s=ols(sub.insitu_wtmp_C, sub.modis_lst_C)   # MODIS (y) regressed on in-situ (x); fixed round 3, was reversed
        s["bias_modis_minus_insitu"]=float(np.mean(sub.modis_lst_C - sub.insitu_wtmp_C)) if len(sub) else np.nan
        summ[per]=s
        print(f"[{per:5s}] n={s['n']:6d} R2={s['r2']:.3f} slope={s['slope']:.3f} "
              f"RMSE={s['rmse']:.2f}C  bias(MODIS-insitu)={s['bias_modis_minus_insitu']:+.2f}C")
    # per station (night)
    perstation={}
    for st in COORDS:
        sub=mu[(mu.station==st)&(mu.period=='night')]
        perstation[st]=ols(sub.modis_lst_C, sub.insitu_wtmp_C)
    summ["per_station_night"]=perstation
    pd.DataFrame({k:v for k,v in summ.items() if k in ("day","night","both")}).T.to_csv(OUTDIR/"insitu_validation_summary.csv")
    json.dump(summ, open(OUTDIR/"insitu_validation_summary.json","w"), indent=2)

    # figure
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        FIGDIR.mkdir(parents=True, exist_ok=True)
        fig,axs=plt.subplots(1,2,figsize=(11,5.2))
        for ax,per,col in ((axs[0],"day","#d1495b"),(axs[1],"night","#1f6f8b")):
            sub=mu[mu.period==per]
            ax.scatter(sub.insitu_wtmp_C, sub.modis_lst_C, s=4, alpha=0.15, c=col, edgecolors="none")
            lims=[-2,30]; ax.plot(lims,lims,"k--",lw=1,label="1:1")
            s=summ[per]
            if np.isfinite(s["slope"]):
                xx=np.array(lims); ax.plot(xx, s["slope"]*xx+s["intercept"], c="k", lw=1.5,
                    label=f"fit (slope={s['slope']:.2f})")
            ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
            ax.set_xlabel("In-situ water temp (°C, ~1 m)"); ax.set_ylabel("MODIS LST (°C, skin)")
            ax.set_title(f"{per.capitalize()} (Terra and Aqua, May-Nov)\nn={s['n']:,}  R²={s['r2']:.2f}  "
                         f"RMSE={s['rmse']:.2f} °C  bias={s['bias_modis_minus_insitu']:+.2f} °C")
            ax.legend(loc="upper left", fontsize=8)
        fig.suptitle("MODIS LST vs in-situ water temperature at 9 offshore Great Lakes buoys, 2010-2022", fontsize=11)
        fig.tight_layout()
        fig.savefig(FIGDIR/"fig_insitu_validation.png", dpi=200)
        fig.savefig(FIGDIR/"fig_insitu_validation.pdf")
        print("figure ->", FIGDIR/"fig_insitu_validation.png")
    except Exception as e:
        print("figure failed:", e)

if __name__=="__main__":
    main()
