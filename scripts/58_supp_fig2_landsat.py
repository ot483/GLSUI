#!/usr/bin/env python3
"""58_supp_fig2_landsat.py: Supplementary Fig. 2, Landsat 30 m vs MODIS 1 km daytime
cross-validation. Panel a: Landsat-vs-MODIS daytime-climatology agreement by lake size.
Panel b: daytime partial rho (5-ring GLSUI, 1 km ring) by sensor and stratum.
Reads the outputs of 24_landsat_modis_agreement.py. Same style as 36_restyle_all_figs.py,
from which this block was extracted (round 3) so it can be rerun on its own."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parents[1]
A = P/"results"; FT = P/"figures"
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#8a8a8a"
plt.rcParams.update({"figure.dpi":200,"font.size":9,"font.family":"sans-serif",
    "axes.grid":True,"grid.alpha":0.13,"grid.linewidth":0.6,"axes.spines.top":False,
    "axes.spines.right":False,"axes.titlesize":11,"axes.titleweight":"bold","savefig.bbox":"tight"})
def L(ax,c): ax.set_title(c, loc="left")
# ---------- ED1: Landsat cross-val ----------
ag=pd.read_csv(A/"landsat_modis_agreement_2010_2024.csv").set_index("subset")
lp=pd.read_csv(A/"landsat_partial_r_2010_2024.csv").set_index(["stratum","sensor"])
fig,(a,b)=plt.subplots(1,2,figsize=(10.5,4.4))
bins=["area[1,3)","area[3,10)","area[10,100)","area[100,inf)"]; blab=["1-3","3-10","10-100","100+"]
a.bar(blab,[ag.loc[x,"pearson"] for x in bins],color=BLUE,width=0.62)
a.axhline(ag.loc["all","pearson"],color=GREY,ls="--",lw=1.1); a.set_ylim(0,0.9)
a.set_ylabel("Pearson r (Landsat vs MODIS)"); a.set_xlabel("lake area (km²)"); L(a,"a")
a.legend(handles=[Line2D([],[],color=GREY,ls="--",label="all lakes")],loc="upper left",frameon=False,fontsize=8)
strata=[("zone:tropical","tropical"),("zone:subtropical","subtropical"),("area[1,3)","1-3 km²"),
        ("area[3,10)","3-10 km²"),("area[10,100)","10-100 km²"),("area[100,inf)","100+ km²")]
yd=np.arange(len(strata))[::-1]
for yi,(k,l) in zip(yd,strata):
    mm=lp.loc[(k,"modis1km")]; s=lp.loc[(k,"landsat30m")]
    a2=b
    a2.plot([mm.ci_lo,mm.ci_hi],[yi+0.14]*2,"-",color=BLUE,lw=1.6); a2.plot(mm.partial_r,yi+0.14,"o",ms=5,color=BLUE)
    a2.plot([s.ci_lo,s.ci_hi],[yi-0.14]*2,"-",color=ORANGE,lw=1.6); a2.plot(s.partial_r,yi-0.14,"s",ms=5,color=ORANGE)
b.axvline(0,color=GREY,lw=0.8); b.set_yticks(yd); b.set_yticklabels([s[1] for s in strata]); b.set_xlim(-0.42,0.3)
b.set_xlabel("partial ρ, daytime"); L(b,"b")
b.legend(handles=[Line2D([],[],color=BLUE,marker="o",lw=1.6,label="MODIS 1 km"),
                  Line2D([],[],color=ORANGE,marker="s",lw=1.6,label="Landsat 30 m")],loc="lower right",frameon=False,fontsize=8)
fig.savefig(FT/"fig_landsat_crossval.png"); plt.close(fig); print("wrote fig_landsat_crossval.png")
