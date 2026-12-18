"""Evening status figure (13 Dec 2026): % arriving < 300k and median miss per setup, plus the spread curve.
Reads the CSVs in docs/review/artifacts/margin-chip-aware/; baseline rows are hard-coded from key-notes.md."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os; ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..","..")); A=os.path.join(ROOT,"docs","review","artifacts","margin-chip-aware")+"/"
sc=pd.read_csv(A+"cloud_m110_spreadcurve.csv"); sc=sc[sc.chip!=-1]; sc["s"]=sc.device_sigma.astype(float)
hw=pd.read_csv(A+"cs_m110_hwmap.csv"); hw=hw[hw.chip.astype(str)!="-1"]
rq=pd.read_csv(A+"cloud_m110_rq3.csv").drop_duplicates(["arm","wer_mean","protect_top_slices","chip"])
j=pd.read_csv(A+"rq_m110_chipfine_005_jane.csv")
def g(d): return 100*d.pct_arrived.mean(), d.pos_km_median.median()
def jg(st,rn,nr):
    x=j[(j.stage==st)&(j.read_noise==rn)&(j.n_reads==nr)]; return x.pct_arrived.mean(), x.median_km.median()
rows=[("Baseline (no margin)", "Float net", 88.5, 134.5e3),
      ("Baseline (no margin)", "Clean 14-bit chip", 12.5, 534e3),
      ("10% time margin", "Float net", 100, 6.1e3),
      ("10% time margin", "Ideal 8-bit chip", *g(sc[(sc.s==0.0001)].iloc[:0]) ) if False else ("10% time margin","Ideal 8-bit chip",100,136.8e3),
      ("Device spread (uncalibrated)", "0.01% spread", *g(sc[sc.s==0.0001])),
      ("Device spread (uncalibrated)", "0.02% spread", *g(sc[sc.s==0.0002])),
      ("Device spread (uncalibrated)", "0.05% spread", *g(sc[sc.s==0.0005])),
      ("Device spread (uncalibrated)", "0.5% spread", *g(sc[sc.s==0.005])),
      ("Per-chip calibration, 0.5% spread", "No read noise", *jg("after",0.0,1)),
      ("Per-chip calibration, 0.5% spread", "0.5% read noise, 16 reads", *jg("after",0.005,16)),
      ("Per-chip calibration, 0.5% spread", "0.5% read noise, 1 read", *jg("after",0.005,1)),
      ("Converters (no spread)", "ADC 12, ideal DAC", *g(hw[(hw.read_noise=="0.0")&(hw.adc_bits.astype(str)=="12")&(hw.dac_bits.astype(str)=="none")])),
      ("Converters (no spread)", "ADC 12, DAC 10", *g(hw[(hw.read_noise=="0.0")&(hw.adc_bits.astype(str)=="12")&(hw.dac_bits.astype(str)=="10")])),
      ("Write errors (WER 1e-5)", "No protection", *g(rq[(rq.wer_mean==1e-5)&(rq.protect_top_slices==0)])),
      ("Write errors (WER 1e-5)", "Protect top slice", *g(rq[(rq.wer_mean==1e-5)&(rq.protect_top_slices==1)])),
]
for r in rows: print(r)
fig,(ax,ax2)=plt.subplots(1,2,figsize=(15,9),gridspec_kw=dict(width_ratios=[1.6,1],wspace=0.3))
ylab=[];y=[];yy=0;prev=None;heads=[]
for grp,lab,p,m in rows:
    if grp!=prev: yy+=0.7; heads.append((yy,grp)); yy+=1; prev=grp
    y.append(yy); ylab.append(lab); yy+=1
y=np.array(y); pct=np.array([r[2] for r in rows]); med=np.array([r[3] for r in rows])
col=["#2a7fbf" if p>=95 else ("#9fc3e3" if p>=50 else "#c9ced6") for p in pct]
ax.barh(y,pct,color=col,height=0.72)
for yi,p,m in zip(y,pct,med):
    mt=f"{m/1e6:.1f}M km" if m>=1e6 else f"{m/1e3:.0f}k km"
    ax.text(max(p,0)+1.5,yi,f"{p:.0f}%  ·  median {mt}",va="center",fontsize=9.5,color="#222")
for hy,h in heads: ax.text(-2,hy,h,fontsize=10.5,fontweight="bold",ha="right",va="center",color="#111")
ax.set_yticks(y); ax.set_yticklabels(ylab,fontsize=9.5); ax.invert_yaxis()
ax.set_xlim(0,135); ax.set_xticks([0,25,50,75,100]); ax.set_xlabel("% of flights arriving (miss < 300,000 km)")
ax.axvline(95,color="#888",ls=":",lw=1); ax.text(95,y.max()+1.3,"95%",ha="center",fontsize=8,color="#666")
for s in ["top","right"]: ax.spines[s].set_visible(False)
ax.set_title("Closed-loop results per setup (8-bit chip-aware margin net unless noted)",fontsize=11.5,loc="left")
# spread curve
c=sc.groupby("s").agg(arr=("pct_arrived","mean"),lo=("pct_arrived","min"),hi=("pct_arrived","max")).reset_index()
ax2.plot(c.s*100,c.arr*100,"-o",color="#2a7fbf",lw=2,ms=6,label="Uncalibrated (10 chips)")
ax2.scatter(c.s*100,c.arr*100,s=0)
cal=jg("after",0.0,1)[0]
ax2.plot([0.5],[cal],"D",color="#d9822b",ms=9,label="Per-chip calibrated (4 chips)")
ax2.annotate(f"{cal:.0f}%",(0.5,cal),textcoords="offset points",xytext=(-30,-4),fontsize=9.5,color="#d9822b")
ax2.set_xscale("log"); ax2.set_xlabel("Device spread (% of cell conductance, log scale)"); ax2.set_ylabel("% of flights arriving")
ax2.set_ylim(-3,112); ax2.set_xticks([0.01,0.02,0.05,0.1,0.2,0.5]); ax2.set_xticklabels(["0.01","0.02","0.05","0.1","0.2","0.5"]); ax2.grid(alpha=.25)
for s in ["top","right"]: ax2.spines[s].set_visible(False)
ax2.legend(frameon=False,fontsize=9.5,loc="upper center")
ax2.set_title("The spread limit, and calibration",fontsize=11.5,loc="left")
fig.text(0.01,0.01,"Each flight succeeds if final position miss < 300,000 km. 100 held-out flights per chip. Sources: docs/review/artifacts/margin-chip-aware/ (cloud, jane, codespace, 13 Dec 2026); baseline rows from key-notes.md.",fontsize=8,color="#555")
plt.savefig(os.path.join(ROOT,"docs","review","figures","2026-12-13-status-evening.png"),dpi=160,bbox_inches="tight")
