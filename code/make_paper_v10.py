#!/usr/bin/env python3
"""Figures and LaTeX tables of the v10 paper, generated from ../results_v10/*.csv only."""
src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":9,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
N5=[42,123,456,789,1011]; N10=N5+[1213,1415,1617,1819,2021]; OUT="../paper_out/"; import os; os.makedirs(OUT+"figs",exist_ok=True)
NM={"CICIDS2017":"CICIDS2017","Edge_IIoTset":"Edge-IIoTset","TON_IoT":"TON-IoT","UNSW_NB15":"UNSW-NB15","IoT23":"IoT-23","MQTTset":"MQTTset"}
ci=lambda x: stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def st(x,star=True): return "$%+.3f$%s"%(x.mean(),"$^{*}$" if star and abs(x.mean())>ci(x) else "")
def bst(x): s=st(x).replace("$$^{*}$","^{*}$"); return "$\\mathbf{%+.3f}^{*}$"%x.mean() if "*" in s and abs(x.mean())>=.05 else s
def tab(name,s): open(OUT+name,"w",newline="\n").write(s); print("\n%",name); print(s)
# --- figure 1: delay versus frequency
S5=N5; R={(K,0):summ("timing_gran_K%d.csv"%K)[0] for K in [1,2,4,8,16]}; R.update({(8,L):summ("timing_delay_L%d.csv"%L)[0] for L in [1,2,4,8]})
fig,ax=plt.subplots(1,2,figsize=(6.3,2.5),sharey=True)
for a,(G,lab) in zip(ax,[(DS[:3],"(a) Streams with attack blocks"),(DS[3:],"(b) Streams with mixed classes")]):
    for m,c,l in [("ARF","#c0392b","ARF"),("CADENCE-R","#1f4e79","Batch+Replay+Guard")]:
        f=lambda k:R[k].loc[m].pooled.unstack(0)[G].mean().mean()
        A=[(8,L) for L in [0,1,2,4,8]]; B=[(K,0) for K in [16,8,4,2,1]]; d=lambda k:(k[1]+.5)/k[0]
        a.plot([d(k) for k in A],[f(k) for k in A],"-o",c=c,ms=4,lw=1.3,label=l+", 8 updates per stage"); a.plot([d(k) for k in B],[f(k) for k in B],"--s",c=c,ms=4,lw=1,mfc="white",label=l+", 16 to 1 updates")
    a.set_xlabel("Mean label delay (stages)\n"+lab); a.set_ylim(0,1)
ax[0].set_ylabel("Whole-stream macro-F1"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=2,fontsize=7.5,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.1)); fig.tight_layout(); fig.savefig(OUT+"figs/delay.pdf",bbox_inches="tight"); fig.savefig(OUT+"figs/delay.png",dpi=130,bbox_inches="tight")
rows=""
for m,l in [("ARF","ARF"),("PWPAE-fair","PWPAE"),("CADENCE-R","Batch+Replay+Guard"),("CADENCE-H","Gate")]:
    v=[]
    for a,b in [((8,8),(8,0)),((8,4),(1,0))]:
        x=(R[a].loc[m].pooled-R[b].loc[m].pooled).unstack(0); v+=[st(x[g].mean(axis=1)) for g in (DS[:3],DS[3:])]
    rows+=l+" & "+" & ".join(v)+"\\\\\n"
tab("tab_timing.tex",rows)
# --- figure 2: controlled orders
S5=N10; O={o:summ("order_%s.csv"%o)[0] for o in ["mixed","blocksbg_fix","blocks_fix","blocksbg","blocks"]}   # *_fix: same initial set and same evaluated records as mixed
fig,a=plt.subplots(figsize=(6.3,2.4))
for i,(o,c,l) in enumerate([("mixed","#b0b7bf","Mixed"),("blocksbg_fix","#6f9fc8","Blocks with background traffic"),("blocks_fix","#1f4e79","Blocks")]):
    x=(O[o].loc["PWPAE-interleaved"].pooled-O[o].loc["PWPAE-fair"].pooled).unstack(0)[DS]; a.bar(np.arange(6)+(i-1)*.27,x.mean(),.25,yerr=[ci(x[k]) for k in DS],color=c,label=l,error_kw=dict(lw=.8,capsize=2))
a.axhline(0,c="k",lw=.6); a.set_xticks(range(6)); a.set_xticklabels([NM[k] for k in DS],fontsize=8); a.set_ylabel("Gain from\nimmediate labels"); a.legend(frameon=False,fontsize=7.5,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.18)); fig.tight_layout(); fig.savefig(OUT+"figs/order.pdf",bbox_inches="tight"); fig.savefig(OUT+"figs/order.png",dpi=130,bbox_inches="tight")
print("per-stage level PWPAE immediate:",{o:O[o].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean()[DS].round(3).to_dict() for o in O})
rows=""
for n,a_,b_ in [("Batch+Replay+Guard $-$ ARF","CADENCE-R","ARF"),("Gate $-$ Batch+Replay+Guard","CADENCE-H","CADENCE-R"),("Batch+Replay+Guard $-$ Batch+Guard","CADENCE-R","CADENCE-B")]:
    for met,ml in [("f1_stage","stage"),("pooled","stream")]:
        for o,ol in [("mixed","mixed"),("blocksbg_fix","blocks, known"),("blocksbg","blocks, new")]:
            x=(O[o].loc[a_][met]-O[o].loc[b_][met]).unstack(0)[DS]; rows+=(n if (met,o)==("f1_stage","mixed") else "")+" & "+(ml if o=="mixed" else "")+" & "+ol+" & "+" & ".join(bst(x[k]) for k in DS)+"\\\\\n"
    rows+="\\midrule\n"
tab("tab_mech.tex",rows.rsplit("\\midrule\n",1)[0])
# --- capture order
C={s:summ("chrono_%s.csv"%s)[0] for s in ["balanced","natural"]}; rows=""
for k in ["CICIDS2017","TON_IoT","UNSW_NB15"]:
    for s in ["balanced","natural"]:
        g=lambda m,met:C[s].loc[m][met].xs(k+"_chrono",level="dataset"); v=[]
        for met in ["pooled","f1_stage"]: a_,b_=g("PWPAE-interleaved",met),g("PWPAE-fair",met); v+=["%.3f"%b_.mean(),"%.3f"%a_.mean(),st(a_-b_)]
        rows+=(NM[k] if s=="balanced" else "")+" & "+s+" & "+" & ".join(v)+"\\\\\n"
tab("tab_capture.tex",rows)
# --- agreement of rankings
F=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
M={"balanced":summ("main_balanced_cm.csv")[0],"natural":summ("main_natural_cm.csv")[0]}
def tau(o,k): q=o.xs(k,level="dataset").groupby("method")[["f1_stage","pooled"]].mean().loc[F].round(4); return "$%.2f$"%stats.kendalltau(q.f1_stage,q.pooled).statistic
rows=""
for k in DS: rows+=NM[k]+" & "+" & ".join([tau(M[s],k) for s in ["balanced","natural"]]+[tau(C[s],k+"_chrono") if k in ("CICIDS2017","TON_IoT","UNSW_NB15") else "--" for s in ["balanced","natural"]])+"\\\\\n"
tab("tab_tau.tex",rows.replace("--","n/a"))
Q=pd.read_csv(Rr+"ssf/ssf_scores.csv"); rows=""
for d,dl in [("nsl","NSL-KDD"),("unsw","UNSW-NB15")]:
    for o,ol in [("shuffled","shuffled, as released"),("file","file order")]:
        q=Q[(Q.data==d)&(Q.order==o)&(Q.scaler=="released")]; x=q.f1_after-q.f1_before; rows+=(dl if o=="shuffled" else "")+" & "+ol+" & %.3f & %.3f & %.3f & %s & %.0f\\%%\\\\\n"%(q.f1_frozen.mean(),q.f1_before.mean(),q.f1_after.mean(),st(x),100*x.mean()/(q.f1_after-q.f1_frozen).mean())
tab("tab_ssf.tex",rows)
