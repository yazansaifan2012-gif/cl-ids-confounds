#!/usr/bin/env python3
"""Additional v10 figures, from ../results_v10/*.csv and (figure streams) the real TON-IoT label sequence."""
src=open("make_paper_v10.py").read().split("# --- figure 1")[0]; exec(src)
import cadence_temporal as T, sys
from matplotlib.colors import ListedColormap
B,Bl,Re,Gr="#1f4e79","#6f9fc8","#c0392b","#b0b7bf"
def save(f,n): f.savefig(OUT+"figs/%s.pdf"%n,bbox_inches="tight"); f.savefig(OUT+"figs/%s.png"%n,dpi=130,bbox_inches="tight"); plt.close(f)
# streams: the same TON-IoT records in four orders (seed 42)
C0=T.load_core("cadence_core.py"); R0=T.load_runner("cadence_runner.py"); R0.remap_paths(C0,sys.argv[1] if len(sys.argv)>1 else "data")
fig,ax=plt.subplots(4,1,figsize=(6.3,1.9),sharex=True)
raw=pd.read_csv(R0._csv_path(C0,C0.DS_CONFIGS["TON_IoT"]),usecols=["type"],encoding="utf-8-sig").type; names=sorted(raw.unique()); cm10=[plt.get_cmap("tab10")(i) for i in [0,1,2,3,4,5,6,8,9]]; it=iter(cm10); col=[(.80,.82,.84,1) if n=="normal" else next(it) for n in names]
for a,(o,l) in zip(ax,[("mixed","Mixed"),("blocksbg_fix","Background"),("blocks_fix","Blocks"),("file","File")]):
    y=np.asarray(T.load_temporal(C0,R0,"TON_IoT",42,hist_frac=.2,order=o)[7]); a.imshow(y[None,:],aspect="auto",cmap=ListedColormap(col),vmin=-.5,vmax=len(names)-.5,interpolation="nearest",extent=(0,8,0,1)); a.set_yticks([.5]); a.set_yticklabels([l]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; [a.axvline(i,c="k",lw=.4) for i in range(1,8)]
ax[-1].set_xlabel("Stage of the stream"); fig.legend([plt.Rectangle((0,0),1,1,fc=c) for c in col],names,ncol=5,fontsize=7,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.13)); save(fig,"streams")
# capture order with the no-change rule
S5=N10; CH={s:summ("chrono_%s.csv"%s)[0] for s in ["balanced","natural"]}
fig,ax=plt.subplots(1,2,figsize=(6.3,1.9),sharey=True); K3=["CICIDS2017","TON_IoT","UNSW_NB15"]
for a,s in zip(ax,["balanced","natural"]):
    for i,k in enumerate(K3):
        f=lambda m:CH[s].loc[m].f1_stage.xs(k+"_chrono",level="dataset").mean(); q=pd.read_csv(Rr+"nochange_%s_chrono.csv"%k); nc=q[(q.sampling==s)&(q.delay==1)].f1.mean(); u,v=f("PWPAE-fair"),f("PWPAE-interleaved"); y=2-i
        a.plot([u,v],[y,y],c=Gr,lw=3,zorder=1); h=[a.scatter(u,y,c=B,s=34,zorder=3),a.scatter(v,y,c=Re,s=34,zorder=3),a.scatter(nc,y,marker="D",fc="white",ec="k",s=28,zorder=2)]
        print("capture",s,k,round(u,3),round(v,3),"no-change",round(nc,3))
    a.set_yticks([2,1,0]); a.set_yticklabels([NM[k] for k in K3]); a.set_xlim(0,1); a.set_ylim(-.5,2.5); a.set_xlabel("Stage-averaged macro-F1\n(%s) %s sampling"%("a" if s=="balanced" else "b",s.capitalize())); a.grid(axis="x",lw=.3)
fig.legend(h,["PWPAE, labels at stage end","PWPAE, immediate labels","No-change rule, immediate labels"],ncol=3,fontsize=7.5,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.08)); fig.tight_layout(); save(fig,"capture")
# SSF: decomposition of the gain
Q=pd.read_csv(Rr+"ssf/ssf_scores.csv"); Q=Q[Q.scaler=="released"]; fig,a=plt.subplots(figsize=(6.3,1.75))
for i,(d,o,l) in enumerate([("nsl","shuffled","NSL-KDD, shuffled"),("nsl","file","NSL-KDD, file order"),("unsw","shuffled","UNSW-NB15, shuffled"),("unsw","file","UNSW-NB15, file order")]):
    q=Q[(Q.data==d)&(Q.order==o)]; g1=q.f1_before-q.f1_frozen; g2=q.f1_after-q.f1_before; a.barh(3-i,g1.mean(),color=B,height=.6,label="Remains when predicting before the update" if i==0 else None); a.barh(3-i,g2.mean(),left=g1.mean(),color=Re,height=.6,label="Added by predicting after the update" if i==0 else None); a.text(g1.mean()+g2.mean()+.001,3-i,"%.0f%%%s"%(100*g2.mean()/(g1+g2).mean(),"" if abs(g2.mean())>ci(g2) else " (not significant)"),va="center",fontsize=8,color=Re)
a.set_yticks([3,2,1,0]); a.set_yticklabels(["NSL-KDD, shuffled","NSL-KDD, file order","UNSW-NB15, shuffled","UNSW-NB15, file order"]); a.set_xlabel("Gain in F1 over the detector that is never updated"); a.set_xlim(0,.07); a.legend(frameon=False,fontsize=7.5,ncol=2,loc="upper center",bbox_to_anchor=(.45,1.27)); fig.tight_layout(); save(fig,"ssf")
# rankings under both scores
F=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
LB=dict(zip(F,["Static","Batch","Batch+Guard","Batch+Replay","Batch+Replay+Guard","ARF","PWPAE","Gate","Gate, no guard","DWM","Fixed 0.3","Fixed 0.5","Hard selection","Retention gate"])); hl={"CADENCE-R":B,"ARF":Re,"CADENCE-H":"#d68910"}
fig,ax=plt.subplots(1,3,figsize=(6.3,3.0))
for a,k,t in zip(ax,K3,"abc"):
    q=CH["balanced"].xs(k+"_chrono",level="dataset").groupby("method")[["f1_stage","pooled"]].mean().loc[F].round(4); r=q.rank(ascending=False,method="first"); tau=stats.kendalltau(q.f1_stage,q.pooled).statistic
    for m in F: a.plot([0,1],r.loc[m],"-o",c=hl.get(m,Gr),lw=1.8 if m in hl else .8,ms=3.5,zorder=3 if m in hl else 1)
    a.set_xticks([0,1]); a.set_xticklabels(["Stage\naverage","Whole\nstream"],fontsize=8); a.set_xlim(-.15,1.15); a.set_ylim(14.6,.4); a.set_yticks([1,5,10,14]); a.set_xlabel("(%s) %s\nKendall %.2f"%(t,NM[k],tau)); print("rank",k,{LB[m]:r.loc[m].astype(int).tolist() for m in hl},round(tau,2))
ax[0].set_ylabel("Rank (1 = best)"); fig.legend([plt.Line2D([],[],c=c,marker="o",ms=4) for c in list(hl.values())+[Gr]],["Batch+Replay+Guard","ARF","Gate","Other configurations"],ncol=4,fontsize=7.5,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.05)); fig.tight_layout(); save(fig,"ranks")
# opposite conclusions on identical records
OO={o:summ("order_%s.csv"%o)[0] for o in ["mixed","blocksbg_fix","blocksbg"]}; fig,ax=plt.subplots(1,3,figsize=(6.3,2.4),sharey=True)
for a,(o,l) in zip(ax,[("mixed","(a) Mixed order"),("blocksbg_fix","(b) Blocks, known attacks"),("blocksbg","(c) Blocks, new attacks")]):
    for j,(met,c,ml) in enumerate([("f1_stage",Re,"Stage-averaged macro-F1"),("pooled",B,"Whole-stream macro-F1")]):
        x=(OO[o].loc["CADENCE-R"][met]-OO[o].loc["ARF"][met]).unstack(0)[DS]; a.bar(np.arange(6)+(j-.5)*.36,x.mean(),.34,yerr=[ci(x[k]) for k in DS],color=c,label=ml,error_kw=dict(lw=.8,capsize=2))
    a.axhline(0,c="k",lw=.6); a.set_xticks(range(6)); a.set_xticklabels([NM[k] for k in DS],rotation=40,ha="right",fontsize=7.5); a.set_xlabel(l)
ax[0].set_ylabel("Batch+Replay+Guard\nminus ARF"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=2,fontsize=7.5,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.06)); fig.tight_layout(); save(fig,"flip")
