#!/usr/bin/env python3
"""Paired analysis of the v10 main runs (balanced and natural priors).
Unit of generalisation = dataset (6). Seeds are averaged first; seed CIs are reported per dataset only."""
import numpy as np, pandas as pd
from scipy import stats
DS=["CICIDS2017","Edge_IIoTset","TON_IoT","UNSW_NB15","IoT23","MQTTset"]; ROPE=0.01
FAIR=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
PAIRS=[("Label timing: interleaved - fair (PWPAE)","PWPAE-interleaved","PWPAE-fair"),
 ("Guard leak: leaky - disjoint","CADENCE-R-leaky","CADENCE-R"),("Guard value: CADENCE-R - ER-XGB","CADENCE-R","ER-XGB"),
 ("Guard value: CADENCE-H - H-ng","CADENCE-H","CADENCE-H-ng"),("Guard value (no buffer): B - Naive","CADENCE-B","Naive-XGB"),
 ("Rehearsal: CADENCE-R - CADENCE-B","CADENCE-R","CADENCE-B"),("Rehearsal: ER-XGB - Naive","ER-XGB","Naive-XGB"),
 ("Gate - fixed w=0.3","CADENCE-H","FixW-0.3"),("Gate - fixed w=0.5","CADENCE-H","FixW-0.5"),("Gate - hard selection","CADENCE-H","HardSel"),
 ("Gate - DWM","CADENCE-H","DWM"),("Gate - batch expert (R)","CADENCE-H","CADENCE-R"),("Gate - online expert (ARF)","CADENCE-H","ARF"),
 ("Gate - CADENCE-B","CADENCE-H","CADENCE-B"),("Retention gate: HR - H","CADENCE-HR","CADENCE-H")]
def bsr(d,rope=ROPE,n=20000,s=0.5,seed=0):
    """Bayesian signed-rank test (Benavoli et al.), prior pseudo-observation at 0. Returns P(left),P(rope),P(right)."""
    r=np.random.default_rng(seed); z=np.r_[0.0,d]; w=r.dirichlet(np.r_[s,np.ones(len(d))],n)
    S=z[:,None]+z[None,:]; L,Rr=(S<-2*rope),(S>2*rope); C=~L&~Rr
    p=np.stack([np.einsum('ni,ij,nj->n',w,M.astype(float),w) for M in (L,C,Rr)],1); k=p.argmax(1)
    return [(k==i).mean() for i in range(3)]
for f in ["main_balanced","main_natural"]:
    d=pd.read_csv(f"../results_v10/{f}.csv"); p=d.groupby(["method","dataset","seed"])[["f1","ret_hist"]].mean()
    print("\n"+"="*30,f,"="*30)
    for met in ["f1","ret_hist"]:
        rows=[]
        for name,a,b in PAIRS:
            x=(p.loc[a][met]-p.loc[b][met]).unstack(0)[DS]; m=x.mean(); ci=stats.t.ppf(.975,9)*x.std(ddof=1)/np.sqrt(10)
            L,C,Rg=bsr(m.values); rows.append([name]+[("%+.3f"%m[k])+("*" if abs(m[k])>ci[k] else " ") for k in DS]+["%+.3f"%m.mean(),"%d/6"%(m>0).sum(),"%.2f/%.2f/%.2f"%(L,C,Rg)])
        print("\n--",met,"paired difference (* = 95% seed CI excludes 0); last col P(worse/equal within .01/better)")
        print(pd.DataFrame(rows,columns=["contrast"]+[k[:7] for k in DS]+["mean",">0","Bayes"]).to_string(index=False))
    M=p.f1.unstack("dataset").groupby("method").mean().loc[FAIR,DS]; rk=M.round(4).rank(ascending=False)
    fr=stats.friedmanchisquare(*[M.loc[m].round(4) for m in FAIR]); print("\nFriedman 14 fair arms x 6 datasets chi2=%.2f p=%.3f"%fr)
    print(rk.mean(axis=1).sort_values().round(2).to_dict())
    g=d[d.accepted.notna()]; print("accept rate:",g.assign(a=g.accepted.astype(str).eq("True")).groupby("method").a.agg(["mean","sum","count"]).round(3).to_dict("index"))
    h=d[d.method=="CADENCE-H"]; c=[k for k in d if k.startswith("f1_fix") and k[-2:].isdigit()]; s=h.groupby("dataset")[["f1","f1_hard","f1_B","f1_O"]+c].mean().loc[DS]
    c=[k for k in c if k!="f1_fix50"]; best=s[c].mean().idxmax(); print("best single constant:",best,round(s[best].mean(),4),"gate",round(s.f1.mean(),4)); print("best constant per dataset:",{k:(s.loc[k,c].idxmax()[-2:],round(s.loc[k,c].max(),3)) for k in DS})
    lo=[s.drop(k)[c].mean().idxmax() for k in DS]; print("leave-one-dataset-out constant:",[x[-2:] for x in lo],"mean F1",round(np.mean([s.loc[k,x] for k,x in zip(DS,lo)]),4))
o=pd.read_csv("../results/results_main_12arms.csv"); n=pd.read_csv("../results_v10/main_balanced.csv"); n=n[n.seed.isin([42,123,456])]
a=o.groupby(["method","dataset"])[["f1","ret_hist"]].mean(); b=n.groupby(["method","dataset"])[["f1","ret_hist"]].mean(); x=(b-a).dropna()
print("\nPreprocessing-leak fix, v10 - v4 on the same 3 seeds: f1 mean %+.4f max|.| %.4f ; ret mean %+.4f max|.| %.4f"%(x.f1.mean(),x.f1.abs().max(),x.ret_hist.mean(),x.ret_hist.abs().max())); print(x.f1.abs().sort_values(ascending=False).head(6).round(3).to_dict())
q=o.groupby(["method","dataset"]).f1.mean().unstack(); w=n.groupby(["method","dataset"]).f1.mean().unstack()
for nm,A,B in PAIRS:
    if A in q.index and B in q.index: print("%-42s v4 %+.3f  v10(3 seeds) %+.3f"%(nm,(q.loc[A]-q.loc[B]).mean(),(w.loc[A]-w.loc[B]).mean()))
