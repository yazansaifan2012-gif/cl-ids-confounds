#!/usr/bin/env python3
"""Guard, label and label-delay runs. f1_stage = mean per-stage macro-F1 (comparable across chunk counts);
pooled = macro-F1 of the confusion matrix summed over the stream (classes present in the truth); acc = accuracy."""
import numpy as np, pandas as pd
from scipy import stats
DS=["CICIDS2017","Edge_IIoTset","TON_IoT","UNSW_NB15","IoT23","MQTTset"]; S5=[42,123,456,789,1011]; Rr="../results_v10/"
def cm(s): return np.array([[int(v) for v in r.split()] for r in s.split("|")])
def pooled(s):
    c=sum(cm(x) for x in s); tp=np.diag(c); den=c.sum(0)+c.sum(1); k=c.sum(1)>0; return float(np.mean(2*tp[k]/np.maximum(den[k],1))), tp.sum()/c.sum()
def summ(f):
    d=pd.read_csv(Rr+f,low_memory=False); d=d[d.seed.isin(S5)]
    if "f1_stage" not in d: d["f1_stage"]=d.f1
    d["f1_stage"]=d.f1_stage.where(d.f1_stage.notna(), d.f1 if d["sub"].max()==0 else np.nan)
    d["a"]=d.accepted.map(lambda v: np.nan if pd.isna(v) else float(str(v)=="True"))
    g=d.groupby(["method","dataset","seed"]); o=g.agg(f1_stage=("f1_stage","mean"),ret=("ret_hist","mean"),acc_rate=("a","mean"))
    for c in ["g_stab","g_p_better","guard_min_class","n_guard"]:
        if c in d: o[c]=g[c].mean()
    if "cm" in d and d.cm.notna().all():
        p=g.cm.apply(pooled); o["pooled"]=p.str[0]; o["acc"]=p.str[1]
    return o,d
pd.set_option("display.width",230)
print("######## LABEL DELAY (8 chunks per stage; delay in chunks)")
D={L:summ("timing_delay_L%d.csv"%L)[0] for L in [0,1,2,4,8]}
for met in ["f1_stage","pooled","acc"]:
    print("\n--",met); t=pd.concat({L:x[met].groupby(["method","dataset"]).mean().unstack()[DS] for L,x in D.items()},names=["L"]).swaplevel().sort_index(); t["MEAN"]=t.mean(axis=1); print(t.round(3).to_string())
m=pd.read_csv(Rr+"main_balanced.csv",low_memory=False); m=m[m.seed.isin(S5)]; mm=m.groupby(["method","dataset"]).f1.mean().unstack()[DS]
print("\nreference, main run, stage-end labels (K=1), per-stage F1"); x=mm.loc[["PWPAE-interleaved","PWPAE-fair","ARF","CADENCE-R","CADENCE-H"]]; print(x.assign(MEAN=x.mean(axis=1)).round(3).to_string())
print("\n######## GUARD")
rows=[]
for gf in ["0.10","0.25","0.40"]:
    for ad in ["strict","margin","bootstrap"]:
        o,d=summ("guard_gf%s_%s.csv"%(gf,ad)); q=o.groupby("method")[["f1_stage","ret","acc_rate","g_stab"]].mean()
        for k,v in q.iterrows(): rows.append([gf,ad,k]+list(v))
G=pd.DataFrame(rows,columns="guard rule method f1 ret accept stab".split()); print(G.pivot_table(index=["method","guard"],columns="rule",values=["f1","ret","accept","stab"]).round(3).to_string())
o0=m[m.method.isin(["Naive-XGB","ER-XGB","CADENCE-H-ng"])].groupby("method")[["f1","ret_hist"]].mean(); print("no guard:",o0.round(3).to_dict("index"))
o,d=summ("guard_gf0.25_strict.csv"); print("\nstability by dataset, guard 25% strict:"); print(d.groupby(["method","dataset"]).agg(stab=("g_stab","mean"),unstable=("g_stab",lambda s:(s<.9).mean()),minclass=("guard_min_class","median"),n=("n_guard","median")).unstack(0)[["stab","unstable"]].loc[DS].round(2).to_string()); print("smallest class in guard (median):",d.groupby("dataset").guard_min_class.median().to_dict())
e=d[d.method!="x"]; print("decisions with bootstrap agreement <90%%: %.1f%% of %d"%(100*(e.g_stab<.9).mean(),len(e)))
print("\nchecks: guard25 strict equals main run:",{k:float((o.loc[k].f1_stage-m[m.method==k].groupby(["dataset","seed"]).f1.mean()).abs().max()) for k in ["CADENCE-B","CADENCE-R","CADENCE-H"]})
print("\n######## PARTIAL LABELS / WRONG LABELS")
M5=["CADENCE-R","CADENCE-H","CADENCE-HR","ARF","PWPAE-fair","CADENCE-R-leaky"]
base=m[m.method.isin(M5)].groupby(["method","dataset"])[["f1","ret_hist"]].mean()
for name,fs in [("labelled fraction",[("1.0",None),("0.5","labels_frac0.5.csv"),("0.2","labels_frac0.2.csv"),("0.1","labels_frac0.1.csv")]),("wrong labels",[("0",None),("0.05","poison_r0.05.csv"),("0.10","poison_r0.10.csv"),("0.20","poison_r0.20.csv")])]:
    f={};r={};a={}
    for lab,fn in fs:
        if fn is None: f[lab]=base.f1.groupby("method").mean(); r[lab]=base.ret_hist.groupby("method").mean(); a[lab]=m[m.accepted.notna()].assign(a=lambda z:z.accepted.astype(str)=="True").groupby("method").a.mean()
        else: o,_=summ(fn); f[lab]=o.f1_stage.groupby("method").mean(); r[lab]=o.ret.groupby("method").mean(); a[lab]=o.acc_rate.groupby("method").mean()
    print("\n",name); print(pd.concat({"F1":pd.DataFrame(f),"retention":pd.DataFrame(r),"accept":pd.DataFrame(a)},axis=1).reindex(M5).round(3).to_string())
    if name=="wrong labels":
        z=summ("poison_r0.20.csv")[0]; dlt=(z.loc["CADENCE-R"][["f1_stage","ret"]]-z.loc["CADENCE-R-leaky"][["f1_stage","ret"]]).groupby("dataset").mean(); print("guarded minus leaky at 20%:"); print(dlt.loc[DS].T.round(3).to_string())
