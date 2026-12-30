#!/usr/bin/env python3
"""Repeat runs with confusion matrices (10 seeds) and time-ordered runs. pooled = macro-F1 over the whole stream."""
import sys
src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
S5=[42,123,456,789,1011,1213,1415,1617,1819,2021]
ARMS=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","PWPAE-interleaved","CADENCE-H","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
PR=[("interleaved - fair","PWPAE-interleaved","PWPAE-fair"),("rehearsal R - B","CADENCE-R","CADENCE-B"),("gate H - R","CADENCE-H","CADENCE-R"),("gate H - ARF","CADENCE-H","ARF"),("gate H - fixed .3","CADENCE-H","FixW-0.3"),("gate H - fixed .5","CADENCE-H","FixW-0.5"),("H - B","CADENCE-H","CADENCE-B"),("HR - H","CADENCE-HR","CADENCE-H"),("R - ARF","CADENCE-R","ARF"),("guard B - Naive","CADENCE-B","Naive-XGB"),("adapt B - Static","CADENCE-B","Static-XGB")]
import os
for f in ["main_balanced_cm.csv","main_natural_cm.csv","chrono_natural.csv","chrono_balanced.csv"]:
    if not os.path.exists(Rr+f): continue
    o,d=summ(f); K=[k for k in DS+["CICIDS2017_chrono","TON_IoT_chrono","UNSW_NB15_chrono"] if k in o.index.get_level_values("dataset")]
    print("\n"+"#"*20,f,"seeds",d.groupby("dataset").seed.nunique().to_dict())
    for met in ["pooled","f1_stage","ret"]:
        t=o[met].groupby(["method","dataset"]).mean().unstack()[K].reindex(ARMS); t["MEAN"]=t.mean(axis=1); print("\n--",met); print(t.round(3).to_string())
    print("\npaired differences, * = 95% seed CI excludes 0")
    for n,a,b in PR:
        for met in ["pooled","f1_stage"]:
            x=(o.loc[a][met]-o.loc[b][met]).unstack(0)[K]; ci=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
            print("%-20s %-8s"%(n,met)," ".join("%+.3f%s"%(x[k].mean(),"*" if abs(x[k].mean())>ci[k] else " ") for k in K)," mean %+.3f"%x.mean().mean())
    if "chrono" in f:
        print("\nno-change rule (delay in records), per-stage F1:")
        for k in K:
            q=pd.read_csv(Rr+"nochange_%s.csv"%k); q=q[q.sampling==("natural" if "natural" in f else "balanced")]; print(k,q.groupby("delay").f1.mean().round(3).to_dict())
        d["tc"]=d.cm.map(lambda s:(cm(s).sum(1)>0).sum()); print("classes per stage:",d[d.method=="ARF"].groupby("dataset").tc.mean().round(1).to_dict())
