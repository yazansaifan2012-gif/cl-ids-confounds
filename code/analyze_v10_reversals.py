#!/usr/bin/env python3
"""All pairs of fair-protocol methods: does per-stage macro-F1 pick the opposite winner from whole-stream macro-F1?
A reversal is counted only if BOTH paired differences are significant (Holm-corrected paired t-tests within each stream, metric) and have opposite signs."""
src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
import itertools,os
S5=[42,123,456,789,1011,1213,1415,1617,1819,2021]
F=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
def holm(p):
    p=np.array(p); o=np.argsort(p); a=np.empty(len(p)); m=0
    for i,j in enumerate(o): m=max(m,(len(p)-i)*p[j]); a[j]=min(1,m)
    return a
def sig(o,k,met):
    out={}; P=[];D=[];Q=list(itertools.combinations(F,2)); X=o[met].xs(k,level="dataset").unstack("method")
    for a,b in Q:
        x=(X[a]-X[b]).values; D.append(x.mean()); P.append(1.0 if np.allclose(x,0) else (0.0 if x.std()<1e-12 else stats.ttest_1samp(x,0).pvalue))
    return dict(zip(Q,zip(D,holm(P))))
for f in ["main_balanced_cm.csv","main_natural_cm.csv","chrono_natural.csv","chrono_balanced.csv"]:
    if not os.path.exists(Rr+f): continue
    o,_=summ(f); print("\n",f); rows=[]
    for k in o.index.get_level_values("dataset").unique():
        u,v=sig(o,k,"f1_stage"),sig(o,k,"pooled"); q=list(u); both=[z for z in q if u[z][1]<.05 and v[z][1]<.05]; rev=[z for z in both if u[z][0]*v[z][0]<0]
        big=[z for z in rev if min(abs(u[z][0]),abs(v[z][0]))>=.02]
        w=o.xs(k,level="dataset"); a=w.f1_stage.groupby("method").mean()[F]; b=w.pooled.groupby("method").mean()[F]
        rows.append([k,len(q),len(both),len(rev),len(big),a.idxmax(),b.idxmax(),round(stats.kendalltau(a.round(4),b.round(4)).statistic,2)])
    print(pd.DataFrame(rows,columns=["stream","pairs","sig. in both","opposite winner","of these >=.02 both","best per-stage","best whole-stream","Kendall tau"]).to_string(index=False))
