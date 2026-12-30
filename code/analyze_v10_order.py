#!/usr/bin/env python3
"""Controlled orders: identical records, only the sequence changes. 10 seeds (= 10 class orders)."""
src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
S5=[42,123,456,789,1011,1213,1415,1617,1819,2021]; OR=["mixed","blocksbg","blocks"]
R={o:summ("order_%s.csv"%o)[0] for o in OR}
for o in OR: print(o,len(R[o]),"runs; nan:",int(R[o][["pooled","f1_stage"]].isna().sum().sum()))
t=lambda x:stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def line(x): return " ".join("%+.3f%s"%(x[k].mean(),"*" if abs(x[k].mean())>t(x[k]) else " ") for k in DS)+"  mean %+.3f"%x[DS].mean().mean()
print("\nPWPAE immediate minus stage-end (* seed CI excludes 0)\n"+" "*22+" ".join(k[:6].ljust(7) for k in DS))
for m in ["pooled","f1_stage","acc"]:
    for o in OR: print("%-9s%-10s"%(m,o),line((R[o].loc["PWPAE-interleaved"][m]-R[o].loc["PWPAE-fair"][m]).unstack(0)))
print("\nlevels, whole-stream F1")
for o in OR:
    q=R[o].pooled.groupby(["method","dataset"]).mean().unstack()[DS]; q["MEAN"]=q.mean(axis=1); print(o); print(q.round(3).to_string())
print("\npairs under each order")
for n,a,b in [("R - ARF","CADENCE-R","ARF"),("R - B (replay)","CADENCE-R","CADENCE-B"),("H - R (gate)","CADENCE-H","CADENCE-R"),("H - ARF","CADENCE-H","ARF"),("B - ARF","CADENCE-B","ARF")]:
    for m in ["pooled","f1_stage"]:
        for o in OR: print("%-15s%-9s%-9s"%(n,m,o),line((R[o].loc[a][m]-R[o].loc[b][m]).unstack(0)))
print("\nno-change rule, balanced, per-stage F1 at delay 1 / 100 / 1000")
for o in OR:
    print(o,{k:"/".join("%.2f"%v for v in (lambda q:q[q.sampling=="balanced"].groupby("delay").f1.mean()[[1,100,1000]])(pd.read_csv(Rr+"nochange_%s_%s.csv"%(o,k)))) for k in DS})
import itertools
def holm(p):
    p=np.array(p);s=np.argsort(p);a=np.empty(len(p));m=0
    for i,j in enumerate(s): m=max(m,(len(p)-i)*p[j]);a[j]=min(1,m)
    return a
F=["CADENCE-B","CADENCE-R","ARF","PWPAE-fair","CADENCE-H"]; Q=list(itertools.combinations(F,2))
def sg(o,m,k):
    X=R[o][m].xs(k,level="dataset").unstack("method"); D=[(X[a]-X[b]).values for a,b in Q]; P=holm([1. if np.allclose(x,0) else stats.ttest_1samp(x,0).pvalue for x in D]); return [np.sign(x.mean()) if p<.05 else 0 for x,p in zip(D,P)]
print("\nsignificant reversals (Holm) among 10 pairs of 5 fair methods")
for k in DS:
    s={(o,m):sg(o,m,k) for o in OR for m in ["pooled","f1_stage"]}
    rv=lambda a,b:[ "%s/%s"%Q[i] for i in range(10) if s[a][i]*s[b][i]<0]
    print("%-13s"%k,"order mixed->blocks:",rv(("mixed","pooled"),("blocks","pooled")),"| mixed->blocksbg:",rv(("mixed","pooled"),("blocksbg","pooled")),"| F1 choice in blocks:",len(rv(("blocks","pooled"),("blocks","f1_stage"))),"blocksbg:",len(rv(("blocksbg","pooled"),("blocksbg","f1_stage"))),"mixed:",len(rv(("mixed","pooled"),("mixed","f1_stage"))))
