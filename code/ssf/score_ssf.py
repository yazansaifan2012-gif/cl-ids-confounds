#!/usr/bin/env python3
"""Scores the recordings of ssf_i.py.  after = as released (update on the window, then predict it);
before = same models, each window predicted before its update; frozen = never updated.
Test-file records only; records whose true labels were used are excluded from all three columns."""
import sys,glob,os,re,numpy as np,pandas as pd
from scipy import stats
from sklearn.metrics import f1_score,accuracy_score
rows=[]
for f in sorted(glob.glob(os.path.join(sys.argv[1],"*.npz"))):
    d=np.load(f); ds,sc,no,sd=re.match(r"(\w+?)_scaler(\d)_order(\d)_s(\d+)",os.path.basename(f)).groups()
    n=len(d["y"]); te=np.arange(n)>=n-int(d["test_size"]); lab=np.zeros(n,bool); lab[d["true_labelled"].astype(int)]=True
    rel=d["released_mask"]&te; ok=te&~lab; y=d["y"].astype(int)
    r=dict(data=ds,scaler="train" if sc=="1" else "released",order="file" if no=="1" else "shuffled",seed=int(sd),drift="%d/%d"%(d["drift"].sum(),len(d["drift"])),
      released_f1=f1_score(y[rel],d["post"][rel].astype(int)),labelled_left_in_score=int((lab&rel).sum()),labelled=int((lab&te).sum()))
    for k,v in [("frozen","frozen"),("before","pre"),("after","post")]:
        p=d[v].astype(int); r["f1_"+k]=f1_score(y[ok],p[ok]); r["mf1_"+k]=f1_score(y[ok],p[ok],average="macro"); r["acc_"+k]=accuracy_score(y[ok],p[ok])
    rows.append(r)
D=pd.DataFrame(rows); pd.set_option("display.width",220); pd.set_option("display.max_columns",40); print(D.round(4).to_string(index=False)); g=["data","scaler","order"]
print("\nmeans"); print(D.groupby(g)[[c for c in D if c.startswith(("released_f1","f1_","mf1_","acc_"))]].mean().round(4).to_string())
print("\nafter - before (paired over seeds)")
for k,q in D.groupby(g):
    for m in ["f1","mf1","acc"]:
        x=q[m+"_after"]-q[m+"_before"]; ci=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5 if len(x)>1 else np.nan; print(k,m,"%+.4f +/- %.4f (n=%d)"%(x.mean(),ci,len(x)))
D.to_csv(os.path.join(sys.argv[1],"ssf_scores.csv"),index=False)
