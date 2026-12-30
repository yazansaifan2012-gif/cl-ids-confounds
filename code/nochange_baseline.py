#!/usr/bin/env python3
"""No-change baseline: predict the most recent RELEASED label. delay=1 -> immediate labels.
   python3 nochange_baseline.py DATASET DATA_ROOT OUT.csv      (needs only labels; learns nothing)"""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
import cadence_temporal as T
from sklearn.metrics import f1_score
C=T.load_core("cadence_core.py"); R=T.load_runner("cadence_runner.py")
ds,root,out=sys.argv[1:4]; order=sys.argv[4] if len(sys.argv)>4 else "file"
import cadence_hybrid as H
for k,v in dict(CICIDS2017_chrono=H.CHRONO_CONFIG,UNSW_NB15_chrono=H.UNSW_CHRONO,TON_IoT_chrono=H.TON_CHRONO).items(): C.DS_CONFIGS.setdefault(k,dict(v))
R.remap_paths(C,root)
_rc=pd.read_csv; cache={}
def rc(p,*a,**k):                       # read each CSV once
    key=(str(p),repr(a),repr(sorted(k.items(),key=str)))
    if key not in cache: cache[key]=_rc(p,*a,**k)
    return cache[key].copy()
pd.read_csv=rc
SEEDS=[42,123,456,789,1011,1213,1415,1617,1819,2021]; rows=[]
for sm in ["balanced","natural"]:
    for s in SEEDS:
        r=T.load_temporal(C,R,ds,s,sampling=sm,hist_frac=.2,order=order); y=np.asarray(r[7]); past=int(np.bincount(np.asarray(r[3])).argmax())
        st=np.array_split(np.arange(len(y)),8)
        if s==SEEDS[0]: print("STREAM",ds,sm,"classes=%d in-training=%s per-stage=%s"%(r[8],sorted({int(c) for c in r[2]}),[len(np.unique(y[i])) for i in st]),flush=True)
        for d in [1,10,100,1000]:
            p=np.r_[np.full(d,past),y[:-d]]
            rows.append(dict(dataset=ds,sampling=sm,seed=s,delay=d,f1=np.mean([f1_score(y[i],p[i],average="macro",zero_division=0) for i in st]),same_as_prev=float((y[1:]==y[:-1]).mean())))
        pd.DataFrame(rows).to_csv(out,index=False); print(ds,sm,s,round(rows[-4]["f1"],4),flush=True)
