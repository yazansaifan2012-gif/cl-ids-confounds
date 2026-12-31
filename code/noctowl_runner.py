#!/usr/bin/env python3
"""NOCTOWL (Pederzoli et al., IEEE Access 2025) on our streams, with the authors' unmodified classes and default settings.
Binary task as published: benign = 0, attack = 1. A chunk is predicted first; its labels reach the model `delay` chunks later.
python3 noctowl_runner.py --noctowl NOCTOWL-main --data-root data_v10 --datasets TON_IoT --orders mixed blocks_fix --delays 0 8 --sampling 0.1 0 --seeds 42 --out out.csv
--sampling 0.1 = the authors' default share of labelled records, 0 = all records labelled (their convention)."""
import sys, os, io, time, types, argparse, contextlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); SUB=8; STAGES=8; CHUNK=1024                      # chunk = the authors' default batch; one stage = 8 chunks; stream = 65,536 records

def load_noctowl(path):
    for m in ["oapackage","matplotlib","matplotlib.pyplot","tqdm"]:      # imported by the repository, not used by the published method
        try: __import__(m)
        except Exception:
            s=types.ModuleType(m); s.tqdm=lambda x,**k:x; sys.modules[m]=s
            if m=="matplotlib.pyplot": sys.modules["matplotlib"].pyplot=s
    import pandas.errors as pe
    if not hasattr(pe,"SettingWithCopyWarning"): pe.SettingWithCopyWarning=type("SettingWithCopyWarning",(Warning,),{})   # removed in pandas 3; only filtered in main.py
    sys.path.insert(0,os.path.abspath(path)); import importlib.util
    sp=importlib.util.spec_from_file_location("noctowl_main",os.path.join(path,"main.py")); M=importlib.util.module_from_spec(sp); sp.loader.exec_module(M); return M

def run(M, df_train, df_test, chunks, delay, sampling, seed, bs=1024, max_depth=20, dist=.25, gain=.1, minp=20, nthr=2):
    """same steps as main.py; chunks = list of index arrays of df_test. returns one (y, prediction) pair per chunk"""
    np.random.seed(seed); q=io.StringIO(); out=[]
    with contextlib.redirect_stdout(q):
        tr,te,cat=M.preprocess(df_train,df_test)
        tree=M.DecisionTree(max_depth=max_depth,min_points_per_leaf=minp,dist_threshold=dist,homogeneity_gain_threshold=gain,number_thresholds=nthr,ordinal_categories=cat["ordinal_categories"])
        tr=tr.iloc[:len(tr)-len(tr)%bs]; root=None
        for i in range(0,len(tr),bs): root=tree.partial_fit(root,tr.iloc[:,:-1][i:i+bs],tr["Label"][i:i+bs])
        for j,ix in enumerate(chunks):
            a,b=ix[0],ix[-1]+1; r=tree.detect_anomalies_with_adaptive_clusters(root,te.iloc[:,:-1][a:b],te["Label"][a:b])
            out.append((r["Label"].astype(int).to_numpy(),r["Predicted"].astype(int).to_numpy()))
            k=j-delay
            if k>=0:
                a,b=chunks[k][0],chunks[k][-1]+1; X,Y=te.iloc[:,:-1][a:b],te["Label"][a:b]
                if sampling>0: X,Y=M.find_data_sampled(X,Y,M.find_best_kmeans(X),sampling)
                if len(X): root=tree.partial_fit(root,X,Y)
            q.seek(0); q.truncate(0)
    return out

def f1m(y,p,classes=None):
    c=classes if classes is not None else np.unique(np.r_[y,p]); return float(np.mean([2*((y==k)&(p==k)).sum()/max(1,(y==k).sum()+(p==k).sum()) for k in c]))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); A=ap.add_argument
    A("--noctowl",required=True); A("--data-root",required=True); A("--datasets",nargs="+"); A("--orders",nargs="+"); A("--delays",nargs="+",type=int); A("--sampling",nargs="+",type=float); A("--seeds",nargs="+",type=int); A("--mix",default="balanced"); A("--budget",type=int,default=119160); A("--out",required=True); a=ap.parse_args()
    import cadence_temporal as T, cadence_hybrid as H
    M=load_noctowl(a.noctowl); C=T.load_core("cadence_core.py"); R=T.load_runner("cadence_runner.py")
    for k,v in dict(CICIDS2017_chrono=H.CHRONO_CONFIG,UNSW_NB15_chrono=H.UNSW_CHRONO,TON_IoT_chrono=H.TON_CHRONO).items(): C.DS_CONFIGS.setdefault(k,dict(v))
    R.remap_paths(C,a.data_root); LE=[]; _f=C.LabelEncoder
    if a.budget:
        for k in a.datasets: C.DS_CONFIGS[k]=dict(C.DS_CONFIGS[k],n_samples=a.budget)
    class Rec(_f):                                                    # remembers the class names, to find the benign class
        def fit_transform(s,y): z=super().fit_transform(y); LE.append(list(map(str,s.classes_))); return z
    C.LabelEncoder=Rec; rows=[]
    if os.path.exists(a.out): rows=pd.read_csv(a.out).to_dict("records")
    done={(r["dataset"],r["order"],r["mix"],r["seed"],r["delay"],r["sampling"]) for r in rows}
    for ds in a.datasets:
        for o in a.orders:
            for s in a.seeds:
                todo=[(d,q) for d in a.delays for q in a.sampling if (ds,o,a.mix,s,d,q) not in done]
                if not todo: continue
                LE.clear(); Xt,Xv,yt,yv,_,_,X,y,NC=T.load_temporal(C,R,ds,s,sampling=a.mix,hist_frac=.2,order=o)
                ben=[i for i,c in enumerate(LE[0]) if c.strip().lower() in T.BENIGN]; assert len(ben)==1 and len(LE[0])==NC,(ds,LE[0])
                cols=["f%d"%i for i in range(X.shape[1])]; mk=lambda Z,z: pd.DataFrame(np.c_[Z,(z!=ben[0]).astype(float)],columns=cols+["Label"])
                tr,te=mk(np.r_[Xt,Xv],np.r_[yt,yv]),mk(X,y); n_=len(y)//CHUNK*CHUNK; ch=[np.arange(i,i+CHUNK) for i in range(0,n_,CHUNK)]
                for d,q in todo:
                    t0=time.time()
                    try: O=run(M,tr,te,ch,d,q,s)
                    except Exception as e: print("FAILED",ds,o,s,d,q,type(e).__name__,str(e)[:120],flush=True); continue
                    Y=np.concatenate([u for u,_ in O]); P=np.concatenate([v for _,v in O]); st=[(np.concatenate([u for u,_ in O[i*SUB:(i+1)*SUB]]),np.concatenate([v for _,v in O[i*SUB:(i+1)*SUB]])) for i in range(len(O)//SUB)]
                    rows.append(dict(dataset=ds,order=o,mix=a.mix,seed=s,delay=d,sampling=q,n=len(Y),attack_share=round(Y.mean(),4),f1_stream=f1m(Y,P,[0,1]),f1_stage=np.mean([f1m(u,v) for u,v in st]),f1_attack=f1m(Y,P,[1]),acc=(Y==P).mean(),tp=int(((Y==1)&(P==1)).sum()),fp=int(((Y==0)&(P==1)).sum()),fn=int(((Y==1)&(P==0)).sum()),tn=int(((Y==0)&(P==0)).sum()),sec=round(time.time()-t0,1)))
                    pd.DataFrame(rows).to_csv(a.out,index=False); print("NOC %-18s %-13s seed %-5d delay %d labels %-4s stream-F1 %.4f stage-F1 %.4f (%.0fs)"%(ds,o,s,d,"all" if q==0 else "%g%%"%(q*100),rows[-1]["f1_stream"],rows[-1]["f1_stage"],rows[-1]["sec"]),flush=True)
