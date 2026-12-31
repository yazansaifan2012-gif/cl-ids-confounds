#!/usr/bin/env python3
"""The adapter must reproduce the authors' main.py exactly.  (pandas 3 returns object columns, so the scores - not the predictions - of main.py are computed on floats.)  python3 noctowl_fidelity.py NOCTOWL-main DATA_ROOT"""
import sys,os,subprocess,glob,shutil,tempfile,numpy as np,pandas as pd
import noctowl_runner as N, cadence_temporal as T
repo=os.path.abspath(sys.argv[1]); M=N.load_noctowl(repo); C=T.load_core("cadence_core.py"); R=T.load_runner("cadence_runner.py"); R.remap_paths(C,sys.argv[2])
Xt,Xv,yt,yv,_,_,X,y,NC=T.load_temporal(C,R,"TON_IoT",42,sampling="natural",hist_frac=.2,order="blocks_fix"); nm=sorted(pd.read_csv(R._csv_path(C,C.DS_CONFIGS["TON_IoT"]),usecols=["type"],encoding="utf-8-sig").type.astype(str).unique()); b=nm.index("normal")
mk=lambda Z,z: pd.DataFrame(np.c_[Z,(z!=b).astype(float)],columns=["f%d"%i for i in range(X.shape[1])]+["Label"])
B=512; D=tempfile.mkdtemp(); F=D+"/datasets/Kitsune/"; os.makedirs(F); mk(np.r_[Xt,Xv],np.r_[yt,yv]).to_csv(F+"TrainData.csv",index=False); te=mk(X,y); te=te.iloc[:len(te)//B*B]; te.to_csv(F+"TestData.csv",index=False)
open(D+"/go.py","w").write("import sys;sys.path.insert(0,%r);import noctowl_runner as N;N.load_noctowl(%r);import util;g=util.get_metrics;util.get_metrics=lambda r,x,y:g(r.astype({'Label':float,'Predicted':float}),x,y);import runpy;sys.argv=['main.py']+sys.argv[1:];runpy.run_path(%r,run_name='__main__')"%(os.getcwd(),repo,repo+"/main.py")); ok=True
for d,s in [(2,.1),(0,0.)]:
    r=subprocess.run([sys.executable,"go.py","--batch_size",str(B),"--delay",str(d),"--sampling",str(s)],cwd=D,capture_output=True,text=True); f=sorted(glob.glob(D+"/results/**/results_Kitsune_batch.csv",recursive=True),key=os.path.getmtime)
    if r.returncode or not f: print(r.stderr[-900:]); print("FIDELITY FAILED: main.py did not run"); sys.exit(1)
    a=pd.read_csv(f[-1]); O=N.run(M,pd.read_csv(F+"TrainData.csv"),pd.read_csv(F+"TestData.csv"),[np.arange(i,i+B) for i in range(0,len(te),B)],d,s,42,bs=B)
    Y=np.concatenate([u for u,_ in O]);P=np.concatenate([v for _,v in O]); g=np.array_equal(a.Label.astype(int),Y) and np.array_equal(a.Predicted.astype(int),P); ok&=g; print("CHECK adapter vs main.py, delay",d,"labels",s,"identical" if g else "DIFFERENT","macro-F1 %.4f"%N.f1m(Y,P),flush=True)
shutil.rmtree(D); print("FIDELITY OK" if ok else "FIDELITY FAILED"); sys.exit(not ok)
