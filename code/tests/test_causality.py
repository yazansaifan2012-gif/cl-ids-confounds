"""No method may use a label before it is released, or a label that was never released.
Corrupts such labels and checks that every prediction up to that point is unchanged.
   python3 tests/test_causality.py <folder with cadence_core.py and cadence_hybrid.py>"""
import sys, os, types, warnings, importlib.util, numpy as np; warnings.filterwarnings("ignore")
D=sys.argv[1]; sys.path.insert(0,D)
def L_(p,n):
    s=importlib.util.spec_from_file_location(n,os.path.join(D,p)); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
C,H=L_("cadence_core.py","cc"),L_("cadence_hybrid.py","ch")
rng=np.random.default_rng(0); NC=4; mu=rng.normal(0,1.2,(NC,8))
def gen(n,cl):
    y=rng.choice(cl,n); return (mu[y]+rng.normal(0,1.5,(n,8))).astype(np.float32),y
Xtr,ytr=gen(400,[0,1,2]); Xv,yv=gen(150,[0,1,2]); Xh,yh=gen(150,[0,1,2]); Xs,ys=gen(960,[0,1,2,3])
preds=[]; orig=H.macro_fpr
def cap(y,yp,nc): preds.append(np.array(yp)); return orig(y,yp,nc)
H.macro_fpr=cap
def run(m,y,**kw):
    a=types.SimpleNamespace(substages=1,rounds=5,buffer_per_class=30,gate="prequential",beta=30.0,w_ema=.7,beta_dwm=.5,arf_models=2,warm=150,dump_scores=None,_ds="S")
    for k,v in kw.items(): setattr(a,k,v)
    preds.clear(); H.run_method(C,m,42,a,Xtr,ytr,Xv,yv,Xh,yh,Xs,y,NC); return list(preds)
M=["CADENCE-B","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","DWM","HardSel","CADENCE-HR"]; bad=0
for m in M:
    out=[]
    for K,L in [(1,0),(1,2),(2,3)]:
        n=8*K; sz=960//n; t=2; y2=ys.copy(); y2[t*sz:(t+1)*sz]=(y2[t*sz:(t+1)*sz]+1)%NC
        A,B=run(m,ys,substages=K,label_delay=L),run(m,y2,substages=K,label_delay=L)
        first=next((i for i in range(n) if (A[i]!=B[i]).any()),None)
        ok=first is None or first>t+L; bad+=not ok; out.append("K%d L%d first change at chunk %s (allowed >%d) %s"%(K,L,first,t+L,"ok" if ok else "LEAK"))
    r=np.random.default_rng(42+9001); y3=ys.copy()      # corrupt only records that never get a label
    for i in range(8):
        mk=r.random(120)<.3; idx=np.arange(i*120,(i+1)*120)[~mk]; y3[idx]=(y3[idx]+1)%NC
    A,B=run(m,ys,label_frac=.3),run(m,y3,label_frac=.3); ok=all((x==z).all() for x,z in zip(A,B)); bad+=not ok
    out.append("unlabeled records %s"%("ok" if ok else "LEAK")); print("%-11s"%m," | ".join(out),flush=True)
print("CAUSALITY","PASS" if not bad else "FAIL (%d)"%bad)
