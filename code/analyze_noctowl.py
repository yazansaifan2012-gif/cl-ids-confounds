#!/usr/bin/env python3
"""NOCTOWL (authors' code, default settings): whole-stream macro-F1 (benign/attack) with labels after each chunk minus one stage later."""
import glob,numpy as np,pandas as pd
from scipy import stats
D=pd.concat([pd.read_csv(f) for f in sorted(glob.glob("../results_v10/noctowl/*.csv"))]); DS=["CICIDS2017","Edge_IIoTset","TON_IoT","UNSW_NB15","IoT23","MQTTset"]; CH=["CICIDS2017_chrono","TON_IoT_chrono","UNSW_NB15_chrono"]
ci=lambda x: stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5 if len(x)>1 else np.nan
if __name__=="__main__":
    pd.set_option("display.width",220); print("runs",len(D),"records per stream",D.groupby("dataset").n.median().astype(int).to_dict()); print("attack share",D[D.order.isin(["mixed","time"])].groupby("dataset").attack_share.mean().round(2).to_dict())
    for q,l in [(.1,"PRIMARY: 10% labels (authors' default)"),(0.,"SECONDARY: all labels")]:
        for m in ["f1_stream","f1_stage"]:
            p=D[D.sampling==q].pivot_table(index=["dataset","order","seed"],columns="delay",values=m); g=(p[0]-p[8]).dropna(); print("\n"+l,"|",m,"gain from earlier labels (* 95% CI excludes 0; n seeds; [level with early labels])")
            for o in ["mixed","blocksbg_fix","blocks_fix","blocksbg","blocks","file"]:
                r=[]; v=[]
                for k in DS:
                    x=g.get((k,o),pd.Series(dtype=float)); x=g.xs((k,o),level=("dataset","order")) if (k,o) in g.index.droplevel("seed") else x; v.append(x.mean()); r.append("%+.3f%s(%d)[%.2f]"%(x.mean(),"*" if abs(x.mean())>ci(x) else " ",len(x),p[0].xs((k,o),level=("dataset","order")).mean()))
                print("%-13s"%o," ".join(r)," mean %+.3f"%np.mean(v))
            print("capture      "," ".join("%s %+.3f%s[%.2f]"%(k,g.xs((k,"time"),level=("dataset","order")).mean(),"*" if abs(g.xs((k,"time"),level=("dataset","order")).mean())>ci(g.xs((k,"time"),level=("dataset","order"))) else " ",p[0].xs((k,"time"),level=("dataset","order")).mean()) for k in CH))
    p=D[D.sampling==.1].pivot_table(index=["dataset","order","seed"],columns="delay",values="f1_stream").dropna(); print("\nshare of streams in which the delay changes nothing at all, 10% labels:"); print((p[0]==p[8]).groupby(["order","dataset"]).mean().unstack().round(1).to_string())
