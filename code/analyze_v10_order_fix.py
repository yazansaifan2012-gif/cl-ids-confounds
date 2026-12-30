#!/usr/bin/env python3
"""Fixed-initial-set orders: mixed, blocksbg_fix, blocks_fix evaluate exactly the same records. 10 seeds."""
s=open("analyze_v10_order.py").read().replace('OR=["mixed","blocksbg","blocks"]','OR=["mixed","blocksbg_fix","blocks_fix"]')
s=s.replace('("blocksbg","','("blocksbg_fix","').replace('("blocks","','("blocks_fix","').replace("%-9s%-10s","%-9s%-13s").replace("%-15s%-9s%-9s","%-15s%-9s%-13s")
exec(s)
import json
def supp(o):
    d=pd.read_csv(Rr+"order_%s.csv"%o); d=d[d.method=="PWPAE-fair"]
    return {(k,sd):sum(np.array([[int(v) for v in r.split()] for r in c.split("|")]).sum(1) for c in g.cm.dropna()).tolist() for (k,sd),g in d.groupby(["dataset","seed"])}
A={o:supp(o) for o in OR}
print("\nidentical class support of the evaluated records in all three orders:",sum(A[OR[0]][k]==A[OR[1]][k]==A[OR[2]][k] for k in A[OR[0]]),"of",len(A[OR[0]]),"streams")
