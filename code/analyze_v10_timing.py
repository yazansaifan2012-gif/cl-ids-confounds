#!/usr/bin/env python3
"""Separates WHEN labels arrive from HOW OFTEN the model updates.
K chunks per stage, labels released L chunks after scoring: mean label delay = (L+0.5)/K stages, updates per stage = K."""
src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
R={}
for K in [1,2,4,8,16]: R[(K,0)]=summ("timing_gran_K%d.csv"%K)[0]
for L in [1,2,4,8]: R[(8,L)]=summ("timing_delay_L%d.csv"%L)[0]
z=summ("timing_delay_L0.csv")[0]; k=z.index.intersection(R[(8,0)].index); print("K=8,L=0 run twice, max diff:",float((z.loc[k].f1_stage-R[(8,0)].loc[k].f1_stage).abs().max()))
BL,MX=DS[:3],DS[3:]
M=["ARF","PWPAE-fair","CADENCE-R","CADENCE-H"]
for met in ["pooled","f1_stage"]:
    print("\n=====",met,"(block-ordered streams | mixed streams)")
    rows=[]
    for (K,L),o in sorted(R.items(),key=lambda t:(t[0][1]+.5)/t[0][0]):
        q=o[met].groupby(["method","dataset"]).mean().unstack(); rows.append(["%d"%K,"%d"%L,round((L+.5)/K,3)]+[q.loc[m,BL].mean() for m in M]+[q.loc[m,MX].mean() for m in M])
    print(pd.DataFrame(rows,columns=["updates/stage","L","mean delay"]+M+[m+"." for m in M]).round(3).to_string(index=False))
print("\n===== same delay, different update frequency: K=8,L=4 (delay .56, 8 updates) minus K=1,L=0 (delay .50, 1 update)")
for met in ["pooled","f1_stage"]:
    for m in M:
        x=(R[(8,4)].loc[m][met]-R[(1,0)].loc[m][met]).unstack(0)[DS]; print("%-9s%-11s"%(met,m)," ".join("%+.3f"%v for v in x.mean())," block %+.3f mixed %+.3f"%(x[BL].mean().mean(),x[MX].mean().mean()))
print("===== same update frequency, different delay: K=8, L=0 minus L=8")
for met in ["pooled","f1_stage"]:
    for m in M:
        x=(R[(8,0)].loc[m][met]-R[(8,8)].loc[m][met]).unstack(0)[DS]; print("%-9s%-11s"%(met,m)," ".join("%+.3f"%v for v in x.mean())," block %+.3f mixed %+.3f"%(x[BL].mean().mean(),x[MX].mean().mean()))
print("\n===== PWPAE immediate per-record vs stage-end (K=1)")
o=R[(1,0)]
for met in ["pooled","f1_stage","acc"]:
    q=o[met].groupby(["method","dataset"]).mean().unstack()[DS].loc[["PWPAE-interleaved","PWPAE-fair"]]; q.loc["difference"]=q.iloc[0]-q.iloc[1]; q["MEAN"]=q.mean(axis=1); print(met); print(q.round(3).to_string())
print("\n===== rank of the 4 methods (mean over 6 streams), 1 = best")
rk={}
for met in ["pooled","f1_stage"]:
    for c in [(16,0),(8,0),(4,0),(2,0),(1,0),(8,4),(8,8)]: rk["%s K%d L%d"%(met[:6],*c)]=R[c][met].groupby("method").mean()[M].rank(ascending=False).astype(int)
print(pd.DataFrame(rk).T.to_string())
import itertools
w=[]
for d in DS:
    for met in ["pooled","f1_stage"]:
        w.append([d,met]+[(lambda s:s.idxmax()+" %.3f"%s.max())(R[c][met].xs(d,level="dataset").groupby("method").mean()[M]) for c in [(16,0),(1,0),(8,8)]])
print("\nwinner by dataset"); print(pd.DataFrame(w,columns=["dataset","metric","fast labels K16","stage end K1","late K8 L8"]).to_string(index=False))
