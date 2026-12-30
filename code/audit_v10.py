src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
import itertools
N5=[42,123,456,789,1011]; N10=N5+[1213,1415,1617,1819,2021]; ok=[]
ci=lambda x: stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def chk(name,val,claim,tol=.0051):
    v=np.atleast_1d(np.array(val,float)); c=np.atleast_1d(np.array(claim,float)); g=bool((abs(v-c)<=tol).all()); ok.append(g); print("OK " if g else "XX ",name,"| data",np.round(v,4).tolist(),"| paper",c.tolist())
BL,MX=DS[:3],DS[3:]; D4=["ARF","PWPAE-fair","CADENCE-R","CADENCE-H"]
S5=N5; G={K:summ("timing_gran_K%d.csv"%K)[0] for K in [1,8]}; L={l:summ("timing_delay_L%d.csv"%l)[0] for l in [4,8]}
e=[(L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL].mean().mean() for m in D4]; chk("delay cost blocks",[max(e),min(e)],[-.55,-.62])
f=[(L[4].loc[m].pooled-G[1].loc[m].pooled).unstack(0)[BL].mean().mean() for m in D4]; chk("8x updates",[min(f),max(f)],[-.04,.05])
q=[(L[4].loc[m].pooled-G[1].loc[m].pooled).unstack(0)["Edge_IIoTset"].mean() for m in D4]; print("   Edge 8x:",np.round(q,3)); chk("Edge 3 of 4",[sorted(q)[1],sorted(q)[3]],[.13,.18])
S5=N10; O={o:summ("order_%s.csv"%o)[0] for o in ["mixed","blocksbg","blocks","blocksbg_fix","blocks_fix"]}
g={o:(O[o].loc["PWPAE-interleaved"].pooled-O[o].loc["PWPAE-fair"].pooled).unstack(0)[DS].mean() for o in O}
chk("known: blocks",[g["blocks_fix"].min(),g["blocks_fix"].max(),g["blocks_fix"].mean()],[.45,.78,.60]); chk("known: background",[g["blocksbg_fix"].min(),g["blocksbg_fix"].max()],[.36,.74]); chk("known: UNSW/IoT/MQTT",[g["blocks_fix"][MX].min(),g["blocks_fix"][MX].max()],[.45,.72]); chk("known: without CICIDS2017",[g["blocks_fix"].drop("CICIDS2017").mean(),g["blocksbg_fix"].drop("CICIDS2017").mean()],[.63,.58])
def D_(o,a,b,m): return (O[o].loc[a][m]-O[o].loc[b][m]).unstack(0)[DS]
sg_=lambda x:[k for k in DS if abs(x[k].mean())>ci(x[k])]
x=D_("blocksbg_fix","CADENCE-R","ARF","pooled").mean(); chk("known: R-ARF stream",[x.min(),x.max()],[.24,.69])
x=D_("blocksbg_fix","CADENCE-H","CADENCE-R","pooled"); s_=sg_(x); chk("known: gate stream loss, 5 datasets",[len(s_),x[s_].mean().max(),x[s_].mean().min()],[5,-.15,-.20])
x=D_("blocksbg_fix","CADENCE-H","CADENCE-R","f1_stage"); s_=sg_(x); chk("known: gate stage gain, 3 datasets",[len(s_),x[s_].mean().max()],[3,.08])
x=D_("blocksbg_fix","CADENCE-R","CADENCE-B","pooled").mean(); chk("known: replay stream",[x.min(),x.max()],[.20,.60])
for n_,o_ in [("blocks_fix",[.94,.98]),("blocksbg_fix",[.48,.66])]:
    q_=pd.concat([pd.read_csv(Rr+"nochange_%s_%s.csv"%(n_,k)) for k in DS]); q_=q_[(q_.sampling=="balanced")&(q_.delay==1)].groupby("dataset").f1.mean(); y_=O[n_].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); chk("known: no-change "+n_,[q_.min(),q_.max()],o_); chk("known: PWPAE immediate "+n_,[y_.min(),y_.max()],[.84,.93] if n_=="blocks_fix" else [.77,.90]); print("   no-change above PWPAE on all:",bool((q_>y_).all()))
chk("mixed range/mean",[g["mixed"].min(),g["mixed"].max(),g["mixed"].mean()],[-.02,.03,.005]); chk("blocks range/mean",[g["blocks"].min(),g["blocks"].max(),g["blocks"].mean()],[.23,.70,.41]); chk("background range",[g["blocksbg"].min(),g["blocksbg"].max()],[.21,.44]); chk("UNSW/IoT/MQTT blocks",[g["blocks"][MX].min(),g["blocks"][MX].max()],[.28,.51])
M={"balanced":summ("main_balanced_cm.csv")[0],"natural":summ("main_natural_cm.csv")[0]}; C={s:summ("chrono_%s.csv"%s)[0] for s in ["balanced","natural"]}
fo=(M["balanced"].loc["PWPAE-interleaved"].pooled-M["balanced"].loc["PWPAE-fair"].pooled).unstack(0)[DS].mean(); chk("file-order timing mixed ds max",[fo[MX].max()],[.05]); print("   file order timing all:",fo.round(3).to_dict())
nc=pd.concat([pd.read_csv(Rr+"nochange_blocks_%s.csv"%k) for k in DS]); a=nc[(nc.sampling=="balanced")&(nc.delay==1)].groupby("dataset").f1.mean(); chk("nochange blocks",[a.min(),a.max()],[.94,.96])
nb=pd.concat([pd.read_csv(Rr+"nochange_blocksbg_%s.csv"%k) for k in DS]); b=nb[(nb.sampling=="balanced")&(nb.delay==1)].groupby("dataset").f1.mean(); chk("nochange background",[b.min(),b.max()],[.45,.59])
p1=O["blocks"].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); p2=O["blocksbg"].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); chk("PWPAE imm blocks/bg",[p1.min(),p1.max(),p2.min(),p2.max()],[.77,.94,.81,.93]); print("   no-change >= PWPAE in blocks on all:",bool((a>=p1).all()))
n0=pd.read_csv(Rr+"nochange.csv"); chk("intro TON .958/.929",[n0[(n0.dataset=="TON_IoT")&(n0.sampling=="balanced")&(n0.delay==1)].f1.mean(),M["balanced"].loc["PWPAE-interleaved"].f1_stage.xs("TON_IoT",level="dataset").mean()],[.958,.929],.0006)
F=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
b=M["balanced"].f1_stage.groupby("method").mean() if False else M["balanced"].f1_stage.groupby(["method","dataset"]).mean().groupby("method").mean(); chk("gate/fixed/hard",[b["CADENCE-H"],b["FixW-0.3"],b["HardSel"]],[.531,.530,.530],.0006)
r=lambda s:(M[s].loc["CADENCE-R"].ret-M[s].loc["CADENCE-B"].ret).groupby("dataset").mean().mean(); chk("replay retention",[r("balanced"),r("natural")],[.33,.27])
gl=pd.read_csv(Rr+"gatelab_main.csv"); gn=pd.read_csv(Rr+"gatelab_natural.csv"); print("   nested tuning diff:",round(gl.f1_nested.mean()-gl.f1_beta30.mean(),4),round(gn.f1_nested.mean()-gn.f1_beta30.mean(),4))
print("\n--- robustness probes a reviewer would ask")
print("ghost classes per stage (file order balanced):")
d=pd.read_csv(Rr+"main_balanced_cm.csv",low_memory=False); d=d[d.method.isin(["ARF","CADENCE-R","CADENCE-B","PWPAE-fair"])]; d["gh"]=d.cm.map(lambda s:(lambda c:((c.sum(0)>0)&(c.sum(1)==0)).sum())(cm(s))); d["tr"]=d.cm.map(lambda s:(cm(s).sum(1)>0).sum()); print(d.groupby(["dataset","method"]).gh.mean().unstack().round(1).assign(classes=d.groupby("dataset").tr.mean().round(1)).to_string())
sub=["Static-XGB","Naive-XGB","ER-XGB","ARF","PWPAE-fair","CADENCE-H","DWM"]
def tau(o,k,S): z=o.xs(k,level="dataset").groupby("method")[["f1_stage","pooled"]].mean().loc[S].round(4); return round(stats.kendalltau(z.f1_stage,z.pooled).statistic,2)
print("Kendall, 7 distinct detectors (near-duplicates removed):"); print(pd.DataFrame({**{"file "+s:{k:tau(M[s],k,sub) for k in DS} for s in M},**{"capture "+s:{k:tau(C[s],k+"_chrono",sub) for k in ["CICIDS2017","TON_IoT","UNSW_NB15"]} for s in C}}).to_string())
print("without CICIDS2017: delay cost",[round((L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL[1:]].mean().mean(),3) for m in D4] if False else None)
S5=N5; print("delay cost Edge+TON only:",[round((L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL[1:]].mean().mean(),3) for m in D4]); print("blocks gain without CICIDS2017:",round(g["blocks"].drop("CICIDS2017").mean(),3),"background:",round(g["blocksbg"].drop("CICIDS2017").mean(),3))
print("\nALL CHECKS:",sum(ok),"of",len(ok),"match")
