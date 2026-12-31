src=open("analyze_v10_part2.py").read().split('print("######## LABEL DELAY')[0]; exec(src)
import itertools
N5=[42,123,456,789,1011]; N10=N5+[1213,1415,1617,1819,2021]; ok=[]
ci=lambda x: stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def chk(name,val,claim,tol=.0051):
    v=np.atleast_1d(np.array(val,float)); c=np.atleast_1d(np.array(claim,float)); g=bool((abs(v-c)<=tol).all()); ok.append(g); print("OK " if g else "XX ",name,"| data",np.round(v,4).tolist(),"| paper",c.tolist())
BL,MX=DS[:3],DS[3:]; D4=["ARF","PWPAE-fair","CADENCE-R","CADENCE-H"]
S5=N5; G={K:summ("timing_gran_K%d.csv"%K)[0] for K in [1,8]}; L={l:summ("timing_delay_L%d.csv"%l)[0] for l in [4,8]}
e=[(L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL].mean().mean() for m in D4]; chk("delay cost blocks",[max(e),min(e)],[-.54,-.62])
f=[(L[4].loc[m].pooled-G[1].loc[m].pooled).unstack(0)[BL].mean().mean() for m in D4]; chk("8x updates",[min(f),max(f)],[-.06,.05])
q=[(L[4].loc[m].pooled-G[1].loc[m].pooled).unstack(0)["Edge_IIoTset"].mean() for m in D4]; print("   Edge 8x:",np.round(q,3)); chk("Edge 3 of 4",[sorted(q)[1],sorted(q)[3]],[.17,.17])
S5=N10; O={o:summ("order_%s.csv"%o)[0] for o in ["mixed","blocksbg","blocks","blocksbg_fix","blocks_fix"]}
g={o:(O[o].loc["PWPAE-interleaved"].pooled-O[o].loc["PWPAE-fair"].pooled).unstack(0)[DS].mean() for o in O}
chk("known: blocks",[g["blocks_fix"].min(),g["blocks_fix"].max(),g["blocks_fix"].mean()],[.44,.77,.60]); chk("known: background",[g["blocksbg_fix"].min(),g["blocksbg_fix"].max()],[.35,.74]); chk("known: UNSW/IoT/MQTT",[g["blocks_fix"][MX].min(),g["blocks_fix"][MX].max()],[.44,.72]); chk("known: without CICIDS2017",[g["blocks_fix"].drop("CICIDS2017").mean(),g["blocksbg_fix"].drop("CICIDS2017").mean()],[.62,.57])
def D_(o,a,b,m): return (O[o].loc[a][m]-O[o].loc[b][m]).unstack(0)[DS]
sg_=lambda x:[k for k in DS if abs(x[k].mean())>ci(x[k])]
x=D_("blocksbg_fix","CADENCE-R","ARF","pooled").mean(); chk("known: R-ARF stream",[x.min(),x.max()],[.28,.69])
x=D_("blocksbg_fix","CADENCE-H","CADENCE-R","pooled"); s_=sg_(x); chk("known: gate stream loss, 5 datasets",[len(s_),x[s_].mean().max(),x[s_].mean().min()],[5,-.13,-.21])
x=D_("blocksbg_fix","CADENCE-H","CADENCE-R","f1_stage"); s_=sg_(x); chk("known: gate stage gain, 3 datasets",[len(s_),x[s_].mean().max()],[3,.08])
x=D_("blocksbg_fix","CADENCE-R","CADENCE-B","pooled").mean(); chk("known: replay stream",[x.min(),x.max()],[.22,.59])
for n_,o_ in [("blocks_fix",[.94,.98]),("blocksbg_fix",[.48,.66])]:
    q_=pd.concat([pd.read_csv(Rr+"nochange_%s_%s.csv"%(n_,k)) for k in DS]); q_=q_[(q_.sampling=="balanced")&(q_.delay==1)].groupby("dataset").f1.mean(); y_=O[n_].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); chk("known: no-change "+n_,[q_.min(),q_.max()],o_); chk("known: PWPAE immediate "+n_,[y_.min(),y_.max()],[.84,.93] if n_=="blocks_fix" else [.78,.89]); print("   no-change above PWPAE on all:",bool((q_>y_).all()))
chk("mixed range/mean",[g["mixed"].min(),g["mixed"].max(),g["mixed"].mean()],[-.001,.009,.004],.0006); chk("blocks range/mean",[g["blocks"].min(),g["blocks"].max(),g["blocks"].mean()],[.23,.67,.41]); chk("background range",[g["blocksbg"].min(),g["blocksbg"].max()],[.21,.47]); chk("UNSW/IoT/MQTT blocks",[g["blocks"][MX].min(),g["blocks"][MX].max()],[.27,.50])
M={"balanced":summ("main_balanced_cm.csv")[0],"natural":summ("main_natural_cm.csv")[0]}; C={s:summ("chrono_%s.csv"%s)[0] for s in ["balanced","natural"]}
fo=(M["balanced"].loc["PWPAE-interleaved"].pooled-M["balanced"].loc["PWPAE-fair"].pooled).unstack(0)[DS].mean(); chk("file-order timing mixed ds max",[fo[MX].max()],[.05]); print("   file order timing all:",fo.round(3).to_dict())
nc=pd.concat([pd.read_csv(Rr+"nochange_blocks_%s.csv"%k) for k in DS]); a=nc[(nc.sampling=="balanced")&(nc.delay==1)].groupby("dataset").f1.mean(); chk("nochange blocks",[a.min(),a.max()],[.94,.96])
nb=pd.concat([pd.read_csv(Rr+"nochange_blocksbg_%s.csv"%k) for k in DS]); b=nb[(nb.sampling=="balanced")&(nb.delay==1)].groupby("dataset").f1.mean(); chk("nochange background",[b.min(),b.max()],[.45,.59])
p1=O["blocks"].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); p2=O["blocksbg"].loc["PWPAE-interleaved"].f1_stage.groupby("dataset").mean(); chk("PWPAE imm blocks/bg",[p1.min(),p1.max(),p2.min(),p2.max()],[.77,.94,.81,.93]); print("   no-change >= PWPAE in blocks on all:",bool((a>=p1).all()))
n0=pd.read_csv(Rr+"nochange.csv"); chk("intro TON .958/.929",[n0[(n0.dataset=="TON_IoT")&(n0.sampling=="balanced")&(n0.delay==1)].f1.mean(),M["balanced"].loc["PWPAE-interleaved"].f1_stage.xs("TON_IoT",level="dataset").mean()],[.958,.934],.0006)
F=["Static-XGB","Naive-XGB","CADENCE-B","ER-XGB","CADENCE-R","ARF","PWPAE-fair","CADENCE-H","CADENCE-H-ng","DWM","FixW-0.3","FixW-0.5","HardSel","CADENCE-HR"]
b=M["balanced"].f1_stage.groupby("method").mean() if False else M["balanced"].f1_stage.groupby(["method","dataset"]).mean().groupby("method").mean(); chk("gate/fixed/hard",[b["CADENCE-H"],b["FixW-0.3"],b["HardSel"]],[.531,.536,.540],.0006)
r=lambda s:(M[s].loc["CADENCE-R"].ret-M[s].loc["CADENCE-B"].ret).groupby("dataset").mean().mean(); chk("replay retention",[r("balanced"),r("natural")],[.33,.27])
gl=pd.read_csv(Rr+"gatelab_main.csv"); gn=pd.read_csv(Rr+"gatelab_natural.csv"); chk("nested tuning",[gl.f1_nested.mean()-gl.f1_beta30.mean(),gn.f1_nested.mean()-gn.f1_beta30.mean()],[.015,.001],.0006); print("   nested tuning diff:",round(gl.f1_nested.mean()-gl.f1_beta30.mean(),4),round(gn.f1_nested.mean()-gn.f1_beta30.mean(),4))
FF=F
def tau_(o,k): z=o.xs(k,level="dataset").groupby("method")[["f1_stage","pooled"]].mean().loc[FF].round(4); return stats.kendalltau(z.f1_stage,z.pooled).statistic
T1=sorted([tau_(M[s],k) for s in M for k in ["CICIDS2017","TON_IoT"]]+[tau_(C[s],k+"_chrono") for s in C for k in ["CICIDS2017","TON_IoT"]]); chk("Kendall CICIDS/TON",[T1[0],T1[6],T1[7]],[-.21,.12,.50])
T2=[tau_(M[s],k) for s in M for k in ["UNSW_NB15","IoT23","MQTTset"]]+[tau_(C[s],"UNSW_NB15_chrono") for s in C]; chk("Kendall UNSW/IoT/MQTT min",[min(T2)],[.82]); T3=[tau_(M[s],"Edge_IIoTset") for s in M]; chk("Kendall Edge",[min(T3),max(T3)],[.61,.68])
cp=lambda s,k:(C[s].loc["PWPAE-interleaved"].pooled-C[s].loc["PWPAE-fair"].pooled).xs(k+"_chrono",level="dataset").mean(); chk("capture gains",[cp("balanced",k) for k in ["CICIDS2017","TON_IoT","UNSW_NB15"]]+[cp("natural",k) for k in ["CICIDS2017","TON_IoT"]],[.29,.38,.11,.11,.48])
fs=lambda a,k,c:M["balanced"].loc[a][c].xs(k,level="dataset").mean(); chk("Edge R-ARF, TON PWPAE stream",[fs("CADENCE-R","Edge_IIoTset","pooled")-fs("ARF","Edge_IIoTset","pooled"),fs("PWPAE-interleaved","TON_IoT","pooled")],[.20,.993])
S5=N5; gg=pd.DataFrame({(a,b):summ("guard_gf%s_%s.csv"%(a,b))[0].f1_stage.groupby(["method","dataset"]).mean().groupby("method").mean() for a in ["0.10","0.25","0.40"] for b in ["strict","margin","bootstrap"]}); chk("guard size and rule",[(gg.max(axis=1)-gg.min(axis=1)).max()],[.014],.0006)
po=summ("poison_r0.20.csv")[0]; x=(po.loc["CADENCE-R"].f1_stage-po.loc["CADENCE-R-leaky"].f1_stage).groupby("dataset").mean(); chk("20% flipped labels, guard",[x.mean(),x.abs().max()],[.006,.020],.0006)
dd=summ("guard_gf0.25_bootstrap.csv")[1]; dd=dd[(dd.method=="CADENCE-R")&dd.g_stab.notna()]; sb=(dd.g_stab<.9).groupby(dd.dataset).mean()[MX]; chk("unstable guard decisions",[sb.min(),sb.max()],[.45,.70])
import analyze_noctowl as NO
y=NO.D[NO.D.sampling==.1].pivot_table(index=["dataset","order","seed"],columns="delay",values="f1_stream"); y=(y[0]-y[8]).dropna(); nm=lambda k,o:y.xs((k,o),level=("dataset","order")); sig=lambda x:abs(x.mean())>NO.ci(x)
chk("NOCTOWL file order",[nm("Edge_IIoTset","file").mean(),nm("CICIDS2017","file").mean(),max(abs(nm(k,"file").mean()) for k in MX)],[.11,.39,0]); chk("NOCTOWL mixed: significant datasets",[sum(sig(nm(k,"mixed")) for k in DS)],[0]); chk("NOCTOWL new blocks: significant datasets",[sum(sig(nm(k,"blocks")) and nm(k,"blocks").mean()>0 for k in DS)],[4]); chk("NOCTOWL capture",[nm("UNSW_NB15_chrono","time").mean(),nm("CICIDS2017_chrono","time").mean(),nm("TON_IoT_chrono","time").mean()],[.05,.04,0])
z=NO.D[NO.D.sampling==0].pivot_table(index=["dataset","order","seed"],columns="delay",values="f1_stream"); z=(z[0]-z[8]).dropna(); chk("NOCTOWL all labels, blocks known/new",[np.mean([z.xs((k,o),level=("dataset","order")).mean() for k in DS]) for o in ["blocks_fix","blocks"]],[.05,.13]); chk("NOCTOWL runs",[len(NO.D)],[1557])
import os
OLD="results_v10_numeric/" if os.path.isdir("results_v10_numeric") else "../results_numeric/"
if os.path.isdir(OLD):
    K_=Rr; Rr=OLD; S5=N5; u=[summ("timing_delay_L8.csv")[0],summ("timing_gran_K8.csv")[0]]; e=[(u[0].loc[m].pooled-u[1].loc[m].pooled).unstack(0)[BL].mean().mean() for m in D4]; chk("numeric columns only: delay cost",[max(e),min(e)],[-.55,-.62]); S5=N10; u=summ("order_blocks_fix.csv")[0]; chk("numeric columns only: blocks",[(u.loc["PWPAE-interleaved"].pooled-u.loc["PWPAE-fair"].pooled).unstack(0)[DS].mean().mean()],[.60]); Rr=K_
print("\n--- robustness probes a reviewer would ask")
print("ghost classes per stage (file order balanced):")
d=pd.read_csv(Rr+"main_balanced_cm.csv",low_memory=False); d=d[d.method.isin(["ARF","CADENCE-R","CADENCE-B","PWPAE-fair"])]; d["gh"]=d.cm.map(lambda s:(lambda c:((c.sum(0)>0)&(c.sum(1)==0)).sum())(cm(s))); d["tr"]=d.cm.map(lambda s:(cm(s).sum(1)>0).sum()); print(d.groupby(["dataset","method"]).gh.mean().unstack().round(1).assign(classes=d.groupby("dataset").tr.mean().round(1)).to_string())
sub=["Static-XGB","Naive-XGB","ER-XGB","ARF","PWPAE-fair","CADENCE-H","DWM"]
def tau(o,k,S): z=o.xs(k,level="dataset").groupby("method")[["f1_stage","pooled"]].mean().loc[S].round(4); return round(stats.kendalltau(z.f1_stage,z.pooled).statistic,2)
print("Kendall, 7 distinct detectors (near-duplicates removed):"); print(pd.DataFrame({**{"file "+s:{k:tau(M[s],k,sub) for k in DS} for s in M},**{"capture "+s:{k:tau(C[s],k+"_chrono",sub) for k in ["CICIDS2017","TON_IoT","UNSW_NB15"]} for s in C}}).to_string())
print("without CICIDS2017: delay cost",[round((L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL[1:]].mean().mean(),3) for m in D4] if False else None)
S5=N5; print("delay cost Edge+TON only:",[round((L[8].loc[m].pooled-G[8].loc[m].pooled).unstack(0)[BL[1:]].mean().mean(),3) for m in D4]); print("blocks gain without CICIDS2017:",round(g["blocks"].drop("CICIDS2017").mean(),3),"background:",round(g["blocksbg"].drop("CICIDS2017").mean(),3))
print("\nALL CHECKS:",sum(ok),"of",len(ok),"match")
