#!/usr/bin/env python3
"""Build time-stamped streams from the raw UNSW-NB15 and TON_IoT releases (constant memory).
   python3 prepare_chrono.py unsw data/UNSW_NB15_full                        data/UNSW_NB15_chrono/unsw_chrono.csv
   python3 prepare_chrono.py ton  ${TON_RAW:-data/TON_IoT_raw} data/TON_IoT_chrono/ton_chrono.csv
Pass 1 counts the classes. Pass 2 keeps every row of a class with at most CAP rows, otherwise a uniform random
subsample of about CAP rows. True class counts go to <out>.counts.json; the loader uses them for natural priors.
Rows are sorted later by the loader (--order time). Time and identifiers are never used as features."""
import sys, os, glob, json, re, numpy as np, pandas as pd
CAP=100_000; CH=500_000
UNSW="srcip,sport,dstip,dsport,proto,state,dur,sbytes,dbytes,sttl,dttl,sloss,dloss,service,Sload,Dload,Spkts,Dpkts,swin,dwin,stcpb,dtcpb,smeansz,dmeansz,trans_depth,res_bdy_len,Sjit,Djit,Stime,Ltime,Sintpkt,Dintpkt,tcprtt,synack,ackdat,is_sm_ips_ports,ct_state_ttl,ct_flw_http_mthd,is_ftp_login,ct_ftp_cmd,ct_srv_src,ct_srv_dst,ct_dst_ltm,ct_src_ltm,ct_src_dport_ltm,ct_dst_sport_ltm,ct_dst_src_ltm,attack_cat,Label".split(",")
TONNUM="src_port dst_port duration src_bytes dst_bytes missed_bytes src_pkts src_ip_bytes dst_pkts dst_ip_bytes dns_qclass dns_qtype dns_rcode".split()
TONDROP="uid src_ip dst_ip dns_query ssl_subject ssl_issuer http_uri http_user_agent http_orig_mime_types http_resp_mime_types weird_name weird_addl".split()
kind,raw,out=sys.argv[1:4]; raw=os.path.expanduser(raw)
num=lambda f:int(re.search(r"_(\d+)\.csv$",f).group(1))
if kind=="unsw":
    files=sorted([f for f in glob.glob(raw+"/UNSW-NB15_*.csv") if re.search(r"_[1-4]\.csv$",f)],key=num); want,tc,lc,dcol=4,"Stime","attack_cat",["srcip","sport","dstip","dsport","Ltime","Label"]
    cat=["proto","state","service"]; numeric=[c for c in UNSW if c not in cat+dcol+[lc]]
elif kind=="ton":
    files=sorted([f for f in glob.glob(raw+"/Network_dataset_*.csv") if re.search(r"_\d+\.csv$",f)],key=num); want,tc,lc,dcol=23,"ts","type",TONDROP+["label"]; numeric=TONNUM+["ts"]
else: sys.exit("first argument must be unsw or ton")
if len(files)!=want: sys.exit("STOP: expected %d files in %s, found %d"%(want,raw,len(files)))
def chunks(f):
    kw=dict(chunksize=CH,dtype=str,keep_default_na=False,encoding="utf-8-sig",encoding_errors="replace")
    if kind=="unsw":
        with open(f,encoding="utf-8-sig",errors="replace") as h: first=h.readline()
        if first.count(",")!=48: sys.exit("STOP: %s has %d columns, expected 49"%(f,first.count(",")+1))
        kw.update(names=UNSW,header=0 if first.lower().startswith("srcip") else None)
    for d in pd.read_csv(f,**kw):
        d.columns=[c.strip() for c in d.columns]
        miss={tc,lc}-set(d.columns)
        if miss: sys.exit("STOP: %s lacks column(s) %s"%(f,miss))
        y=d[lc].str.strip()
        if kind=="unsw":
            y=y.replace({"":"Normal","Backdoors":"Backdoor"}); bad=((y=="Normal")!=(d["Label"].str.strip()=="0")).sum()
            if bad: print("  WARNING %d rows: attack_cat and Label disagree"%bad)
        else: y=y.str.lower()
        d[lc]=y; yield d[y!=""]
cnt={}
for f in files:
    n=0
    for d in chunks(f):
        n+=len(d)
        for k,v in d[lc].value_counts().items(): cnt[k]=cnt.get(k,0)+int(v)
    print("  counted %-28s %9d rows"%(os.path.basename(f),n),flush=True)
print("true class counts:",cnt)
rng=np.random.default_rng(20261225); os.makedirs(os.path.dirname(out),exist_ok=True); tmp=out+".part"; cols=None; badv={}; badt=0; lo,hi=np.inf,-np.inf; kept=0
if os.path.exists(tmp): os.remove(tmp)
for f in files:
    for d in chunks(f):
        d=d[rng.random(len(d))<d[lc].map({k:min(1.0,CAP/v) for k,v in cnt.items()}).values].copy()
        d=d.drop(columns=[c for c in dcol if c in d]); 
        for c in numeric:
            if c in d:
                v=pd.to_numeric(d[c].str.strip(),errors="coerce"); b=int((v.isna()&~d[c].str.strip().isin(["","-"])).sum())
                if b: badv[c]=badv.get(c,0)+b
                d[c]=v
        ok=d[tc].notna()&(d[tc]>1e9)&(d[tc]<2e9); badt+=int((~ok).sum()); d=d[ok]; d[tc]=d[tc].astype(float)
        if not len(d): continue
        lo,hi=min(lo,d[tc].min()),max(hi,d[tc].max())
        if cols is None: cols=list(d.columns)
        if set(d.columns)!=set(cols): print("  WARNING %s: different columns %s"%(os.path.basename(f),set(d.columns)^set(cols)))
        d.reindex(columns=cols).to_csv(tmp,mode="a",header=kept==0,index=False); kept+=len(d)
os.replace(tmp,out); json.dump(cnt,open(out+".counts.json","w"),indent=1)
print("numeric cells that were not numbers (set to 0 by the loader):",badv or "none"); print("rows without a valid time, dropped:",badt)
print("time range: %s -> %s"%(pd.to_datetime(lo,unit="s"),pd.to_datetime(hi,unit="s"))); print("WRITTEN %s: %d rows, %d columns"%(out,kept,len(cols)))
