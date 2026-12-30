#!/usr/bin/env python3
"""Checks that mixed, blocks_fix and blocksbg_fix share the initial set and the evaluated records.  python3 check_fixed_init.py DATA_ROOT [DATASET ...]"""
import sys, numpy as np, cadence_temporal as T
C=T.load_core("cadence_core.py"); R=T.load_runner("cadence_runner.py"); R.remap_paths(C,sys.argv[1]); ok=True
f=lambda X,y:sorted(map(tuple,np.c_[X,y].round(5).tolist()))
for ds in sys.argv[2:] or ["TON_IoT","CICIDS2017","Edge_IIoTset","UNSW_NB15","IoT23","MQTTset"]:
    L={o:T.load_temporal(C,R,ds,42,sampling="balanced",hist_frac=.2,order=o) for o in ["mixed","blocks_fix","blocksbg_fix"]}; A=L["mixed"]; ref=f(A[6],A[7])
    for o in ["blocks_fix","blocksbg_fix"]:
        B=L[o]; g=all(np.array_equal(A[i],B[i]) for i in range(6)) and f(B[6],B[7])==ref; ok&=g; print("CHECK",ds,o,"identical records" if g else "DIFFERENT","label changes",int((B[7][1:]!=B[7][:-1]).sum()),flush=True)
print("RECORD CHECK OK" if ok else "RECORD CHECK FAILED"); sys.exit(not ok)
