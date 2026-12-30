#!/usr/bin/env python3
"""Regression check: rows of two result CSVs must agree on every shared (dataset, seed, method, stage, sub).
   python3 compare_runs.py --a "../results/results_main_12arms.csv" --b v10_regress.csv"""
import argparse, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--tol", type=float, default=1e-9); a = ap.parse_args()
A, B = pd.read_csv(a.a), pd.read_csv(a.b)
key = [k for k in ["dataset", "seed", "method", "stage", "sub"] if k in A and k in B]
M = A.merge(B, on=key, suffixes=("_a", "_b"))
cols = [c for c in ["f1", "fpr", "ret_hist", "ret_val", "f1_B", "f1_O", "w"] if c + "_a" in M]
print("shared rows:", len(M), "| keys:", key)
bad = 0
# missing = method takes no accept/reject decision; must compare equal in pandas 2 and 3
norm = lambda c: c.map(lambda v: "none" if pd.isna(v) else str(v)).astype(object)
for c in cols:
    d = (M[c + "_a"] - M[c + "_b"]).abs()
    print("  %-9s max|diff| = %.3g" % (c, d.max())); bad += int((d > a.tol).sum())
if "accepted_a" in M:
    acc = (norm(M.accepted_a) != norm(M.accepted_b)).sum(); print("  accepted mismatches:", acc); bad += int(acc)
print("REGRESSION", "PASS" if bad == 0 and len(M) else "FAIL (%d differences)" % bad)
