#!/usr/bin/env python3
# =============================================================================
# Offline replay of combination rules from per-stage expert-score dumps
# (cadence_hybrid.py --dump-scores DIR).  Because neither expert's training
# depends on the combination weight, any rule replayed here is identical to an
# independently trained arm using that rule (verified by --check against FixW-*
# arms run online).
#
#   python3 gate_lab.py --dumps DIR --method CADENCE-H --check results.csv
#   python3 gate_lab.py --dumps DIR --method CADENCE-H --nested --out nested.csv
#
# --nested : leave-one-stream-out selection of (beta, alpha) — for each target
#            stream the pair maximizing mean CL-F1 on the OTHER streams of the same
#            regime is frozen and evaluated on the target.  This answers the
#            reviewer concern that beta was set on the evaluation streams.
# =============================================================================
import argparse, glob, os, re, itertools
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

DR = ["CICIDS2017", "UNSW_NB15", "IoT23", "MQTTset"]
CI = ["TON_IoT", "Edge_IIoTset"]
BETAS = [5, 10, 20, 30, 50, 100]
ALPHAS = [0.3, 0.5, 0.7, 1.0]


def mf1(y, p):
    return float(f1_score(y, p, average="macro", zero_division=0))


def gate_weight(fB, fO, beta):
    z = np.array([fB, fO], dtype=np.float64) * beta
    z -= z.max(); e = np.exp(z)
    return float(e[0] / e.sum())


def load(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def replay(d, rule, beta=30.0, alpha=0.7, w_fixed=None):
    """Return (mean CL-F1, mean hist retention, per-stage weights) for a rule:
    'gate' (prequential softmax gate), 'fixed', 'hard'."""
    sB, sO, Y = d["sB"], d["sO"], d["y"]
    hB, hO, yh = d["hB"], d["hO"], d["yhist"]
    fBv, fOv = d["val_f1"]
    w = gate_weight(fBv, fOv, beta)
    prev = "B" if w >= 0.5 else "O"
    if rule == "fixed": w = w_fixed
    if rule == "hard": w = 1.0 if prev == "B" else 0.0
    L = int(d["label_delay"]) if "label_delay" in d else 0
    f1s, rets, ws = [], [], []
    for t in range(len(Y)):
        b, o, y = sB[t].astype(np.float32), sO[t].astype(np.float32), Y[t]
        ws.append(w)
        f1s.append(mf1(y, (w * b + (1 - w) * o).argmax(1)))
        r = t - L                                  # chunk whose labels arrive now
        if r >= 0:
            yr = Y[r]; fB, fO = mf1(yr, sB[r].astype(np.float32).argmax(1)), mf1(yr, sO[r].astype(np.float32).argmax(1))
        if r < 0:
            pass
        elif rule == "gate":
            w = alpha * gate_weight(fB, fO, beta) + (1 - alpha) * w
        elif rule == "hard":
            w = 1.0 if fB >= fO else 0.0
        hb, ho = hB[t].astype(np.float32), hO[t].astype(np.float32)
        rets.append(mf1(yh, (w * hb + (1 - w) * ho).argmax(1)))
    return float(np.mean(f1s)), float(np.mean(rets)), ws


def index(dumps, method):
    rx = re.compile(r"^(?P<ds>.+)_%s_s(?P<seed>\d+)\.npz$" % re.escape(method))
    out = {}
    for f in sorted(glob.glob(os.path.join(dumps, "*.npz"))):
        m = rx.match(os.path.basename(f))
        if m: out[(m["ds"], int(m["seed"]))] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True); ap.add_argument("--method", default="CADENCE-H")
    ap.add_argument("--check", default=None, help="results CSV: verify replay == online CADENCE-H and FixW-* arms")
    ap.add_argument("--nested", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    idx = index(a.dumps, a.method)
    if not idx: raise SystemExit("no dumps for method %s in %s" % (a.method, a.dumps))
    cache = {k: load(v) for k, v in idx.items()}
    print("[dumps] %d (dataset, seed) runs" % len(cache))

    if a.check:
        R = pd.read_csv(a.check)
        on = R.groupby(["method", "dataset", "seed"]).f1.mean()
        dev = []
        for (ds, sd), d in cache.items():
            f, _, _ = replay(d, "gate", float(d["beta"]), float(d["w_ema"]))
            if (a.method, ds, sd) in on: dev.append(abs(f - on[(a.method, ds, sd)]))
            for m in [m for m in R.method.unique() if m.startswith("FixW-")]:
                if (m, ds, sd) in on:
                    fx, _, _ = replay(d, "fixed", w_fixed=float(m.split("-", 1)[1]))
                    dev.append(abs(fx - on[(m, ds, sd)]))
            if ("HardSel", ds, sd) in on:
                fh, _, _ = replay(d, "hard", float(d["beta"])); dev.append(abs(fh - on[("HardSel", ds, sd)]))
        print("[check] replay vs online arms: %d comparisons, max |diff| = %.2e" % (len(dev), max(dev) if dev else float("nan")))

    if a.nested:
        grid = list(itertools.product(BETAS, ALPHAS))
        # per (dataset, seed, beta, alpha) CL-F1
        rows = []
        for (ds, sd), d in cache.items():
            for b, al in grid:
                f, r, _ = replay(d, "gate", b, al)
                rows.append(dict(dataset=ds, seed=sd, beta=b, alpha=al, f1=f, ret=r))
        G = pd.DataFrame(rows)
        per = G.groupby(["dataset", "beta", "alpha"]).f1.mean().reset_index()
        out = []
        for ds in sorted(G.dataset.unique()):
            regime = DR if ds in DR else CI if ds in CI else sorted(G.dataset.unique())
            pool = [x for x in regime if x != ds and x in set(G.dataset)]
            if not pool: pool = [x for x in G.dataset.unique() if x != ds]
            sel = per[per.dataset.isin(pool)].groupby(["beta", "alpha"]).f1.mean().idxmax()
            tgt = G[(G.dataset == ds) & (G.beta == sel[0]) & (G.alpha == sel[1])]
            orig = G[(G.dataset == ds) & (G.beta == 30) & (G.alpha == 0.7)]
            out.append(dict(dataset=ds, beta_sel=sel[0], alpha_sel=sel[1], f1_nested=tgt.f1.mean(),
                            f1_beta30=orig.f1.mean(), ret_nested=tgt.ret.mean(), selected_on=",".join(pool)))
        O = pd.DataFrame(out); print(O.round(4).to_string(index=False))
        print("\nsensitivity grid (mean CL-F1 over all runs):")
        print(G.groupby(["beta", "alpha"]).f1.mean().unstack().round(4).to_string())
        if a.out:
            O.to_csv(a.out, index=False); G.to_csv(a.out.replace(".csv", "_grid.csv"), index=False)


if __name__ == "__main__":
    main()
