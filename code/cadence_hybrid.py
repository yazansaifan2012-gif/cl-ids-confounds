#!/usr/bin/env python3
# =============================================================================
# Continual-IDS evaluation harness: every arm of the paper under ONE label-release
# schedule, plus two protocol arms that each break exactly one rule.
#
# The mixture arm CADENCE-H combines two experts:
#
#     F_B  batch expert   : XGBoost dual ensemble, retrained per stage on U_t
#                           (+ rehearsal buffer); a candidate is admitted only if
#                           it does not lower macro-F1 on the disjoint guard G_t
#     F_O  online expert  : Adaptive Random Forest (or SRP), learns per record
#                           after the stage has been scored
#
#     p_t(y|x) = w_t * p_B(y|x) + (1 - w_t) * p_O(y|x)
#
#     w_t = EMA( softmax( beta * [ phi_B(t), phi_O(t) ] )[0] )
#
# where phi_B(t), phi_O(t) are each expert's PREQUENTIAL macro-F1 on the whole
# stage t, computed from predictions SAVED BEFORE the stage's labels were
# released (default --gate prequential).  G_t is used ONLY for binary admission
# of the batch candidate; it does not set the weight.  (--gate guard scores both
# experts on G_t after learning U_t instead; kept as an ablation.)  w_t is
# applied to stage t+1.
#
# EVENT ORDER PER STAGE (identical for every method):
#   1. predict the whole stage with frozen models; SAVE predictions/scores
#   2. labels released
#   3. metrics (CL-F1, phi_B, phi_O, control mixtures) from the SAVED predictions
#   4. partition stage -> U_t (75%) | G_t (25%)
#   5. batch candidate on U_t (+replay); admission on G_t; online expert learns U_t
#   6. next-stage weight from step-3 scores; online expert learns G_t; buffer
#   7. retention on X_val and X_hist
#
# LABEL TIMING (identical for every method, including the online experts):
#   each chunk is scored in full by the current predictor, THEN labels are
#   released and every method updates.  No method learns from a sample before
#   the whole stage has been scored -- except the protocol arm PWPAE-interleaved,
#   which deliberately learns each record right after predicting it, to measure
#   the effect of the label-release schedule against PWPAE-fair.
#
# LEAKAGE-FREE GUARD: each chunk is partitioned once into U_t (75%, training)
#   and G_t (25%, guard).  Batch candidates never see G_t.
#
# INDEPENDENT HISTORICAL TEST: X_hist is carved out of the initialization
#   training portion and is never used for training, calibration or admission.
#
# Methods
#   Static-XGB   no update
#   CADENCE-B    U_t only,          guarded          (batch-only guard arm)
#   ER-XGB       U_t + buffer,      always accept
#   CADENCE-R    U_t + buffer,      guarded
#   ARF          online only, fair timing
#   PWPAE-fair   PWPAE ensemble,    fair timing
#   CADENCE-H    mixture of CADENCE-R (F_B) and ARF (F_O), prequentially weighted
#   Naive-XGB    U_t only,          always accept    (isolates admission vs CADENCE-B)
#   CADENCE-H-ng CADENCE-H with F_B always accepted   (isolates admission inside H)
#
# v4 arms (protocol A/Bs and the combination-rule benchmark):
#   PWPAE-interleaved  same PWPAE members, but predict-then-learn PER SAMPLE inside
#                      each stage (the earlier paper's schedule). Matched against
#                      PWPAE-fair: the ONLY variable is the label-release schedule.
#   CADENCE-R-leaky    identical candidate to CADENCE-R (fit on U_t + replay), but the
#                      admission slice is drawn FROM U_t, i.e. from records the
#                      candidate trained on. Matched against CADENCE-R: the ONLY
#                      variable is whether the guard overlaps the training data.
#   DWM                Kolter-Maloof Dynamic Weighted Majority over the SAME two
#                      experts as CADENCE-H: per-record correctness on the saved
#                      predictions multiplies an expert's weight by beta_dwm (0.5)
#                      once per stage after labels; weighted label vote. The parent
#                      rule of the prequential gate, run as a matched arm.
#
# v4 columns on every mixture row (CADENCE-H, CADENCE-H-ng, DWM), from saved scores:
#   f1_fix00 .. f1_fix10 : CL-F1 of a fixed weight w in {0.0,0.1,...,1.0}
#                          (fix00 = online alone, fix10 = batch alone)
#   disagree             : fraction of records where the two experts' argmax differ
#   oracle_union         : fraction of records at least one expert classifies correctly
# v4 columns on every row: n_guard, guard_min_class, sec_score, sec_fit
#
# CONTROLS logged on every CADENCE-H row from the SAME saved expert scores:
#   f1_fix50   : fixed w=0.5 mixture
#   f1_fixcal  : fixed w = w_0 (calibration-selected, never updated)
#   f1_hard    : hard selection of the expert that won the previous stage
#   w_raw      : softmax weight before smoothing; w = smoothed weight USED here
#
# Usage (server, Linux):
#   python3 cadence_hybrid.py --data-root ./data --seeds 42 123 456 --out hybrid_results.csv
# Smoke test:
#   python3 cadence_hybrid.py --data-root ./data --datasets IoT23 --seeds 42 --budget 8000 \
#       --methods Static-XGB CADENCE-R ARF CADENCE-H --out hybrid_smoke.csv
# Finer granularity (k sub-stages per stage; full retrain per sub-stage):
#   add  --substages 2
# =============================================================================
from __future__ import annotations
import argparse, importlib.util, os, sys, gc, warnings, time
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ALL_METHODS = ["Static-XGB", "Naive-XGB", "CADENCE-B", "ER-XGB", "CADENCE-R",
               "ARF", "PWPAE-fair", "CADENCE-H", "CADENCE-H-ng",
               "PWPAE-interleaved", "CADENCE-R-leaky", "DWM"]
# rerun-2 arms: the same three online-expert arms with Streaming Random Patches as F_O
SRP_METHODS = ["SRP", "CADENCE-H-srp", "DWM-srp"]
# rerun-2 dataset: raw CIC-IDS2017 flows merged in capture order (see prepare_cicids_raw.py)
CHRONO_CONFIG = dict(display="CICIDS2017 (chronological)",
                     path="cadence/datasets/CICIDS2017_chrono/cicids2017_chrono.csv",
                     label_col="Attack Type", n_samples=22_000,
                     drop_cols=["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"])
UNSW_CHRONO = dict(display="UNSW-NB15 (chronological)", path="", label_col="attack_cat", n_samples=25_000, drop_cols=["Stime"])
TON_CHRONO = dict(display="TON-IoT (chronological)", path="", label_col="type", n_samples=25_000, drop_cols=["ts", "uid"])
FIXW = [round(0.1 * i, 1) for i in range(11)]          # fixed-weight sweep


def load(p, name):
    s = importlib.util.spec_from_file_location(name, os.path.abspath(p))
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


# ---------------- metrics ---------------------------------------------------
def macro_f1(y, yp):
    from sklearn.metrics import f1_score
    return float(f1_score(y, yp, average="macro", zero_division=0))


def macro_fpr(y, yp, nc):
    y = np.asarray(y); yp = np.asarray(yp); out = []
    for c in range(nc):
        neg = (y != c)
        if neg.sum() == 0:
            continue
        fp = ((yp == c) & neg).sum(); tn = (neg & (yp != c)).sum()
        out.append(fp / max(1, fp + tn))
    return float(np.mean(out)) if out else 0.0


def split_chunk(Xb, yb, NC, seed, guard_frac=0.25):
    """Partition ONCE into U (train) and G (guard). Candidates never see G."""
    from sklearn.model_selection import train_test_split as tts
    mn = np.bincount(yb, minlength=NC).min()
    try:
        return tts(Xb, yb, test_size=guard_frac, random_state=seed,
                   stratify=yb if mn >= 2 else None)
    except Exception:
        return tts(Xb, yb, test_size=guard_frac, random_state=seed)


# ---------------- batch expert (identical CADENCE XGBoost backbone) ---------
class BatchExpert:
    """XGBoost dual ensemble. Calibration on X_val only. Returns normalized,
    threshold-adjusted class scores so it can be mixed with the online expert."""
    def __init__(self, C, Xv, yv, NC, seed, rounds):
        self.C, self.Xv, self.yv, self.NC, self.seed, self.rounds = C, Xv, yv, NC, seed, rounds
        self.M = None

    def train(self, X, y):
        import xgboost as xgb
        C, NC = self.C, self.NC
        Xa, ya = C.smote_safe(X, y, NC, ratio=0.55, k=3, severe=False, seed=self.seed)
        bw = C.eff_num_weights(ya)
        m1 = C._train_xgb(Xa, ya, self.Xv, self.yv, NC, bw, "main", self.rounds)
        p = m1.predict(xgb.DMatrix(Xa)).reshape(-1, NC).astype(np.float32)
        m2 = C._train_xgb(Xa, ya, self.Xv, self.yv, NC,
                          C.focal_proxy_weights(ya, p, gamma=1.5, base_w=bw),
                          "div", self.rounds)
        w1, w2 = C._val_weights(m1, m2, self.Xv, self.yv, NC)
        th = C.calibrate_thresholds(C._ensemble_probs(m1, m2, self.Xv, NC, w1, w2),
                                    self.yv, NC, 30)
        return (m1, m2, w1, w2, th)

    def scores(self, M, X):
        """Threshold-adjusted, row-normalized scores in [0,1]^NC."""
        m1, m2, w1, w2, th = M
        p = self.C._ensemble_probs(m1, m2, X, self.NC, w1, w2)
        s = p / (np.asarray(th, dtype=np.float32) + 1e-9)
        s = s / np.maximum(s.sum(1, keepdims=True), 1e-12)
        return s.astype(np.float32)

    def predict(self, M, X):
        return self.scores(M, X).argmax(1)

    def f1(self, M, X, y):
        return macro_f1(y, self.predict(M, X))


# ---------------- online expert (river ARF, fair timing) --------------------
class OnlineExpert:
    def __init__(self, NC, seed, n_models=10, kind="arf"):
        from river import forest
        self.NC = NC
        if kind == "srp":
            from river import ensemble, tree
            self.m = ensemble.SRPClassifier(model=tree.HoeffdingTreeClassifier(grace_period=50),
                                            n_models=n_models, seed=seed)
        else:
            self.m = forest.ARFClassifier(n_models=n_models, seed=seed)

    @staticmethod
    def _d(x):
        return {i: float(v) for i, v in enumerate(x)}

    def learn(self, X, y):
        for x, yy in zip(X, y):
            self.m.learn_one(self._d(x), int(yy))

    def scores(self, X):
        out = np.zeros((len(X), self.NC), dtype=np.float32)
        for i, x in enumerate(X):
            try:
                pr = self.m.predict_proba_one(self._d(x)) or {}
            except Exception:
                pr = {}
            if pr:
                for k, v in pr.items():
                    k = int(k)
                    if 0 <= k < self.NC:
                        out[i, k] = v
            else:
                out[i, :] = 1.0 / self.NC
        s = out.sum(1, keepdims=True)
        return out / np.maximum(s, 1e-12)

    def predict(self, X):
        return self.scores(X).argmax(1)

    def f1(self, X, y):
        return macro_f1(y, self.predict(X))


# ---------------- PWPAE with FAIR (batch-delayed) label timing --------------
class PWPAEFair:
    def __init__(self, NC, seed):
        from river import forest, ensemble, tree, drift
        self.NC = NC
        self.members = [
            ("ARF-ADWIN", forest.ARFClassifier(n_models=3, seed=seed, drift_detector=drift.ADWIN())),
            ("ARF-PH",    forest.ARFClassifier(n_models=3, seed=seed, drift_detector=drift.PageHinkley())),
            ("SRP-ADWIN", ensemble.SRPClassifier(model=tree.HoeffdingTreeClassifier(grace_period=50),
                                                  n_models=3, seed=seed, drift_detector=drift.ADWIN())),
            ("SRP-PH",    ensemble.SRPClassifier(model=tree.HoeffdingTreeClassifier(grace_period=50),
                                                  n_models=3, seed=seed, drift_detector=drift.PageHinkley())),
        ]
        self.acc = {n: [1e-6, 1e-6] for n, _ in self.members}

    @staticmethod
    def _d(x):
        return {i: float(v) for i, v in enumerate(x)}

    def learn(self, X, y):
        for x, yy in zip(X, y):
            xi = self._d(x)
            for n, mdl in self.members:
                mdl.learn_one(xi, int(yy))

    def predict(self, X, y_for_acc=None):
        """Score the WHOLE chunk with the current members, then (optionally)
        update running accuracies.  No member learns inside this call."""
        preds = np.zeros(len(X), dtype=int)
        member_preds = {n: [] for n, _ in self.members}
        for i, x in enumerate(X):
            xi = self._d(x); agg = {}
            for n, mdl in self.members:
                w = self.acc[n][0] / self.acc[n][1]
                try:
                    pr = mdl.predict_proba_one(xi) or {}
                except Exception:
                    pr = {}
                for k, v in pr.items():
                    agg[k] = agg.get(k, 0.0) + w * v
                member_preds[n].append(int(max(pr, key=pr.get)) if pr else -1)
            preds[i] = int(max(agg, key=agg.get)) if agg else 0
        self.last_member_preds = {n: np.asarray(v) for n, v in member_preds.items()}
        if y_for_acc is not None:
            self.update_acc(self.last_member_preds, y_for_acc)
        return preds

    def update_acc(self, member_preds, y):
        """Performance weights: call only when the labels y have been released."""
        for n, _ in self.members:
            self.acc[n][1] += len(y)
            self.acc[n][0] += int((member_preds[n] == np.asarray(y)).sum())

    def f1(self, X, y):
        return macro_f1(y, self.predict(X))

    def predict_learn_interleaved(self, X, y):
        """Per-sample test-then-train INSIDE the stage: predict x_i, then every
        member learns (x_i, y_i) and its running accuracy is updated, before
        x_{i+1} is predicted.  This is the schedule the earlier paper used for
        PWPAE and is the A/B partner of predict()."""
        preds = np.zeros(len(X), dtype=int)
        for i, (x, yy) in enumerate(zip(X, y)):
            xi = self._d(x); agg = {}
            for n, mdl in self.members:
                w = self.acc[n][0] / self.acc[n][1]
                try:
                    pr = mdl.predict_proba_one(xi) or {}
                except Exception:
                    pr = {}
                for k, v in pr.items():
                    agg[k] = agg.get(k, 0.0) + w * v
                mp = int(max(pr, key=pr.get)) if pr else -1
                self.acc[n][1] += 1; self.acc[n][0] += int(mp == int(yy))
            preds[i] = int(max(agg, key=agg.get)) if agg else 0
            for n, mdl in self.members:
                mdl.learn_one(xi, int(yy))
        return preds


# ---------------- exemplar buffer -------------------------------------------
class Buffer:
    def __init__(self, cap_per_class, seed):
        self.cap = cap_per_class; self.rng = np.random.default_rng(seed)
        self.X = None; self.y = None

    def add(self, X, y):
        self.X = X.copy() if self.X is None else np.vstack([self.X, X])
        self.y = y.copy() if self.y is None else np.concatenate([self.y, y])
        keep = []
        for c in np.unique(self.y):
            ci = np.where(self.y == c)[0]
            if len(ci) > self.cap:
                ci = self.rng.choice(ci, self.cap, replace=False)
            keep.append(ci)
        k = np.concatenate(keep); self.X = self.X[k]; self.y = self.y[k]

    def get(self):
        return (self.X, self.y) if self.X is not None else (None, None)


def admit_decision(yg, pc, pm, mode, a, B, rng):
    """Admission of the batch candidate on the disjoint guard slice.
    strict    : F1(cand) >= F1(current)                      (v4 rule)
    margin    : F1(cand) >= F1(current) + a.admit_margin
    bootstrap : P_boot[F1(cand) - F1(current) >= 0] >= a.admit_conf
    With B>0 also records the bootstrap stability of the strict decision."""
    fc, fm = macro_f1(yg, pc), macro_f1(yg, pm)
    st = dict(g_f1_cand=fc, g_f1_cur=fm)
    if B > 0 or mode == "bootstrap":
        n = len(yg); d = np.empty(B or 200)
        for b in range(len(d)):
            i = rng.integers(0, n, n)
            d[b] = macro_f1(yg[i], pc[i]) - macro_f1(yg[i], pm[i])
        st["g_p_better"] = float((d >= 0).mean())
        st["g_stab"] = float(np.mean((d >= 0) == (fc >= fm)))
    if mode == "strict":
        acc = fc >= fm
    elif mode == "margin":
        acc = fc >= fm + float(getattr(a, "admit_margin", 0.01))
    else:
        acc = st["g_p_better"] >= float(getattr(a, "admit_conf", 0.9))
    return bool(acc), st



# ---------------- the gate --------------------------------------------------
def gate_weight(f1_B, f1_O, beta):
    z = np.array([f1_B, f1_O], dtype=np.float64) * beta
    z -= z.max()
    e = np.exp(z)
    return float(e[0] / e.sum())


def dwm_vote(sB, sO, lwB, lwO):
    """Weighted label vote of two experts (DWM). Ties go to the batch expert."""
    yB, yO = sB.argmax(1), sO.argmax(1)
    wB, wO = np.exp(lwB), np.exp(lwO)
    return np.where(wB >= wO, yB, yO)


# ---------------- one run of one method --------------------------------------
def run_method(C, method, seed, a, Xtr, ytr, Xv, yv, Xhist, yhist, X_str, y_str, NC):
    T, k = 8, a.substages
    rows = []
    BE = BatchExpert(C, Xv, yv, NC, seed, a.rounds)

    # ---- initialise experts ------------------------------------------------
    # v10: independently trained fixed-weight and hard-selection mixtures (same experts,
    # same guard, same buffer as CADENCE-H; only the combination rule differs)
    is_fix = method.startswith("FixW-"); fixw = float(method.split("-", 1)[1]) if is_fix else None
    is_hard = method == "HardSel"
    is_HR = method == "CADENCE-HR"         # v10: retention-aware gate (probe reservoir from guard slices)
    is_H = method in ("CADENCE-H", "CADENCE-H-ng", "CADENCE-H-srp") or is_fix or is_hard or is_HR
    is_DWM = method in ("DWM", "DWM-srp")
    is_mix = is_H or is_DWM
    is_PW = method in ("PWPAE-fair", "PWPAE-interleaved")
    is_online_only = method in ("ARF", "SRP")
    online_kind = "srp" if (method == "SRP" or method.endswith("-srp")) else "arf"
    MB = BE.train(Xtr, ytr) if method not in ("ARF", "SRP", "PWPAE-fair", "PWPAE-interleaved") else None
    OE = PE = None
    if is_online_only or is_mix:
        OE = OnlineExpert(NC, seed, n_models=a.arf_models, kind=online_kind)
        idx = np.arange(len(ytr))
        if len(idx) > a.warm:
            idx = np.random.default_rng(seed).choice(idx, a.warm, replace=False)
        OE.learn(Xtr[idx], ytr[idx])
    if is_PW:
        PE = PWPAEFair(NC, seed)
        idx = np.arange(len(ytr))
        if len(idx) > a.warm:
            idx = np.random.default_rng(seed).choice(idx, a.warm, replace=False)
        PE.learn(Xtr[idx], ytr[idx])

    buf = Buffer(a.buffer_per_class, seed); buf.add(Xtr, ytr)
    guarded = method in ("CADENCE-B", "CADENCE-R", "CADENCE-H", "CADENCE-R-leaky", "DWM", "CADENCE-H-srp", "DWM-srp") or is_fix or is_hard or is_HR
    leaky = method == "CADENCE-R-leaky"
    use_buf = method in ("ER-XGB", "CADENCE-R", "CADENCE-H", "CADENCE-H-ng", "CADENCE-R-leaky", "DWM", "CADENCE-H-srp", "DWM-srp") or is_fix or is_hard or is_HR
    lwB = lwO = 0.0                        # DWM log-weights (start equal)

    # initial gate weight from the calibration split (not test data)
    w = 1.0; w_cal = None; prev_winner = None
    dump = {"sB": [], "sO": [], "y": [], "hB": [], "hO": []} if (getattr(a, "dump_scores", None) and is_mix) else None
    if is_mix:
        f1B_val, f1O_val = BE.f1(MB, Xv, yv), OE.f1(Xv, yv)
        w = gate_weight(f1B_val, f1O_val, a.beta)
        w_cal = w                          # fixed calibration-selected weight (control)
        prev_winner = "B" if w >= 0.5 else "O"
        if is_fix:
            w = fixw
        if is_hard:
            w = 1.0 if prev_winner == "B" else 0.0
        if dump is not None:
            dump["val_f1"] = np.array([f1B_val, f1O_val])

    # v10 protocol options (defaults reproduce v4 exactly)
    L = int(getattr(a, "label_delay", 0) or 0)            # label delay in chunks
    gfrac = float(getattr(a, "guard_frac", 0.25) or 0.25)
    lab_frac = float(getattr(a, "label_frac", 1.0) or 1.0)
    p_rate = float(getattr(a, "poison_rate", 0.0) or 0.0)
    admit = getattr(a, "admit", "strict") or "strict"
    gboot = int(getattr(a, "guard_boot", 0) or 0)
    gmin = int(getattr(a, "guard_min_support", 0) or 0)
    sparse_pol = getattr(a, "sparse_policy", "evaluate") or "evaluate"
    lab_rng = np.random.default_rng(seed + 9001)          # only used when an option is active
    boot_rng = np.random.default_rng(seed + 9002)
    probe = Buffer(int(getattr(a, "probe_per_class", 30) or 30), seed + 11) if is_HR else None
    queue = []                                             # chunks waiting for their labels

    stages = np.array_split(np.arange(len(y_str)), T)
    for bi, sidx in enumerate(stages):
        chunks = np.array_split(sidx, k)
        for ci, idx in enumerate(chunks):
            Xb, yb = X_str[idx], y_str[idx]
            rec = dict(stage=bi, sub=ci, n=len(yb))

            # ---- 1. SCORE the chunk with the current predictor (no learning) ----
            f1B = f1O = np.nan; ctrl = {}; sB = sO = mpreds = None
            t_score = time.time()
            if method in ("Static-XGB", "Naive-XGB", "CADENCE-B", "ER-XGB", "CADENCE-R", "CADENCE-R-leaky"):
                yp = BE.predict(MB, Xb)
            elif is_online_only:
                yp = OE.predict(Xb)
            elif method == "PWPAE-fair":
                yp = PE.predict(Xb); mpreds = PE.last_member_preds   # weights updated at label release
            elif method == "PWPAE-interleaved":
                yp = PE.predict_learn_interleaved(Xb, yb)        # learns INSIDE scoring
            elif is_mix:
                sB = BE.scores(MB, Xb); sO = OE.scores(Xb)          # SAVED scores
                if is_DWM:
                    yp = dwm_vote(sB, sO, lwB, lwO)
                else:
                    yp = (w * sB + (1.0 - w) * sO).argmax(1)
                # ---- metrics from the SAVED scores (labels are only used for scoring) ----
                yB_, yO_ = sB.argmax(1), sO.argmax(1)
                f1B = macro_f1(yb, yB_); f1O = macro_f1(yb, yO_)
                ctrl = dict(
                    f1_fix50=macro_f1(yb, (0.5 * sB + 0.5 * sO).argmax(1)),
                    f1_fixcal=macro_f1(yb, (w_cal * sB + (1 - w_cal) * sO).argmax(1)) if w_cal is not None else np.nan,
                    f1_hard=(f1B if prev_winner == "B" else f1O),
                    changed_vs_best=float(np.mean(yp != (sB if f1B >= f1O else sO).argmax(1))),
                    disagree=float(np.mean(yB_ != yO_)),
                    oracle_union=float(np.mean((yB_ == yb) | (yO_ == yb))),
                )
                for fw in FIXW:
                    ctrl["f1_fix%02d" % int(round(fw * 10))] = macro_f1(yb, (fw * sB + (1 - fw) * sO).argmax(1))
                if dump is not None:
                    dump["sB"].append(sB.astype(np.float32)); dump["sO"].append(sO.astype(np.float32)); dump["y"].append(yb.astype(np.int16))
            rec["sec_score"] = time.time() - t_score
            rec.update(f1=macro_f1(yb, yp), fpr=macro_fpr(yb, yp, NC),
                       f1_B=f1B, f1_O=f1O,
                       w=(w if is_H else (float(np.exp(lwB) / (np.exp(lwB) + np.exp(lwO))) if is_DWM else np.nan)),
                       **ctrl)
            # full confusion matrix (rows = true, cols = predicted): any metric can be recomputed later,
            # e.g. macro-F1 pooled over the stream, which is not dominated by single-class stages
            cm_ = np.zeros((NC, NC), dtype=int); np.add.at(cm_, (np.asarray(yb, int), np.asarray(yp, int)), 1)
            rec["cm"] = "|".join(" ".join(map(str, r_)) for r_ in cm_); rec["acc"] = float(np.trace(cm_) / max(1, cm_.sum()))
            # macro-F1 over the WHOLE stage, whatever the number of chunks: the only F1 that is
            # comparable between different --substages values (equals f1 when substages=1)
            if ci == 0:
                st_y, st_p = [], []
            st_y.append(yb); st_p.append(yp)
            rec["f1_stage"] = macro_f1(np.concatenate(st_y), np.concatenate(st_p)) if ci == len(chunks) - 1 else np.nan

            # ---- label release: chunk scored L chunks ago (L=0: this chunk) -------
            queue.append(dict(X=Xb, y=yb, sB=sB, sO=sO, f1B=f1B, f1O=f1O, mp=mpreds))
            rel = queue.pop(0) if len(queue) > L else None
            accepted = None; attempted = False
            t_fit = time.time()
            if rel is not None:
                Xr, yr = rel["X"], rel["y"]; keep = np.arange(len(yr))
                if lab_frac < 1.0:                               # only a fraction of records gets a label
                    m_ = lab_rng.random(len(yr)) < lab_frac
                    Xr, yr, keep = Xr[m_], yr[m_], keep[m_]
                if p_rate > 0.0 and len(yr):                     # label-flip poisoning of released labels
                    fl = lab_rng.random(len(yr)) < p_rate
                    yr = yr.copy()
                    yr[fl] = (yr[fl] + lab_rng.integers(1, NC, fl.sum())) % NC
                    rec["n_poisoned"] = int(fl.sum())
                if len(yr) < 10:
                    rel = None                                    # too few labels to learn from
            rec["released"] = rel is not None
            if rel is not None:
                rf1B, rf1O = rel["f1B"], rel["f1O"]              # prequential F1 of the released chunk
                if is_mix and (lab_frac < 1.0 or p_rate > 0.0):  # only from labels the system actually received
                    rf1B = macro_f1(yr, rel["sB"][keep].argmax(1)); rf1O = macro_f1(yr, rel["sO"][keep].argmax(1))
                if PE is not None and rel["mp"] is not None:
                    PE.update_acc({n_: v_[keep] for n_, v_ in rel["mp"].items()}, yr)
                # ---- 2. labels released: partition, build candidate ---------------
                Xu, Xg, yu, yg = split_chunk(Xr, yr, NC, seed, guard_frac=gfrac) if gfrac != 0.25 else split_chunk(Xr, yr, NC, seed)
                cg = np.bincount(yg, minlength=NC)
                rec["n_guard"] = int(len(yg)); rec["guard_min_class"] = int(cg[cg > 0].min())
                if method in ("Naive-XGB", "CADENCE-B", "ER-XGB", "CADENCE-R", "CADENCE-H", "CADENCE-H-ng",
                              "CADENCE-R-leaky", "DWM", "CADENCE-H-srp", "DWM-srp") or is_fix or is_hard or is_HR:
                    attempted = True
                    if use_buf:
                        bX, bY = buf.get()
                        cand = BE.train(np.vstack([Xu, bX]), np.concatenate([yu, bY]))
                    else:
                        cand = BE.train(Xu, yu)
                    if guarded:
                        if leaky:
                            # admission slice drawn FROM the candidate's own training
                            # records (same size as G_t): the earlier paper's overlap.
                            _, Xg_a, _, yg_a = split_chunk(Xu, yu, NC, seed, guard_frac=min(0.99, len(yg) / max(1, len(yu))))
                        else:
                            Xg_a, yg_a = Xg, yg
                        pc, pm = BE.predict(cand, Xg_a), BE.predict(MB, Xg_a)
                        accepted, gst = admit_decision(yg_a, pc, pm, admit, a, gboot, boot_rng)
                        rec.update(gst)
                        if gmin > 0 and rec["guard_min_class"] < gmin and sparse_pol != "evaluate":
                            accepted = (sparse_pol == "accept"); rec["guard_sparse"] = True
                        if accepted:
                            MB = cand
                    else:
                        MB = cand; accepted = True

                # ---- 3. online expert learns U_t (G_t still unseen by everyone) ----
                if is_HR:                                         # part of G_t becomes a retention probe
                    Xg_rest, Xp_, yg_rest, yp_ = split_chunk(Xg, yg, NC, seed, guard_frac=0.2)
                else:
                    Xg_rest, yg_rest = Xg, yg
                if OE is not None:
                    OE.learn(Xu, yu)
                if PE is not None and method == "PWPAE-fair":
                    PE.learn(Xu, yu)

                # ---- 4. gate ------------------------------------------------------
                if is_fix:
                    rec.update(w_next=w)
                elif is_hard:
                    prev_winner = "B" if rf1B >= rf1O else "O"
                    w = 1.0 if prev_winner == "B" else 0.0
                    rec.update(w_next=w)
                elif is_H:
                    if is_HR:
                        lam = float(getattr(a, "ret_lambda", 0.5))
                        pX, pY = probe.get()
                        if pX is not None and len(pY):
                            rB, rO = BE.f1(MB, pX, pY), OE.f1(pX, pY)
                            fB, fO = lam * rf1B + (1 - lam) * rB, lam * rf1O + (1 - lam) * rO
                            rec.update(probe_f1_B=rB, probe_f1_O=rO, n_probe=int(len(pY)))
                        else:
                            fB, fO = rf1B, rf1O
                    elif a.gate == "prequential":
                        fB, fO = rf1B, rf1O
                    else:
                        fB, fO = BE.f1(MB, Xg, yg), OE.f1(Xg, yg)
                    w_new = gate_weight(fB, fO, a.beta)
                    w = a.w_ema * w_new + (1.0 - a.w_ema) * w
                    prev_winner = "B" if fB >= fO else "O"
                    rec.update(gate_f1_B=fB, gate_f1_O=fO, w_raw=w_new, w_next=w)
                if is_DWM:
                    # Kolter-Maloof update from the SAVED predictions of the released chunk
                    nB = int((rel["sB"][keep].argmax(1) != yr).sum()); nO = int((rel["sO"][keep].argmax(1) != yr).sum())
                    lwB += nB * np.log(a.beta_dwm); lwO += nO * np.log(a.beta_dwm)
                    m_ = max(lwB, lwO); lwB -= m_; lwO -= m_          # normalise (log-space)
                    prev_winner = "B" if rf1B >= rf1O else "O"     # for the f1_hard control
                    rec.update(dwm_wrong_B=nB, dwm_wrong_O=nO, w_next=float(np.exp(lwB) / (np.exp(lwB) + np.exp(lwO))))

                # ---- 5. now the online experts may learn G_t as well -------------
                if OE is not None:
                    OE.learn(Xg_rest, yg_rest)
                if PE is not None and method == "PWPAE-fair":
                    PE.learn(Xg, yg)
                if is_HR:
                    buf.add(np.vstack([Xu, Xg_rest]), np.concatenate([yu, yg_rest])); probe.add(Xp_, yp_)
                else:
                    buf.add(Xr, yr)
            rec["sec_fit"] = time.time() - t_fit

            # ---- 6. retention: protected set vs INDEPENDENT historical set ----
            if is_online_only:
                rv, rh = OE.f1(Xv, yv), OE.f1(Xhist, yhist)
            elif is_PW:
                rv, rh = PE.f1(Xv, yv), PE.f1(Xhist, yhist)
            elif is_DWM:
                def mixpred(X):
                    return dwm_vote(BE.scores(MB, X), OE.scores(X), lwB, lwO)
                rv, rh = macro_f1(yv, mixpred(Xv)), macro_f1(yhist, mixpred(Xhist))
            elif is_H:
                def mixpred(X):
                    return (w * BE.scores(MB, X) + (1 - w) * OE.scores(X)).argmax(1)
                rv, rh = macro_f1(yv, mixpred(Xv)), macro_f1(yhist, mixpred(Xhist))
            else:
                rv, rh = BE.f1(MB, Xv, yv), BE.f1(MB, Xhist, yhist)
            rec.update(ret_val=rv, ret_hist=rh, accepted=accepted, attempted=attempted)
            if dump is not None:
                # expert scores on X_hist after this stage's updates: lets any combination rule's
                # retention be replayed offline as well
                dump["hB"].append(BE.scores(MB, Xhist).astype(np.float32)); dump["hO"].append(OE.scores(Xhist).astype(np.float32))
            rows.append(rec)
            gc.collect()
    if dump is not None:
        os.makedirs(a.dump_scores, exist_ok=True)
        def _obj(L):
            o = np.empty(len(L), dtype=object)
            for i_, v_ in enumerate(L): o[i_] = v_
            return o
        np.savez_compressed(os.path.join(a.dump_scores, "%s_%s_s%d.npz" % (getattr(a, "_ds", "ds"), method, seed)),
                            sB=_obj(dump["sB"]), sO=_obj(dump["sO"]),
                            y=_obj(dump["y"]), hB=_obj(dump["hB"]),
                            hO=_obj(dump["hO"]), yhist=yhist.astype(np.int16),
                            val_f1=dump["val_f1"], beta=a.beta, w_ema=a.w_ema, NC=NC, label_delay=L)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="cadence_core.py")
    ap.add_argument("--runner", default="cadence_runner.py")
    ap.add_argument("--temporal", default="cadence_temporal.py")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--datasets", nargs="+",
                    default=["TON_IoT", "CICIDS2017", "Edge_IIoTset",
                             "UNSW_NB15", "IoT23", "MQTTset"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--rounds", type=int, default=160)
    ap.add_argument("--buffer-per-class", type=int, default=200)
    ap.add_argument("--hist-frac", type=float, default=0.20)
    ap.add_argument("--substages", type=int, default=1,
                    help="chunks per stage (finer adaptation granularity)")
    ap.add_argument("--gate", choices=["prequential", "guard"], default="prequential",
                    help="signal that sets the trust weight (see run_method)")
    ap.add_argument("--beta", type=float, default=30.0,
                    help="gate sharpness: w = softmax(beta*[F1_B, F1_O])[0]")
    ap.add_argument("--w-ema", type=float, default=0.7,
                    help="weight on the NEW gate value (1.0 = no smoothing)")
    ap.add_argument("--beta-dwm", type=float, default=0.5,
                    help="DWM penalty per wrong record (Kolter & Maloof default 0.5)")
    ap.add_argument("--arf-models", type=int, default=10)
    ap.add_argument("--warm", type=int, default=4000,
                    help="init samples used to warm-start the online experts")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--prep", choices=["leakfree", "legacy"], default="leakfree",
                    help="leakfree (v10): scaler/zero-variance fitted on train+calibration only, X_hist excluded; legacy reproduces v4")
    ap.add_argument("--sampling", choices=["balanced", "natural"], default="balanced",
                    help="balanced class-floor subsample (v4) or class priors of the released file")
    ap.add_argument("--order", choices=["file", "time", "mixed", "blocks", "blocksbg", "blocks_fix", "blocksbg_fix"], default="file",
                    help="stream order: released-file order (default) or timestamp order (rerun 2)")
    ap.add_argument("--time-col", default=None, help="timestamp column name (auto-detected if omitted)")
    ap.add_argument("--dump-scores", default=None,
                    help="directory: save per-stage expert scores of every mixture arm (enables offline nested gate tuning)")
    g = ap.add_argument_group("v10 protocol options (defaults reproduce v4)")
    g.add_argument("--label-delay", type=int, default=0, help="labels of a chunk arrive L chunks after it is scored")
    g.add_argument("--guard-frac", type=float, default=0.25, help="fraction of released labels held out as admission guard")
    g.add_argument("--admit", choices=["strict", "margin", "bootstrap"], default="strict")
    g.add_argument("--admit-margin", type=float, default=0.01)
    g.add_argument("--admit-conf", type=float, default=0.9)
    g.add_argument("--guard-boot", type=int, default=0, help="bootstrap resamples for decision-stability statistics")
    g.add_argument("--guard-min-support", type=int, default=0)
    g.add_argument("--sparse-policy", choices=["evaluate", "accept", "reject"], default="evaluate",
                   help="decision when the guard has fewer than --guard-min-support records in some present class")
    g.add_argument("--label-frac", type=float, default=1.0, help="fraction of released records that carry a label")
    g.add_argument("--poison-rate", type=float, default=0.0, help="fraction of released labels flipped to another class")
    g.add_argument("--probe-per-class", type=int, default=30, help="CADENCE-HR retention probe size per class")
    g.add_argument("--ret-lambda", type=float, default=0.5, help="CADENCE-HR: weight of prequential F1 vs probe F1")
    ap.add_argument("--out", default="hybrid_results.csv")
    a = ap.parse_args()

    from sklearn.model_selection import train_test_split as tts
    T = load(a.temporal, "cadence_temporal")
    C = T.load_core(a.core); R = T.load_runner(a.runner)
    C.DS_CONFIGS.setdefault("CICIDS2017_chrono", dict(CHRONO_CONFIG))
    C.DS_CONFIGS.setdefault("UNSW_NB15_chrono", dict(UNSW_CHRONO)); C.DS_CONFIGS.setdefault("TON_IoT_chrono", dict(TON_CHRONO))
    R.remap_paths(C, a.data_root)

    rows = []
    for ds in a.datasets:
        if ds not in C.DS_CONFIGS:
            print("skip", ds); continue
        for seed in a.seeds:
            print("\n==== %s seed=%d  (gate=%s, beta=%.0f, substages=%d) ====" % (ds, seed, a.gate, a.beta, a.substages), flush=True)
            if a.budget:
                C.DS_CONFIGS[ds]["n_samples"] = a.budget
            try:
                if a.prep == "leakfree":
                    Xtr, Xv, ytr, yv, Xhist, yhist, X_str, y_str, NC = T.load_temporal(
                        C, R, ds, seed, order=a.order, time_col=a.time_col, sampling=a.sampling, hist_frac=a.hist_frac)
                    Xtr_full = Xtr
                else:
                    Xtr_full, Xv, ytr_full, yv, X_str, y_str, NC = T.load_temporal(
                        C, R, ds, seed, order=a.order, time_col=a.time_col, sampling=a.sampling)
            except ValueError as e:
                print("    SKIP:", e, flush=True); continue
            if a.prep == "legacy":
                mn = np.bincount(ytr_full, minlength=NC).min()
                try:
                    Xtr, Xhist, ytr, yhist = tts(Xtr_full, ytr_full, test_size=a.hist_frac,
                                                 random_state=seed,
                                                 stratify=ytr_full if mn >= 2 else None)
                except Exception:
                    Xtr, Xhist, ytr, yhist = tts(Xtr_full, ytr_full, test_size=a.hist_frac,
                                                 random_state=seed)
            print("    train=%d val=%d hist=%d stream=%d classes=%d"
                  % (len(ytr), len(yv), len(yhist), len(y_str), NC), flush=True)
            a._ds = ds
            for m in a.methods:
                t0 = time.time()
                try:
                    rr = run_method(C, m, seed, a, Xtr, ytr, Xv, yv, Xhist, yhist,
                                    X_str, y_str, NC)
                    for r in rr:
                        r.update(dataset=ds, seed=seed, method=m, order=a.order, prep=a.prep, sampling=a.sampling,
                                 label_delay=a.label_delay, substages=a.substages, guard_frac=a.guard_frac,
                                 admit=a.admit, label_frac=a.label_frac, poison_rate=a.poison_rate)
                        rows.append(r)
                    pd.DataFrame(rows).to_csv(a.out, index=False)
                    d = pd.DataFrame(rr)
                    msg = "    %-12s CL-F1=%.4f  ret_hist=%.4f" % (m, d.f1.mean(), d.ret_hist.mean())
                    if m in ("CADENCE-H", "CADENCE-H-ng", "DWM", "CADENCE-H-srp", "DWM-srp", "HardSel", "CADENCE-HR") or m.startswith("FixW-"):
                        msg += "  |  F_B=%.4f F_O=%.4f  w=%.2f  fix50=%.4f hard=%.4f disagree=%.3f union=%.3f" % (
                            d.f1_B.mean(), d.f1_O.mean(), d.w.mean(), d.f1_fix50.mean(), d.f1_hard.mean(),
                            d.disagree.mean(), d.oracle_union.mean())
                        best = max(FIXW, key=lambda fw: d["f1_fix%02d" % int(round(fw * 10))].mean())
                        msg += "  bestfix=w%.1f:%.4f" % (best, d["f1_fix%02d" % int(round(best * 10))].mean())
                    if d.accepted.notna().any():
                        msg += "  acc=%.0f%%" % (100 * d.accepted.dropna().astype(float).mean())
                    print(msg + "  (%.0fs)" % (time.time() - t0), flush=True)
                except Exception as e:
                    import traceback
                    print("    %-12s FAILED: %r" % (m, e), flush=True); traceback.print_exc()
            del Xtr_full, Xtr, Xhist, Xv, X_str; gc.collect()

    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print("\n[saved]", a.out)
    if len(df):
        DR = ["CICIDS2017", "UNSW_NB15", "IoT23", "MQTTset"]
        per = df.groupby(["method", "dataset", "seed"])[["f1", "ret_hist"]].mean().reset_index()
        print("\n===== drift subset: CL-F1 / independent retention =====")
        print(per[per.dataset.isin(DR)].groupby("method")[["f1", "ret_hist"]].mean()
                .sort_values("f1", ascending=False).round(4).to_string())
        print("\n===== all six streams =====")
        print(per.groupby("method")[["f1", "ret_hist"]].mean()
                .sort_values("f1", ascending=False).round(4).to_string())
        print("\n===== per-dataset CL-F1 =====")
        print(per.pivot_table(index="dataset", columns="method", values="f1").round(4).to_string())


if __name__ == "__main__":
    main()
