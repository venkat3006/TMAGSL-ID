"""
tabular.py -- non-graph controls and the identity-rule diagnostic on the FULL dataset.

  Random Forest, HistGradientBoosting : per-flow classifiers on the same four feature views
  Source-host rule (diagnostic)       : "flow originates from a host whose training flows were
                                         attack-dominated" -- uses NO traffic features at all

The diagnostic quantifies how much of NF-UNSW-NB15-v3 is solvable from host identity alone
(see Section 4.1 of the revised manuscript).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from train import best_threshold, metrics

VIEWS = ["comm", "proto", "behav", "temp"]


def load(path):
    raw = torch.load(path)
    out = {}
    for s, sp in raw["splits"].items():
        X = np.concatenate([sp["x"][v].float().numpy() for v in VIEWS], 1)
        out[s] = (X, sp["y"].numpy(), sp["cat"].numpy(), sp["src"].numpy())
    dims = [raw["splits"]["train"]["x"][v].shape[1] for v in VIEWS]
    return out, raw, np.cumsum([0] + dims)


def perturb(X, kind, arg, off, seed):
    X = X.copy()
    if kind == "drop":
        i = VIEWS.index(arg); X[:, off[i]:off[i + 1]] = 0
    else:
        X += arg * np.random.RandomState(seed).randn(*X.shape).astype(np.float32)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    D, raw, off = load(a.cache)
    Xtr, ytr, _, _ = D["train"]; Xva, yva, _, _ = D["val"]; Xte, yte, cte, ste = D["test"]
    os.makedirs(a.out, exist_ok=True)
    seeds = [1000 + 17 * i for i in range(a.seeds)]

    # ---- diagnostic: source-host rule ----
    N = raw["n_nodes"]
    tr_src, tr_y = D["train"][3], ytr
    frac = np.bincount(tr_src, weights=tr_y, minlength=N) / np.maximum(np.bincount(tr_src, minlength=N), 1)
    attackers = frac >= 0.5
    p_te = attackers[ste].astype(np.float64)
    p_va = attackers[D["val"][3]].astype(np.float64)
    r = metrics(yte, np.clip(p_te + 1e-6 * np.random.RandomState(0).rand(len(p_te)), 0, 1), 0.5, cte, raw["cats"])
    r.update(model="Source-host rule (diagnostic)", seed=0, attacker_hosts=[raw["hosts"][i] for i in np.where(attackers)[0]])
    json.dump(r, open(os.path.join(a.out, "Source-host_rule__s0.json"), "w"))
    print("source-host rule F1:", r["f1"], r["attacker_hosts"], flush=True)

    def finish(name, seed, clf, t0):
        pv = clf.predict_proba(Xva)[:, 1]
        thr = best_threshold(yva, pv)
        pt = clf.predict_proba(Xte)[:, 1]
        res = metrics(yte, pt, thr, cte, raw["cats"])
        rob = {}
        for tag, (k, v) in {"drop_comm": ("drop", "comm"), "drop_proto": ("drop", "proto"), "drop_behav": ("drop", "behav"),
                            "drop_temp": ("drop", "temp"), "noise_1.0": ("noise", 1.0)}.items():
            pp = clf.predict_proba(perturb(Xte, k, v, off, seed + 7))[:, 1]
            m_ = metrics(yte, pp, thr)
            rob[tag] = {"f1": m_["f1"], "auc": m_["auc"], "ap": m_["ap"]}
        res.update(model=name, seed=seed, train_time_s=time.time() - t0, robust=rob, degenerate=False,
                   val_f1=metrics(yva, pv, thr)["f1"])
        tag = name.replace(" ", "_").replace("(", "").replace(")", "")
        json.dump(res, open(os.path.join(a.out, f"{tag}__s{seed}.json"), "w"))
        print(f"  {name} seed={seed}: F1={res['f1']:.4f} AUC={res['auc']:.4f} time={res['train_time_s']:.0f}s", flush=True)

    for sd in seeds:
        rs = np.random.RandomState(sd)
        sub = rs.rand(len(ytr)) < 0.5            # per-seed bagging so seeds are not identical
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=100, max_samples=0.1, min_samples_leaf=2, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=sd).fit(Xtr, ytr)
        finish("Random Forest", sd, rf, t0)
        t0 = time.time()
        hgb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, random_state=sd).fit(Xtr[sub], ytr[sub])
        finish("HistGradientBoosting", sd, hgb, t0)


if __name__ == "__main__":
    main()
