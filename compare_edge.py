"""Primary comparisons of PROTOCOL_edge_readout.md: node-readout (ton_res) against edge-readout (ton_res_edge) runs."""
import glob
import json
import os

import numpy as np
from scipy import stats

MAIN = "TMAGSL-ID"
REUSED = ["MLP (no graph)", "Random Forest"]


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*__s*.json")):
        r = json.load(open(f))
        if not r["model"].startswith("Source"):
            out.setdefault(r["model"], {})[r["seed"]] = r
    return {m: [v[s] for s in sorted(v)] for m, v in out.items()}


def f1(runs):
    return np.array([r["f1"] for r in runs])


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); out[i] = min(1.0, run)
    return out


node, edge = load("ton_res"), load("ton_res_edge")
new = dict(edge, **{m: node[m] for m in REUSED})

print(f"{'model':34s} {'n':>3s} {'node F1':>8s} {'<.70':>4s} | {'n':>3s} {'new F1':>7s} {'std':>6s} {'95% CI':>17s} {'<.70':>4s} {'AUC':>6s} {'FPR':>6s} | {'p vs node':>9s}")
for m in sorted(new, key=lambda m: -f1(new[m]).mean()):
    a, b = f1(node[m]), f1(new[m])
    h = stats.t.ppf(0.975, len(b) - 1) * b.std(ddof=1) / np.sqrt(len(b))
    p = "reused" if m in REUSED else f"{stats.ttest_ind(b, a, equal_var=False).pvalue:.4f}"
    print(f"{m:34s} {len(a):3d} {a.mean():8.4f} {(a < .7).sum():4d} | {len(b):3d} {b.mean():7.4f} {b.std(ddof=1):6.4f} [{b.mean() - h:.4f},{b.mean() + h:.4f}] {(b < .7).sum():4d} "
          f"{np.mean([r['auc'] for r in new[m]]):6.4f} {np.mean([r['fpr'] for r in new[m]]):6.4f} | {p:>9s}")

others = [m for m in new if m != MAIN]
P = holm(np.array([stats.ttest_ind(f1(new[MAIN]), f1(new[m]), equal_var=False).pvalue for m in others]))
print("\nTMAGSL-ID (edge readout) against the others, Holm-adjusted:")
for m, p in zip(others, P):
    print(f"  {m:34s} diff {f1(new[MAIN]).mean() - f1(new[m]).mean():+.4f}  p {p:.4f}")

print("\nRobustness (mean F1): clean + five stress tests")
sc = list(new[MAIN][0]["robust"])
print(" ", sc)
for m in new:
    print(f"  {m:34s} {f1(new[m]).mean():.3f} " + " ".join(f"{np.mean([r['robust'][s]['f1'] for r in new[m]]):.3f}" for s in sc))
print("\nPer-class detection, TMAGSL-ID:", {c: round(float(np.mean([r['per_category'][c] for r in new[MAIN]])), 3) for c in new[MAIN][0]["per_category"]})
