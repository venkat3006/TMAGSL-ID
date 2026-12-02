"""
train.py -- model registry, one-seed trainer, and metrics.

Training protocol (identical for every neural model; chosen to remove the degenerate-seed
collapses of the earlier full-scale runs):
  * Adam, lr 1e-3, 1-epoch linear warm-up, global gradient-norm clipping at 1.0
  * class-weighted BCE with pos_weight = sqrt(n_neg / n_pos) (milder than n_neg / n_pos)
  * checkpoint selection and early stopping on validation average precision (threshold-free),
    the decision threshold is then tuned ONCE on the validation split
  * test metrics are computed on the untouched, chronologically-last 15% of flows
"""
import json
import math
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from gsl import BASE_VIEWS, Cfg, GData, GSLNet, MLPNet
from temporal import TemporalNet, TGNNet


# ---------------------------------------------------------------------------
# model registry
# ---------------------------------------------------------------------------
def registry():
    R = {}
    full = dict(exchange="graph", glob="cond", attn=True)
    R["TMAGSL-ID"] = lambda: Cfg(name="TMAGSL-ID", **full)
    R["TMAGSL-ID (hard rewiring)"] = lambda: Cfg(name="hard", rewire="hard", **full)
    R["TMAGSL-ID (static weights, no exchange)"] = lambda: Cfg(name="static", exchange="none", glob="static", attn=True)
    R["Fixed-uniform fusion"] = lambda: Cfg(name="uniform", exchange="none", glob="uniform", attn=True)
    R["Multi-view, fixed graph (no GSL)"] = lambda: Cfg(name="mvfixed", kind="fixed", exchange="none", glob="uniform", attn=True)
    for v, nm in [("comm", "communication"), ("proto", "protocol"), ("behav", "behavior"), ("temp", "temporal")]:
        R[f"Single-view: {nm}"] = (lambda v=v: Cfg(name=f"sv_{v}", views=[v], exchange="none", glob="uniform", attn=False))
    # baselines (single "flow" view carrying all edge attributes)
    R["GCN"] = lambda: Cfg(name="gcn", views="all", kind="fixed", edge_msg=False, attn=False, glob="uniform")
    R["GAT"] = lambda: Cfg(name="gat", views="all", kind="gat", edge_msg=False, attn=False, glob="uniform")
    R["E-GraphSAGE"] = lambda: Cfg(name="egs", views="all", kind="fixed", attn=False, glob="uniform")
    R["IDGL-style"] = lambda: Cfg(name="idgl", views="all", kind="idgl", attn=False, glob="uniform")
    R["GRCN-style"] = lambda: Cfg(name="grcn", views="all", kind="grcn", attn=False, glob="uniform")
    R["Pro-GNN-style"] = lambda: Cfg(name="prognn", views="all", kind="prognn", attn=False, glob="uniform")
    R["MV-IDGL-style (4 views)"] = lambda: Cfg(name="mvidgl", kind="idgl", attn=False, glob="uniform")
    R["MV-GRCN-style (4 views)"] = lambda: Cfg(name="mvgrcn", kind="grcn", attn=False, glob="uniform")
    R["MV-Pro-GNN-style (4 views)"] = lambda: Cfg(name="mvprog", kind="prognn", attn=False, glob="uniform")
    return R


NEURAL_EXTRA = {"MLP (no graph)", "DySAT-style", "EvolveGCN-style", "TGN-style"}


def build(name, data, shortcut=False):
    if name == "MLP (no graph)":
        return MLPNet(data)
    if name == "TGN-style":
        return TGNNet(data, shortcut=shortcut)
    if name == "DySAT-style":
        return TemporalNet(data, "dysat", shortcut=shortcut)
    if name == "EvolveGCN-style":
        return TemporalNet(data, "evolve", shortcut=shortcut)
    cfg = registry()[name]()
    cfg.shortcut = shortcut
    m = GSLNet(cfg, data)
    m.set_prior_adjacency(data)
    return m


def all_neural_names():
    return list(registry().keys()) + sorted(NEURAL_EXTRA)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    if not len(th):
        return 0.5
    f1 = f1[:-1]
    ok = np.where(f1 >= np.nanmax(f1) - 1e-3)[0]   # plateau of near-optimal thresholds
    t = float(th[ok[len(ok) // 2]])                  # centre of the near-optimal plateau
    lower = p[p < t]
    return float(0.5 * (t + lower.max())) if len(lower) else t   # midpoint of the score gap below it


def metrics(y, p, thr, cat=None, cats=None):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    p05 = p >= 0.5
    tp5 = int((p05 & (y == 1)).sum()); fp5 = int((p05 & (y == 0)).sum()); fn5 = int((~p05 & (y == 1)).sum())
    f1_05 = 2 * tp5 / max(2 * tp5 + fp5 + fn5, 1)
    out = {"f1": f1, "precision": prec, "recall": rec, "fpr": fp / max(fp + tn, 1),
           "auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
           "f1_at_0.5": f1_05, "threshold": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    if cat is not None:
        out["per_category"] = {c: float(pred[cat == i].mean()) for i, c in enumerate(cats) if i > 0 and (cat == i).any()}
    return out


# ---------------------------------------------------------------------------
# affinity capture (topology analysis)
# ---------------------------------------------------------------------------
class AffCapture:
    def __init__(self, N, dev, bins=50):
        self.N, self.bins = N, bins
        self.st = {}
        self.dev = dev

    def __call__(self, view, src, dst, w):
        s = self.st.setdefault(view, {"n": 0, "s": torch.zeros((), device=self.dev, dtype=torch.float64),
                                      "ss": torch.zeros((), device=self.dev, dtype=torch.float64),
                                      "ps": torch.zeros(self.N * self.N, device=self.dev, dtype=torch.float64),
                                      "pc": torch.zeros(self.N * self.N, device=self.dev, dtype=torch.float64),
                                      "h": torch.zeros(self.bins, device=self.dev, dtype=torch.float64),
                                      "mn": 1e9, "mx": -1e9})
        w = w.double()
        s["n"] += w.numel(); s["s"] += w.sum(); s["ss"] += (w * w).sum()
        key = src * self.N + dst
        s["ps"].index_add_(0, key, w); s["pc"].index_add_(0, key, torch.ones_like(w))
        s["h"] += torch.histc(w.float(), bins=self.bins, min=0.0, max=1.0).double()
        s["mn"] = min(s["mn"], float(w.min())); s["mx"] = max(s["mx"], float(w.max()))

    def summary(self, with_pairs=False):
        out = {}
        for v, s in self.st.items():
            mean = float(s["s"] / s["n"]); var = float(s["ss"] / s["n"]) - mean ** 2
            d = {"mean": mean, "std": math.sqrt(max(var, 0)), "min": s["mn"], "max": s["mx"],
                 "hist": s["h"].cpu().tolist()}
            if with_pairs:
                pm = (s["ps"] / s["pc"].clamp(min=1)).view(self.N, self.N)
                d["pair_mean"] = pm.cpu().tolist()
                d["pair_cnt"] = s["pc"].view(self.N, self.N).cpu().tolist()
            out[v] = d
        return out


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------
def run_one(name, seed, data: GData, args, out_dir, save_preds=False, evolution=False, log=print):
    dev = data.dev
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    model = build(name, data, shortcut=(args.readout == "edge")).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    tr = data.s["train"]
    n = tr["n"]
    pos = float(tr["y"].sum()); neg = n - pos
    pw = torch.tensor(math.sqrt(neg / pos), device=dev)
    B = args.batch
    steps_ep = max(1, int(math.ceil(n * args.epoch_frac / B)))
    warm = steps_ep
    yv = data.s["val"]["y"].cpu().numpy()
    best = {"ap": -1.0, "ep": 0, "state": None}
    hist, evo = [], []
    t0 = time.time(); bad = 0; degenerate = False; step = 0
    evo_eps = set(args.evo_epochs)
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for s in range(steps_ep):
            idx = perm[(s * B) % n:(s * B) % n + B]
            if idx.numel() < B // 2:
                idx = perm[:B]
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / warm)
            loss, bce = model.train_loss(data, idx, pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1; tot += float(bce)
        if not math.isfinite(tot):
            degenerate = True; log(f"  NaN loss at epoch {ep}"); break
        pv = model.predict(data, "val").cpu().numpy()
        ap = float(average_precision_score(yv, pv))
        f1v = metrics(yv, pv, best_threshold(yv, pv))["f1"]
        score = ap + f1v  # AP alone saturates at 1.0 on this benchmark
        hist.append({"epoch": ep, "loss": tot / steps_ep, "val_ap": ap, "val_f1": f1v})
        if evolution and ep in evo_eps and hasattr(model, "capture"):
            cap = AffCapture(data.n_nodes, dev)
            model.predict(data, "test", capture=cap)
            evo.append({"epoch": ep, "stats": cap.summary(), "beta": model.last_info.get("beta", torch.zeros(0)).tolist()
                        if hasattr(model.last_info.get("beta", None), "tolist") else []})
        if score >= best.get("score", -1.0) - 1e-6:
            improved = score > best.get("score", -1.0) + 1e-4
            best.update(score=score, ap=ap, ep=ep, state={k: v.detach().clone() for k, v in model.state_dict().items()})
            bad = 0 if improved else bad + 1
        else:
            bad += 1
        if ep >= args.min_epochs and bad >= args.patience:
            break
    train_time = time.time() - t0
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    pv = model.predict(data, "val").cpu().numpy()
    thr = best_threshold(yv, pv)
    cap = AffCapture(data.n_nodes, dev) if hasattr(model, "capture") else None
    pt = model.predict(data, "test", capture=cap).cpu().numpy()
    yt = data.s["test"]["y"].cpu().numpy(); ct = data.s["test"]["cat"].cpu().numpy()
    res = metrics(yt, pt, thr, ct, data.cats)
    res.update({"model": name, "seed": seed, "best_epoch": best["ep"], "epochs_run": len(hist),
                "train_time_s": train_time, "params": n_par, "val_ap": best["ap"],
                "val_f1": metrics(yv, pv, thr)["f1"], "history": hist,
                "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else 0.0,
                "degenerate": bool(degenerate or best["ap"] < 0.3 or res["f1"] < 0.3)})
    info = getattr(model, "last_info", {})
    # ---- robustness stress tests on the test split (threshold fixed from validation) ----
    rob = {}
    for tag_, pert in [("drop_comm", ("drop", "comm")), ("drop_proto", ("drop", "proto")),
                       ("drop_behav", ("drop", "behav")), ("drop_temp", ("drop", "temp")),
                       ("noise_1.0", ("noise", 1.0))]:
        torch.manual_seed(seed + 7)
        data.perturb = pert
        pp = model.predict(data, "test").cpu().numpy()
        data.perturb = None
        m_ = metrics(yt, pp, thr)
        rob[tag_] = {"f1": m_["f1"], "auc": m_["auc"], "ap": m_["ap"]}
    res["robust"] = rob
    model.predict(data, "test")          # restore last_info (beta / alpha) of the clean pass
    info = getattr(model, "last_info", {})
    res["beta"] = info["beta"].cpu().tolist() if "beta" in info else None
    res["alpha"] = info["alpha"].cpu().tolist() if "alpha" in info else None
    if cap is not None and cap.st:
        res["affinity"] = cap.summary(with_pairs=save_preds)
    if evo:
        res["evolution"] = evo
    os.makedirs(out_dir, exist_ok=True)
    tag = name.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "").replace(":", "").replace(",", "")
    json.dump(res, open(os.path.join(out_dir, f"{tag}__s{seed}.json"), "w"))
    if save_preds:
        np.savez_compressed(os.path.join(out_dir, f"{tag}__s{seed}_test.npz"), p=pt.astype(np.float16))
    log(f"  {name} seed={seed}: F1={res['f1']:.4f} AUC={res['auc']:.4f} AP={res['ap']:.4f} "
        f"ep={best['ep']}/{len(hist)} time={train_time:.0f}s mem={res['peak_gpu_mb']:.0f}MB deg={res['degenerate']}")
    del model, opt, best
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res





