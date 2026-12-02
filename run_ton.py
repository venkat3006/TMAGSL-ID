"""
run_ton.py -- the same models on a large graph (NF-ToN-IoT-v3: 27.5M flows, ~19.5k hosts) with a 2 GB GPU.

Differences from the UNSW-NB15 runs (all stated in the manuscript):
  * edge data stay in CPU RAM and are moved to the GPU batch by batch
  * aggregation uses index_add (a dense one-hot matrix is impossible with ~19.5k hosts)
  * view pooling / consistency loss use only hosts that appear in the current graph
  * an epoch is a fixed number of mini-batches (default 100) instead of half the training edges
  * node features are in/out degree only
  * Random Forest is fitted on a random 1,000,000-flow sample of the training split

    python run_ton.py --cache cache/ton_full.pt --out ton_res --seeds 5
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

import gsl
from gsl import BASE_VIEWS, GSLNet, MLPNet, ViewLayer
from train import best_threshold, metrics, registry

MODELS = ["TMAGSL-ID", "Fixed-uniform fusion", "TMAGSL-ID (hard rewiring)", "Multi-view, fixed graph (no GSL)",
          "E-GraphSAGE", "GAT", "MV-IDGL-style (4 views)", "MLP (no graph)"]
SCENARIOS = [("drop_comm", ("drop", "comm")), ("drop_proto", ("drop", "proto")), ("drop_behav", ("drop", "behav")),
             ("drop_temp", ("drop", "temp")), ("noise_1.0", ("noise", 1.0))]


class BigData:
    def __init__(self, path, device):
        raw = torch.load(path, mmap=True)   # memory-mapped: RAM is the scarce resource here
        self.n_nodes, self.cats, self.hosts, self.dev = raw["n_nodes"], raw["cats"], raw["hosts"], device
        self.s = {k: dict(v, n=len(v["y"]), node_x=v["node_x"].to(device)) for k, v in raw["splits"].items()}
        self.dims = {k: self.s["train"]["x"][k].shape[1] for k in BASE_VIEWS}
        self.perturb = None

    def spec_dims(self, spec):
        return {k: sum(self.dims[b] for b in bases) for k, bases in spec.items()}

    def _base(self, split, b, sl):
        x = self.s[split]["x"][b][sl].to(self.dev).float()
        if self.perturb is not None and split == "test":
            kind, arg = self.perturb
            if kind == "drop" and arg == b:
                return torch.zeros_like(x)
            if kind == "noise":
                return x + arg * torch.randn_like(x)
        return x

    def feats(self, split, spec, sl):
        return {k: torch.cat([self._base(split, b, sl) for b in bases], 1) for k, bases in spec.items()}

    def edges(self, split, sl):
        sp = self.s[split]
        return sp["src"][sl].to(self.dev).long(), sp["dst"][sl].to(self.dev).long()

    def chunks(self, split, spec, chunk):
        n = self.s[split]["n"]

        def it():
            for lo in range(0, n, chunk):
                sl = slice(lo, min(lo + chunk, n))
                src, dst = self.edges(split, sl)
                yield src, dst, self.feats(split, spec, sl)
        return it


# ---------------- large-graph versions of the engine's two N-dependent operations ----------------
N_NODES = {"n": 0}


def msg_stage(self, h, src, dst, x, wf, wr, oh_s, oh_d):
    mf = F.linear(h, self.nh_f.weight)[src]
    mr = self.nh_r(h)[dst]
    if self.edge_msg:
        mf = mf + self.nx_f(x)
        mr = mr + self.nx_r(x)
    N = N_NODES["n"]
    z = mf.new_zeros(N, self.d)
    af = z.index_add(0, dst, wf.unsqueeze(1) * mf)
    ar = z.index_add(0, src, wr.unsqueeze(1) * mr)
    one = mf.new_zeros(N)
    if self.kind == "gat":
        cf, cr = one.index_add(0, dst, wf), one.index_add(0, src, wr)
    else:
        u = torch.ones_like(wf)
        cf, cr = one.index_add(0, dst, u), one.index_add(0, src, u)
    return af, ar, cf, cr


_edge_stage = ViewLayer.edge_stage


def edge_stage(self, h, src, dst, x, S=None):
    if self.kind == "idgl":                      # per-edge cosine instead of an N x N matrix
        z = F.normalize(h.unsqueeze(1) * self.r, dim=-1)
        c = (z[src] * z[dst]).sum(-1).mean(-1)
        w = 0.5 + 0.5 * F.relu(c)
        return w, w
    return _edge_stage(self, h, src, dst, x, S)


ViewLayer.msg_stage = msg_stage
ViewLayer.edge_stage = edge_stage
gsl.onehot = lambda idx, n: idx                  # the encoder only forwards these to msg_stage


class BigNet(GSLNet):
    active = None

    def fuse(self, H):
        if self.active is not None:
            sub = {k: v[self.active] for k, v in H.items()}
            h_sub, info, l_view = GSLNet.fuse(self, sub)
            full = h_sub.new_zeros(self.N, h_sub.shape[1])
            full[self.active] = h_sub
            return full, info, l_view
        return GSLNet.fuse(self, H)

    def train_loss(self, data, idx, pw):
        src, dst = data.edges("train", idx)
        y = data.s["train"]["y"][idx].to(data.dev).float()
        xs = data.feats("train", self.spec, idx)
        H = self.encode(lambda: [(src, dst, xs)], data.s["train"]["node_x"], train=True)
        self.active = torch.unique(torch.cat([src, dst]))
        h, _, l_view = self.fuse(H)
        bce = F.binary_cross_entropy_with_logits(self.classify(h, src, dst, xs), y, pos_weight=pw)
        c = self.cfg
        loss = bce + c.lam_view * l_view + c.lam_sparse * self.reg_terms["sparse"] + c.lam_smooth * self.reg_terms["smooth"]
        return loss, bce.detach()

    @torch.no_grad()
    def predict(self, data, split, chunk=131072):
        self.eval()
        sp = data.s[split]
        H = self.encode(data.chunks(split, self.spec, chunk), sp["node_x"])
        self.active = torch.unique(torch.cat([sp["src"], sp["dst"]])).to(data.dev).long()
        h, info, _ = self.fuse(H)
        self.last_info = info
        out = []
        for lo in range(0, sp["n"], chunk):
            sl = slice(lo, min(lo + chunk, sp["n"]))
            src, dst = data.edges(split, sl)
            out.append(torch.sigmoid(self.classify(h, src, dst, data.feats(split, self.spec, sl))).cpu())
        return torch.cat(out)


class BigMLP(MLPNet):
    def train_loss(self, data, idx, pw):
        y = data.s["train"]["y"][idx].to(data.dev).float()
        x = data.feats("train", self.spec, idx)["all"]
        bce = F.binary_cross_entropy_with_logits(self.net(x).squeeze(-1), y, pos_weight=pw)
        return bce, bce.detach()

    @torch.no_grad()
    def predict(self, data, split, chunk=262144):
        self.eval()
        n = data.s[split]["n"]
        self.last_info = {}
        return torch.cat([torch.sigmoid(self.net(data.feats(split, self.spec, slice(lo, min(lo + chunk, n)))["all"]).squeeze(-1)).cpu()
                          for lo in range(0, n, chunk)])


def tag_of(name):
    return name.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "").replace(":", "").replace(",", "")


def run_neural(name, seed, data, a):
    dev = data.dev
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    if name == "MLP (no graph)":
        model = BigMLP(data)
    else:
        cfg = registry()[name](); cfg.shortcut = a.readout == "edge"
        model = BigNet(cfg, data)
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr = data.s["train"]
    n = tr["n"]
    pos = float(tr["y"].sum(dtype=torch.int64)); pw = torch.tensor(math.sqrt((n - pos) / pos), device=dev)
    gen = torch.Generator().manual_seed(seed)
    yv = data.s["val"]["y"].numpy()
    best, bad, hist, step, t0 = {}, 0, [], 0, time.time()
    for ep in range(1, a.max_epochs + 1):
        model.train(); tot = 0.0
        for _ in range(a.steps):
            idx = torch.randint(0, n, (a.batch,), generator=gen)
            for g in opt.param_groups:
                g["lr"] = 1e-3 * min(1.0, (step + 1) / a.steps)
            loss, bce = model.train_loss(data, idx, pw)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1; tot += float(bce)
        pv = model.predict(data, "val").numpy()
        ap = float(average_precision_score(yv, pv))
        f1v = metrics_f1(yv, pv)
        score = ap + f1v
        hist.append({"epoch": ep, "loss": tot / a.steps, "val_ap": ap, "val_f1": f1v})
        print(f"    epoch {ep}: loss {tot / a.steps:.4f} val_ap {ap:.4f} val_f1 {f1v:.4f} t={time.time() - t0:.0f}s", flush=True)
        if score >= best.get("score", -1) - 1e-6:
            bad = 0 if score > best.get("score", -1) + 1e-4 else bad + 1
            best = {"score": score, "ep": ep, "ap": ap, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        else:
            bad += 1
        if ep >= a.min_epochs and bad >= a.patience:
            break
    train_time = time.time() - t0
    model.load_state_dict(best["state"])
    pv = model.predict(data, "val").numpy()
    thr = best_threshold(yv, pv)
    if a.val_only:
        v = metrics(yv, pv, thr)
        print(f"  validation only: F1={v['f1']:.4f} AP={v['ap']:.4f} peak_gpu={torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB time={train_time:.0f}s", flush=True)
        raise SystemExit(0)
    yt, ct =data.s["test"]["y"].numpy(), data.s["test"]["cat"].numpy()
    pt = model.predict(data, "test").numpy()
    res = metrics(yt, pt, thr, ct, data.cats)
    info = getattr(model, "last_info", {})
    res["beta"] = info["beta"].cpu().tolist() if "beta" in info else None
    res["alpha"] = info["alpha"].cpu().tolist() if "alpha" in info else None
    rob = {}
    for tag, pert in SCENARIOS:
        torch.manual_seed(seed + 7)
        data.perturb = pert
        m_ = metrics(yt, model.predict(data, "test").numpy(), thr)
        data.perturb = None
        rob[tag] = {"f1": m_["f1"], "auc": m_["auc"], "ap": m_["ap"]}
    res.update(model=name, seed=seed, best_epoch=best["ep"], epochs_run=len(hist), train_time_s=train_time,
               params=sum(p.numel() for p in model.parameters()), val_ap=best["ap"], val_f1=metrics(yv, pv, thr)["f1"],
               history=hist, robust=rob, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               degenerate=bool(res["f1"] < 0.3), readout=a.readout)
    del model, opt, best
    torch.cuda.empty_cache()
    return res


def metrics_f1(y, p):
    return metrics(y, p, best_threshold(y, p))["f1"]


def run_forest(seed, data, a):
    t0 = time.time()
    rs = np.random.RandomState(seed)

    def X(split, sl, pert=None):
        out = []
        for v in BASE_VIEWS:
            x = data.s[split]["x"][v][sl].float().numpy()
            if pert and pert[0] == "drop" and pert[1] == v:
                x = np.zeros_like(x)
            out.append(x)
        M = np.concatenate(out, 1)
        if pert and pert[0] == "noise":
            M = M + pert[1] * np.random.RandomState(seed + 7 + sl.start).randn(*M.shape).astype(np.float32)
        return M

    idx = torch.from_numpy(np.sort(rs.choice(data.s["train"]["n"], 1_000_000, replace=False)))
    clf = RandomForestClassifier(n_estimators=100, max_samples=0.2, min_samples_leaf=2, class_weight="balanced_subsample",
                                 n_jobs=6, random_state=seed).fit(X("train", idx), data.s["train"]["y"][idx].numpy())

    def prob(split, pert=None):
        n = data.s[split]["n"]
        return np.concatenate([clf.predict_proba(X(split, slice(lo, min(lo + 500_000, n)), pert))[:, 1] for lo in range(0, n, 500_000)])

    yv, yt, ct = data.s["val"]["y"].numpy(), data.s["test"]["y"].numpy(), data.s["test"]["cat"].numpy()
    pv = prob("val"); thr = best_threshold(yv, pv)
    res = metrics(yt, prob("test"), thr, ct, data.cats)
    rob = {}
    for tag, pert in SCENARIOS:
        m_ = metrics(yt, prob("test", pert), thr)
        rob[tag] = {"f1": m_["f1"], "auc": m_["auc"], "ap": m_["ap"]}
    res.update(model="Random Forest", seed=seed, train_time_s=time.time() - t0, robust=rob, degenerate=bool(res["f1"] < 0.3),
               val_f1=metrics(yv, pv, thr)["f1"])
    return res


def source_rule(data):
    N = data.n_nodes
    tr = data.s["train"]
    s, y = tr["src"].numpy(), tr["y"].numpy()
    frac = np.bincount(s, weights=y, minlength=N) / np.maximum(np.bincount(s, minlength=N), 1)
    te = data.s["test"]
    p = (frac[te["src"].numpy()] >= 0.5).astype(np.float64)
    r = metrics(te["y"].numpy(), p, 0.5, te["cat"].numpy(), data.cats)
    r.update(model="Source-host rule (diagnostic)", seed=0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="ton_res")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=MODELS + ["Random Forest"])
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--max-epochs", type=int, default=14)
    ap.add_argument("--min-epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--readout", choices=["node", "edge"], default="node")  # edge: see PROTOCOL_edge_readout.md
    ap.add_argument("--val-only", action="store_true")                     # stop before the test split is used
    a = ap.parse_args()
    data = BigData(a.cache, torch.device("cuda"))
    N_NODES["n"] = data.n_nodes
    os.makedirs(a.out, exist_ok=True)

    def save(r):
        path = os.path.join(a.out, f"{tag_of(r['model'])}__s{r['seed']}.json")
        json.dump(r, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(f"  {r['model']} seed={r['seed']}: F1={r['f1']:.4f} AUC={r['auc']:.4f} AP={r['ap']:.4f} time={r.get('train_time_s', 0):.0f}s", flush=True)

    if not a.val_only and not os.path.exists(os.path.join(a.out, f"{tag_of('Source-host rule (diagnostic)')}__s0.json")):
        save(source_rule(data))
    # seed-major order: a complete (if small-sample) comparison exists after every seed
    for seed in [1000 + 17 * i for i in range(a.seeds)]:
        for name in a.models:
            if os.path.exists(os.path.join(a.out, f"{tag_of(name)}__s{seed}.json")):
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {name} seed {seed}", flush=True)
            try:
                save(run_forest(seed, data, a) if name == "Random Forest" else run_neural(name, seed, data, a))
            except Exception as e:                       # report and carry on; rerun resumes missing runs
                print(f"  FAILED: {name} seed {seed}: {type(e).__name__}: {e}", flush=True); data.perturb = None; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()


