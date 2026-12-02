"""
gsl.py -- TMAGSL-ID and all graph baselines in one memory-frugal engine.

Graph convention (paper Section 3): every host (IPv4) is a node, every NetFlow
record is a directed edge (src -> dst) carrying view-specific attributes.  The
host population is tiny (44 nodes), the edge set is huge (up to 1.66M train edges),
so node tensors are cheap and ALL cost lives in per-edge computations.  We therefore

  * train with *edge mini-batches*: each step builds the message-passing subgraph
    from a random batch of edges (mean aggregation is an unbiased estimator of the
    full-graph aggregation), which is what makes the complete four-view model fit in
    a 2 GB GPU;
  * run *exact full-graph inference* by streaming the edges in chunks and
    accumulating per-node sums/counts layer by layer (no sampling at test time).

Aggregation uses a dense one-hot matmul (N=44) instead of atomic scatter-add.

Structure learners (kind):
  affinity : TMAGSL-ID  A_ij = sigmoid(MLP([h_i||h_j||x_ij]))            (Eq. 1)
  idgl     : IDGL-style weighted-cosine metric learning, anchored to the observed graph
  grcn     : GRCN-style graph revision, w = (1 + relu(cos(h_i,h_j))) / 2
  prognn   : Pro-GNN-style free pair-level adjacency + sparsity / low-rank / smoothness
  gat      : GAT attention (softmax-normalised per receiving node)
  fixed    : observed graph, w = 1 (GCN, E-GraphSAGE)
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_VIEWS = ["comm", "proto", "behav", "temp"]


# ---------------------------------------------------------------------------
# data container
# ---------------------------------------------------------------------------
class GData:
    def __init__(self, path, device):
        raw = torch.load(path)
        self.n_nodes = raw["n_nodes"]
        self.cats = raw["cats"]
        self.hosts = raw["hosts"]
        self.dev = device
        self.s = {}
        for name, sp in raw["splits"].items():
            self.s[name] = {
                "src": sp["src"].to(device), "dst": sp["dst"].to(device),
                "y": sp["y"].to(device), "cat": sp["cat"].to(device),
                "ts": sp["ts"],
                "x": {k: v.to(device) for k, v in sp["x"].items()},
                "node_x": sp["node_x"].to(device),
                "n": len(sp["y"]),
            }
        self.dims = {k: self.s["train"]["x"][k].shape[1] for k in BASE_VIEWS}
        self.perturb = None   # ("drop", view) | ("noise", sigma): applied to the TEST split only

    def _base(self, split, b, sl):
        x = self.s[split]["x"][b][sl].float()
        if self.perturb is not None and split == "test":
            kind, arg = self.perturb
            if kind == "drop" and arg == b:
                return torch.zeros_like(x)
            if kind == "noise":
                return x + arg * torch.randn_like(x)
        return x

    def feats(self, split, spec: Dict[str, List[str]], sl):
        """spec: model view name -> list of base views; sl: slice or index tensor."""
        return {k: torch.cat([self._base(split, b, sl) for b in bases], 1) for k, bases in spec.items()}

    def spec_dims(self, spec):
        return {k: sum(self.dims[b] for b in bases) for k, bases in spec.items()}


def make_spec(views):
    """'all' -> a single view holding every feature (E-GraphSAGE-style baselines)."""
    if views == "all":
        return {"all": list(BASE_VIEWS)}
    return {v: [v] for v in views}


def chunk_iter(data: GData, split, spec, chunk):
    sp = data.s[split]
    n = sp["n"]

    def it():
        for lo in range(0, n, chunk):
            sl = slice(lo, min(lo + chunk, n))
            yield sp["src"][sl], sp["dst"][sl], data.feats(split, spec, sl)
    return it


def onehot(idx, n):
    return F.one_hot(idx, n).float()


# ---------------------------------------------------------------------------
# one view, one layer
# ---------------------------------------------------------------------------
class ViewLayer(nn.Module):
    def __init__(self, d_in, d_x, d, kind="affinity", hid=32, edge_msg=True, heads=4):
        super().__init__()
        self.kind, self.d, self.edge_msg, self.d_in = kind, d, edge_msg, d_in
        self.self_lin = nn.Linear(d_in, d)
        self.nh_f = nn.Linear(d_in, d, bias=False)
        self.nh_r = nn.Linear(d_in, d, bias=False)
        if edge_msg:
            self.nx_f = nn.Linear(d_x, d, bias=False)
            self.nx_r = nn.Linear(d_x, d, bias=False)
        if kind == "affinity":
            self.a_i = nn.Linear(d_in, hid, bias=False)
            self.a_j = nn.Linear(d_in, hid, bias=False)
            self.a_x = nn.Linear(d_x, hid)
            self.a_o = nn.Linear(hid, 1)
        elif kind == "idgl":
            self.heads = heads
            self.r = nn.Parameter(torch.randn(heads, d_in) * 0.3 + 1.0)
        elif kind == "gat":
            self.att_s = nn.Linear(d, 1, bias=False)
            self.att_d = nn.Linear(d, 1, bias=False)
        self.norm = nn.LayerNorm(d)
        self._ov = {}  # EvolveGCN-style time-varying neighbour weight (set externally)

    # ---- structure learning: per-edge weights ----
    def edge_stage(self, h, src, dst, x, S=None):
        k = self.kind
        if k == "affinity":
            pre = self.a_i(h)[src] + self.a_j(h)[dst] + self.a_x(x)
            w = torch.sigmoid(self.a_o(F.relu(pre))).squeeze(-1)
            return w, w
        if k == "idgl":
            z = F.normalize(h.unsqueeze(1) * self.r, dim=-1)           # N,P,d
            C = torch.einsum("ipd,jpd->ij", z, z) / self.heads
            w = 0.5 + 0.5 * F.relu(C)[src, dst]
            return w, w
        if k == "grcn":
            z = F.normalize(h, dim=-1)
            w = 0.5 * (1.0 + F.relu(z @ z.t())[src, dst])
            return w, w
        if k == "prognn":
            P = torch.sigmoid(0.5 * (S + S.t()))
            w = P[src, dst]
            return w, w
        if k == "gat":
            z = F.linear(h, self._ov.get("f", self.nh_f.weight))
            a_s, a_d = self.att_s(z).squeeze(-1), self.att_d(z).squeeze(-1)
            wf = torch.exp(F.leaky_relu(a_s[src] + a_d[dst], 0.2).clamp(-8, 8))
            wr = torch.exp(F.leaky_relu(a_s[dst] + a_d[src], 0.2).clamp(-8, 8))
            return wf, wr
        return (torch.ones(src.shape[0], device=h.device),) * 2

    # ---- message passing: returns weighted sums + normalisers ----
    def msg_stage(self, h, src, dst, x, wf, wr, oh_s, oh_d):
        wf_w = self._ov.get("f", self.nh_f.weight)
        mf = F.linear(h, wf_w)[src]
        mr = self.nh_r(h)[dst]
        if self.edge_msg:
            mf = mf + self.nx_f(x)
            mr = mr + self.nx_r(x)
        af = oh_d.t() @ (wf.unsqueeze(1) * mf)
        ar = oh_s.t() @ (wr.unsqueeze(1) * mr)
        if self.kind == "gat":
            cf, cr = oh_d.t() @ wf, oh_s.t() @ wr
        else:
            cf, cr = oh_d.sum(0), oh_s.sum(0)
        return af, ar, cf, cr

    def update(self, h, af, ar, cf, cr):
        out = self.self_lin(h) + af / cf.clamp(min=1e-6).unsqueeze(1) + ar / cr.clamp(min=1e-6).unsqueeze(1)
        out = self.norm(F.relu(out))
        return out + h if self.d_in == self.d else out


# ---------------------------------------------------------------------------
# full network
# ---------------------------------------------------------------------------
@dataclass
class Cfg:
    name: str = "tmagsl"
    views: object = field(default_factory=lambda: list(BASE_VIEWS))   # list or "all"
    kind: str = "affinity"          # structure learner
    d: int = 32
    L: int = 2
    rewire: str = "soft"            # soft | hard (threshold tau + budget rho, straight-through)
    tau: float = 0.3
    budget: float = 0.7
    exchange: str = "none"          # none | graph (Algorithm 1 lines 10-11)
    attn: bool = True               # cross-view attention (Eq. 3)
    glob: str = "static"            # uniform | static | cond  (global view weights, Eq. 4)
    edge_msg: bool = True           # edge attributes enter the messages
    shortcut: bool = True           # edge attributes enter the classifier head
    lam_view: float = 1e-2
    lam_sparse: float = 1e-3
    lam_smooth: float = 1e-3
    lam_prog: float = 1e-3          # extra Pro-GNN regularisers (fidelity / low-rank)


class GSLNet(nn.Module):
    def __init__(self, cfg: Cfg, data: GData):
        super().__init__()
        self.cfg = cfg
        self.spec = make_spec(cfg.views)
        self.views = list(self.spec.keys())
        self.K = len(self.views)
        self.N = data.n_nodes
        d = cfg.d
        dx = data.spec_dims(self.spec)
        self.dx = dx
        self.node_in = nn.ModuleDict({k: nn.Sequential(nn.Linear(4, d), nn.ReLU()) for k in self.views})
        self.layers = nn.ModuleList([
            nn.ModuleDict({k: ViewLayer(d, dx[k], d, cfg.kind, edge_msg=cfg.edge_msg) for k in self.views})
            for _ in range(cfg.L)])
        if cfg.kind == "prognn":
            self.S = nn.ParameterDict({k: nn.Parameter(torch.full((self.N, self.N), 2.0)) for k in self.views})
            self.register_buffer("A0", torch.zeros(self.N, self.N))
        if cfg.exchange == "graph" and self.K > 1:
            self.psi = nn.ParameterList([nn.Parameter(2.0 * torch.eye(self.K)) for _ in range(cfg.L)])
        if cfg.rewire == "hard":
            self.register_buffer("q_ema", torch.full((cfg.L, self.K), 0.5))
        if self.K > 1:
            if cfg.attn:
                self.Wq = nn.Linear(d, d, bias=False)
                self.Wk = nn.Linear(d, d, bias=False)
            if cfg.glob == "static":
                self.w_k = nn.Parameter(torch.zeros(self.K))
            elif cfg.glob == "cond":
                self.phi = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 1))
                self.phi_bias = nn.Parameter(torch.zeros(self.K))
        d_sc = 32 if cfg.shortcut else 0
        if cfg.shortcut:
            self.sc = nn.Sequential(nn.Linear(sum(dx.values()), 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * d + d_sc, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
        self.capture = None
        self.reg_terms = {}

    # -------- structure of the encoder --------
    def set_prior_adjacency(self, data: GData):
        if self.cfg.kind == "prognn":
            sp = data.s["train"]
            A = torch.zeros(self.N, self.N, device=sp["src"].device)
            A[sp["src"], sp["dst"]] = 1.0
            self.A0.copy_(((A + A.t()) > 0).float())

    def _hard(self, w, l, ki):
        c = self.cfg
        if self.training:
            kth = max(1, int((1.0 - c.budget) * w.numel()))
            q = torch.kthvalue(w.detach(), kth).values
            self.q_ema[l, ki] = 0.9 * self.q_ema[l, ki] + 0.1 * q
        else:
            q = self.q_ema[l, ki]
        mask = ((w >= c.tau) & (w >= q)).float()
        return mask + (w - w.detach())      # straight-through: forward = mask, backward = d w

    def encode(self, chunks, node_x, train=False):
        """chunks: callable -> iterator of (src, dst, {view: x}).  Returns {view: [N,d]}."""
        c = self.cfg
        h = {k: self.node_in[k](node_x) for k in self.views}
        reg_s, reg_m = 0.0, 0.0
        for l in range(c.L):
            acc = {k: [0, 0, 0, 0] for k in self.views}
            for src, dst, xs in chunks():
                oh_s, oh_d = onehot(src, self.N), onehot(dst, self.N)
                W = {}
                for k in self.views:
                    S = self.S[k] if c.kind == "prognn" else None
                    W[k] = self.layers[l][k].edge_stage(h[k], src, dst, xs[k], S)
                if c.exchange == "graph" and self.K > 1:
                    stack = torch.stack([W[k][0] for k in self.views], 0)          # K,B
                    beta = torch.softmax(self.psi[l], dim=1)                        # K,K rows sum to 1
                    mixed = beta @ stack
                    W = {k: (mixed[i], mixed[i]) for i, k in enumerate(self.views)}
                if c.rewire == "hard":
                    W = {k: ((lambda w: (w, w))(self._hard(W[k][0], l, i))) for i, k in enumerate(self.views)}
                for i, k in enumerate(self.views):
                    wf, wr = W[k]
                    a = self.layers[l][k].msg_stage(h[k], src, dst, xs[k], wf, wr, oh_s, oh_d)
                    for j in range(4):
                        acc[k][j] = acc[k][j] + a[j]
                    if train:
                        reg_s = reg_s + wf.mean()
                        reg_m = reg_m + (wf * (h[k][src] - h[k][dst]).pow(2).sum(1)).mean()
                    if self.capture is not None and l == c.L - 1:
                        self.capture(k, src, dst, wf.detach())
            h = {k: self.layers[l][k].update(h[k], *acc[k]) for k in self.views}
        if train:
            self.reg_terms = {"sparse": reg_s / (c.L * self.K), "smooth": reg_m / (c.L * self.K)}
            if c.kind == "prognn":
                fid, nuc, l1 = 0.0, 0.0, 0.0
                for k in self.views:
                    P = torch.sigmoid(0.5 * (self.S[k] + self.S[k].t()))
                    fid = fid + (P - self.A0).pow(2).mean()
                    nuc = nuc + torch.linalg.svdvals(P).sum() / self.N
                    l1 = l1 + P.mean()
                self.reg_terms["prog"] = (fid + nuc + l1) / self.K
        return h

    # -------- view fusion (Eq. 3-4) --------
    def fuse(self, H):
        c = self.cfg
        info = {}
        if self.K == 1:
            return H[self.views[0]], info, 0.0
        Hs = torch.stack([H[k] for k in self.views], 1)                 # N,K,d
        hbar = Hs.mean(1)                                               # mean over the K views
        l_view = (Hs - hbar.unsqueeze(1)).pow(2).sum(-1).mean()
        if c.attn:
            q = self.Wq(hbar).unsqueeze(1)
            alpha = torch.softmax((q * self.Wk(Hs)).sum(-1) / math.sqrt(c.d), dim=1)      # N,K
            h_attn = (alpha.unsqueeze(-1) * Hs).sum(1)
            info["alpha"] = alpha.detach().mean(0)
        if c.glob == "uniform":
            beta = torch.full((self.K,), 1.0 / self.K, device=Hs.device)
        elif c.glob == "static":
            beta = torch.softmax(self.w_k, 0)
        else:
            s = self.phi(Hs.mean(0)).squeeze(-1) + self.phi_bias          # K  (data-conditioned)
            beta = torch.softmax(s, 0)
        info["beta"] = beta.detach()
        h_glob = (beta.view(1, -1, 1) * Hs).sum(1)
        h = 0.5 * h_attn + 0.5 * h_glob if c.attn else h_glob
        return h, info, l_view

    def classify(self, h, src, dst, xs):
        z = [h[src], h[dst]]
        if self.cfg.shortcut:
            z.append(self.sc(torch.cat([xs[k] for k in self.views], 1)))
        return self.head(torch.cat(z, 1)).squeeze(-1)

    # -------- training step --------
    def train_loss(self, data, idx, pos_weight):
        sp = data.s["train"]
        src, dst, y = sp["src"][idx], sp["dst"][idx], sp["y"][idx].float()
        xs = data.feats("train", self.spec, idx)
        H = self.encode(lambda: [(src, dst, xs)], sp["node_x"], train=True)
        h, info, l_view = self.fuse(H)
        logit = self.classify(h, src, dst, xs)
        bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
        c = self.cfg
        loss = bce + c.lam_view * l_view + c.lam_sparse * self.reg_terms["sparse"] + c.lam_smooth * self.reg_terms["smooth"]
        if "prog" in self.reg_terms:
            loss = loss + c.lam_prog * self.reg_terms["prog"]
        return loss, bce.detach()

    # -------- exact full-graph inference --------
    @torch.no_grad()
    def predict(self, data, split, chunk=131072, capture=None):
        self.eval()
        sp = data.s[split]
        self.capture = capture
        H = self.encode(chunk_iter(data, split, self.spec, chunk), sp["node_x"])
        self.capture = None
        h, info, _ = self.fuse(H)
        out = []
        for lo in range(0, sp["n"], chunk):
            sl = slice(lo, min(lo + chunk, sp["n"]))
            out.append(self.classify(h, sp["src"][sl], sp["dst"][sl], data.feats(split, self.spec, sl)))
        self.last_info = info
        return torch.sigmoid(torch.cat(out))


class MLPNet(nn.Module):
    """No-graph control: the same edge attributes, the same head, zero graph structure."""
    def __init__(self, data: GData, d=64):
        super().__init__()
        self.spec = make_spec("all")
        din = sum(data.dims.values())
        self.net = nn.Sequential(nn.Linear(din, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, 1))
        self.cfg = Cfg(name="mlp")
        self.reg_terms = {}

    def train_loss(self, data, idx, pos_weight):
        sp = data.s["train"]
        x = data.feats("train", self.spec, idx)["all"]
        bce = F.binary_cross_entropy_with_logits(self.net(x).squeeze(-1), sp["y"][idx].float(), pos_weight=pos_weight)
        return bce, bce.detach()

    @torch.no_grad()
    def predict(self, data, split, chunk=262144, capture=None):
        self.eval()
        n = data.s[split]["n"]
        out = [self.net(data.feats(split, self.spec, slice(lo, min(lo + chunk, n)))["all"]).squeeze(-1)
               for lo in range(0, n, chunk)]
        self.last_info = {}
        return torch.sigmoid(torch.cat(out))
