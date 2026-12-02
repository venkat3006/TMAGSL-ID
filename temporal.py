"""
temporal.py -- snapshot-based dynamic-graph baselines adapted to NetFlow edge classification.

Each split is cut into S chronological snapshots (equal flow counts).  A snapshot graph is
encoded with the same host-as-node / flow-as-edge GraphSAGE encoder used everywhere else, then:

  dysat   : DySAT-style  -- causal temporal self-attention across a node's snapshot embeddings
  evolve  : EvolveGCN-O-style -- the neighbour-aggregation weight matrix of every layer is
            evolved over snapshots by a GRU (W_t = GRU(W_{t-1}))

These are faithful-in-spirit adaptations (single view, no node attributes beyond the
degree/volume statistics), not the original code bases; the paper labels them "-style".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gsl import Cfg, GSLNet, GData, make_spec


def range_chunks(data, split, spec, lo, hi, chunk):
    sp = data.s[split]

    def it():
        for a in range(lo, hi, chunk):
            sl = slice(a, min(a + chunk, hi))
            yield sp["src"][sl], sp["dst"][sl], data.feats(split, spec, sl)
    return it


class TemporalNet(nn.Module):
    own_sampler = True

    def __init__(self, data: GData, mode="dysat", S=10, d=32, L=2, per_snap=3072, shortcut=False):
        super().__init__()
        self.mode, self.S, self.per_snap, self.d = mode, S, per_snap, d
        self.cfg = Cfg(name=mode, views="all", kind="fixed", d=d, L=L, attn=False, glob="uniform", shortcut=shortcut)
        self.enc = GSLNet(self.cfg, data)
        self.spec = self.enc.spec
        self.views = self.enc.views
        if mode == "dysat":
            self.pos = nn.Parameter(torch.randn(S, d) * 0.1)
            self.q, self.k, self.v = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        else:
            self.gru = nn.ModuleList([nn.GRUCell(d, d) for _ in range(L)])
        self.reg_terms = {}

    def _bounds(self, n):
        return [int(round(i * n / self.S)) for i in range(self.S + 1)]

    def _weights(self):
        """EvolveGCN-O: W_t = GRU(W_{t-1}) per layer; returns list over t of per-layer weights."""
        Ws = [[lay[self.views[0]].nh_f.weight for lay in self.enc.layers]]
        for t in range(1, self.S):
            prev = Ws[-1]
            Ws.append([self.gru[l](prev[l], prev[l]) for l in range(len(prev))])
        return Ws

    def _set_w(self, w_list):
        for l, lay in enumerate(self.enc.layers):
            if w_list is None:
                lay[self.views[0]]._ov.pop("f", None)
            else:
                lay[self.views[0]]._ov["f"] = w_list[l]

    def _temporal(self, Z):                      # Z: [S,N,d] -> [S,N,d]
        if self.mode != "dysat":
            return Z
        X = (Z + self.pos.unsqueeze(1)).permute(1, 0, 2)                      # N,S,d
        att = (self.q(X) @ self.k(X).transpose(1, 2)) / math.sqrt(self.d)
        mask = torch.triu(torch.ones(self.S, self.S, device=Z.device), 1).bool()
        att = att.masked_fill(mask, -1e9).softmax(-1)
        return (Z.permute(1, 0, 2) + att @ self.v(X)).permute(1, 0, 2)

    def train_loss(self, data, idx, pos_weight):
        sp = data.s["train"]
        bnd = self._bounds(sp["n"])
        Ws = self._weights() if self.mode == "evolve" else None
        Z, batches = [], []
        for t in range(self.S):
            ids = torch.randint(bnd[t], bnd[t + 1], (self.per_snap,), device=sp["src"].device)
            src, dst = sp["src"][ids], sp["dst"][ids]
            xs = data.feats("train", self.spec, ids)
            if Ws is not None:
                self._set_w(Ws[t])
            Z.append(self.enc.encode(lambda s=src, d_=dst, x=xs: [(s, d_, x)], sp["node_x"])[self.views[0]])
            batches.append((ids, src, dst, xs))
        self._set_w(None)
        Z = self._temporal(torch.stack(Z, 0))
        logits, ys = [], []
        for t, (ids, src, dst, xs) in enumerate(batches):
            logits.append(self.enc.classify(Z[t], src, dst, xs))
            ys.append(sp["y"][ids].float())
        bce = F.binary_cross_entropy_with_logits(torch.cat(logits), torch.cat(ys), pos_weight=pos_weight)
        return bce, bce.detach()

    @torch.no_grad()
    def predict(self, data, split, chunk=131072, capture=None):
        self.eval()
        sp = data.s[split]
        bnd = self._bounds(sp["n"])
        Ws = self._weights() if self.mode == "evolve" else None
        Z = []
        for t in range(self.S):
            if Ws is not None:
                self._set_w(Ws[t])
            Z.append(self.enc.encode(range_chunks(data, split, self.spec, bnd[t], bnd[t + 1], chunk), sp["node_x"])[self.views[0]])
        self._set_w(None)
        Z = self._temporal(torch.stack(Z, 0))
        out = []
        for t in range(self.S):
            for a in range(bnd[t], bnd[t + 1], chunk):
                sl = slice(a, min(a + chunk, bnd[t + 1]))
                out.append(self.enc.classify(Z[t], sp["src"][sl], sp["dst"][sl], data.feats(split, self.spec, sl)))
        self.last_info = {}
        return torch.sigmoid(torch.cat(out))



class TGNNet(nn.Module):
    """TGN-style continuous-time baseline: a per-host memory updated by a GRU from flow events in time order.
    Each flow is classified from the memory of its two endpoints *before* the event updates the memory (causal)."""
    own_sampler = True

    def __init__(self, data: GData, S=40, d=32, per_snap=1024, shortcut=False):
        super().__init__()
        self.S, self.per_snap, self.d, self.shortcut = S, per_snap, d, shortcut
        self.spec = make_spec("all")
        self.N = data.n_nodes
        din = sum(data.dims.values())
        self.node_in = nn.Sequential(nn.Linear(4, d), nn.ReLU())
        self.edge_proj = nn.Sequential(nn.Linear(din, d), nn.ReLU())
        self.msg = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU())
        self.gru = nn.GRUCell(d, d)
        self.head = nn.Sequential(nn.Linear(2 * d + (d if shortcut else 0), 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
        self.cfg = Cfg(name="tgn")
        self.reg_terms = {}

    def _bounds(self, n):
        return [int(round(i * n / self.S)) for i in range(self.S + 1)]

    def _step(self, mem, src, dst, x):
        e = self.edge_proj(x)
        ms, md = mem[src], mem[dst]
        logit_in = [ms, md] + ([e] if self.shortcut else [])
        logit = self.head(torch.cat(logit_in, 1)).squeeze(-1)
        N = self.N
        oh_s, oh_d = F.one_hot(src, N).float(), F.one_hot(dst, N).float()
        m_s = self.msg(torch.cat([ms, md, e], 1)); m_d = self.msg(torch.cat([md, ms, e], 1))
        cnt = (oh_s.sum(0) + oh_d.sum(0))
        agg = (oh_s.t() @ m_s + oh_d.t() @ m_d) / cnt.clamp(min=1).unsqueeze(1)
        new = self.gru(agg, mem)
        mem = torch.where((cnt > 0).unsqueeze(1), new, mem)
        return mem, logit

    def train_loss(self, data, idx, pos_weight):
        sp = data.s["train"]; bnd = self._bounds(sp["n"])
        mem = self.node_in(sp["node_x"]); logits, ys = [], []
        for t in range(self.S):
            ids = torch.randint(bnd[t], bnd[t + 1], (self.per_snap,), device=sp["src"].device)
            x = data.feats("train", self.spec, ids)["all"]
            mem, lg = self._step(mem, sp["src"][ids], sp["dst"][ids], x)
            logits.append(lg); ys.append(sp["y"][ids].float())
        bce = F.binary_cross_entropy_with_logits(torch.cat(logits), torch.cat(ys), pos_weight=pos_weight)
        return bce, bce.detach()

    @torch.no_grad()
    def predict(self, data, split, chunk=131072, capture=None):
        self.eval()
        sp = data.s[split]; bnd = self._bounds(sp["n"])
        mem = self.node_in(sp["node_x"]); out = []
        for t in range(self.S):
            sl = slice(bnd[t], bnd[t + 1])
            x = data.feats(split, self.spec, sl)["all"]
            mem, lg = self._step(mem, sp["src"][sl], sp["dst"][sl], x)
            out.append(lg)
        self.last_info = {}
        return torch.sigmoid(torch.cat(out))
