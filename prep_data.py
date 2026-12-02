"""
prep_data.py  --  Build the full-dataset graph tensors for TMAGSL-ID.

Reads the *complete* NF-UNSW-NB15-v3 CSV (2,365,424 flows, no subsampling),
sorts it chronologically, applies a 70/15/15 chronological split, derives the
four edge-feature views (Communication / Protocol / Behavioral / Temporal),
fits all scalers on the training split only, and stores everything in one
compact .pt cache that train.py loads straight onto the GPU.

Usage:
    python prep_data.py --csv path/NF-UNSW-NB15-v3.csv --out cache/nfv3_full.pt
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

TS = "FLOW_START_MILLISECONDS"
BEHAV_LOG = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS", "FLOW_DURATION_MILLISECONDS"]
FLAGS = ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]
IAT = [
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]
USECOLS = [TS, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL",
           "L7_PROTO", *BEHAV_LOG, *FLAGS, *IAT, "Label", "Attack"]


def pair_stats(src, dst, n_nodes):
    """Structure-only communication features (no labels): log pair flow count and
    bidirectional ratio, computed inside one split."""
    key = src.astype(np.int64) * n_nodes + dst.astype(np.int64)
    cnt = np.bincount(key, minlength=n_nodes * n_nodes).astype(np.float64)
    fwd = cnt[key]
    rev = cnt[dst.astype(np.int64) * n_nodes + src.astype(np.int64)]
    ratio = np.minimum(fwd, rev) / np.maximum(np.maximum(fwd, rev), 1.0)
    n = float(len(src))  # normalise by split size so the feature is split-invariant
    return np.stack([np.log1p(fwd / n * 1e6), ratio], 1).astype(np.float32)


def node_features(src, dst, in_bytes, out_bytes, n_nodes):
    """Degree / volume statistics per host inside one split (Section 3.3)."""
    out_deg = np.bincount(src, minlength=n_nodes)
    in_deg = np.bincount(dst, minlength=n_nodes)
    tx = np.bincount(src, weights=in_bytes + out_bytes, minlength=n_nodes)
    rx = np.bincount(dst, weights=in_bytes + out_bytes, minlength=n_nodes)
    n = float(len(src))                      # split-size-invariant: per-flow shares, not raw totals
    f = np.log1p(np.stack([out_deg / n * 1e4, in_deg / n * 1e4, tx / n, rx / n], 1)).astype(np.float32)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=float, default=0.70)
    ap.add_argument("--val", type=float, default=0.15)
    a = ap.parse_args()
    t0 = time.time()

    df = pd.read_csv(a.csv, usecols=USECOLS)
    n_all = len(df)
    print(f"loaded {n_all:,} flows in {time.time()-t0:.1f}s")
    df = df.sort_values(TS, kind="stable").reset_index(drop=True)
    df = df.fillna(0)

    hosts = sorted(set(df.IPV4_SRC_ADDR) | set(df.IPV4_DST_ADDR))
    hid = {h: i for i, h in enumerate(hosts)}
    src = df.IPV4_SRC_ADDR.map(hid).to_numpy(np.int64)
    dst = df.IPV4_DST_ADDR.map(hid).to_numpy(np.int64)
    n_nodes = len(hosts)
    y = df.Label.to_numpy(np.int64)
    cats = sorted(df.Attack.unique(), key=lambda c: (c != "Benign", c))
    cat = df.Attack.map({c: i for i, c in enumerate(cats)}).to_numpy(np.int64)
    ts = df[TS].to_numpy(np.int64)

    n_tr = int(a.train * n_all)
    n_va = int(a.val * n_all)
    bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, n_all)}

    # ---------------- raw (unscaled) view matrices ----------------
    # Protocol view: one-hot protocol, one-hot top-16 L7 protocols, scaled ports
    tr_slice = slice(*bounds["train"])
    top_l7 = df.L7_PROTO.iloc[tr_slice].round().astype(int).value_counts().index[:16].tolist()
    l7 = df.L7_PROTO.round().astype(int).to_numpy()
    prot = df.PROTOCOL.to_numpy()
    proto_cols = []
    for p_ in (6, 17, 1):
        proto_cols.append((prot == p_).astype(np.float32))
    proto_cols.append(((prot != 6) & (prot != 17) & (prot != 1)).astype(np.float32))
    for v in top_l7:
        proto_cols.append((l7 == v).astype(np.float32))
    proto_cols.append((~np.isin(l7, top_l7)).astype(np.float32))
    sp, dp = df.L4_SRC_PORT.to_numpy(), df.L4_DST_PORT.to_numpy()
    proto_cols += [sp / 65535.0, dp / 65535.0, (sp < 1024).astype(np.float32), (dp < 1024).astype(np.float32)]
    X_proto = np.stack(proto_cols, 1).astype(np.float32)
    proto_binary = X_proto.shape[1] - 2 - 2  # first block binary; last 4 are ports/flags
    proto_cont_idx = [X_proto.shape[1] - 4, X_proto.shape[1] - 3]

    # Behavioral view: log1p volumes + 3x5 TCP flag bits
    Xb_cont = np.log1p(df[BEHAV_LOG].to_numpy(np.float64))
    bits = []
    for f in FLAGS:
        v = df[f].to_numpy().astype(np.int64)
        for b in range(5):
            bits.append(((v >> b) & 1).astype(np.float32))
    Xb_bits = np.stack(bits, 1)

    # Temporal view: log1p IAT statistics
    X_temp = np.log1p(df[IAT].to_numpy(np.float64))

    # Communication view needs per-split pair statistics
    comm = np.zeros((n_all, 2), np.float32)
    node_x = {}
    for s, (lo, hi) in bounds.items():
        comm[lo:hi] = pair_stats(src[lo:hi], dst[lo:hi], n_nodes)
        node_x[s] = node_features(src[lo:hi], dst[lo:hi],
                                  df.IN_BYTES.to_numpy(np.float64)[lo:hi],
                                  df.OUT_BYTES.to_numpy(np.float64)[lo:hi], n_nodes)

    # ---------------- train-only standardisation ----------------
    def fit_std(M, rows):
        mu = M[rows].mean(0)
        sd = M[rows].std(0)
        sd[sd < 1e-6] = 1.0
        return mu, sd

    def apply_std(M, mu, sd):
        return np.clip((M - mu) / sd, -8.0, 8.0).astype(np.float32)

    rows = np.arange(*bounds["train"])
    mu, sd = fit_std(Xb_cont, rows); Xb_cont = apply_std(Xb_cont, mu, sd)
    mu, sd = fit_std(X_temp, rows); X_temp = apply_std(X_temp, mu, sd)
    mu, sd = fit_std(comm, rows); comm_s = apply_std(comm, mu, sd)
    mu, sd = fit_std(X_proto[:, proto_cont_idx].astype(np.float64), rows)
    X_proto[:, proto_cont_idx] = apply_std(X_proto[:, proto_cont_idx].astype(np.float64), mu, sd)
    X_behav = np.concatenate([Xb_cont, Xb_bits], 1)

    nx_mu = node_x["train"].mean(0); nx_sd = node_x["train"].std(0); nx_sd[nx_sd < 1e-6] = 1
    views = {"comm": comm_s, "proto": X_proto, "behav": X_behav, "temp": X_temp.astype(np.float32)}

    out = {"n_nodes": n_nodes, "hosts": hosts, "cats": cats,
           "view_names": ["comm", "proto", "behav", "temp"], "splits": {}}
    for s, (lo, hi) in bounds.items():
        out["splits"][s] = {
            "src": torch.from_numpy(src[lo:hi]),
            "dst": torch.from_numpy(dst[lo:hi]),
            "y": torch.from_numpy(y[lo:hi]),
            "cat": torch.from_numpy(cat[lo:hi]),
            "ts": torch.from_numpy(ts[lo:hi]),
            "x": {k: torch.from_numpy(v[lo:hi]).half() for k, v in views.items()},
            "node_x": torch.from_numpy((node_x[s] - nx_mu) / nx_sd).float(),
        }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out, a.out)

    summ = {"flows_total": n_all, "n_hosts": n_nodes, "categories": cats,
            "view_dims": {k: int(v.shape[1]) for k, v in views.items()}, "splits": {}}
    for s, (lo, hi) in bounds.items():
        yy = y[lo:hi]
        summ["splits"][s] = {"flows": int(hi - lo), "attack": int(yy.sum()),
                             "attack_rate": float(yy.mean()),
                             "hosts_active": int(len(set(src[lo:hi]) | set(dst[lo:hi]))),
                             "t_start": int(ts[lo]), "t_end": int(ts[hi - 1]),
                             "per_category": {c: int((cat[lo:hi] == i).sum()) for i, c in enumerate(cats)}}
    json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))
    print(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()


