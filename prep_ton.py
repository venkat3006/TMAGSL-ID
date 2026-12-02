"""
prep_ton.py -- memory-efficient preparation of NF-ToN-IoT-v3 (27.5M flows) read straight from the zip.
Same views, chronological 70/15/15 split and train-only scaling as prep_data.py.

    python prep_ton.py --zip "archive (4).zip" --out cache/ton_full.pt
"""
import argparse
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from prep_data import BEHAV_LOG, FLAGS, IAT, TS, USECOLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--member", default="NF-ToN-IoT-v3.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    hid, cid = {}, {}
    parts = {k: [] for k in ["ts", "src", "dst", "sp", "dp", "prot", "l7", "behav", "flags", "iat", "y", "cat"]}
    with zipfile.ZipFile(a.zip).open(a.member) as f:
        for ch in pd.read_csv(f, usecols=USECOLS, chunksize=1_000_000):
            ch = ch.fillna(0)
            for col, key, table, dt in (("IPV4_SRC_ADDR", "src", hid, np.int32), ("IPV4_DST_ADDR", "dst", hid, np.int32),
                                        ("Attack", "cat", cid, np.int8)):
                codes, uni = pd.factorize(ch[col])
                m = np.array([table.setdefault(u, len(table)) for u in uni], dt)
                parts[key].append(m[codes])
            parts["ts"].append(ch[TS].to_numpy(np.int64))
            parts["sp"].append(ch.L4_SRC_PORT.to_numpy(np.int32))
            parts["dp"].append(ch.L4_DST_PORT.to_numpy(np.int32))
            parts["prot"].append(ch.PROTOCOL.to_numpy(np.int16))
            parts["l7"].append(np.rint(ch.L7_PROTO.to_numpy(np.float64)).astype(np.int16))
            parts["behav"].append(np.log1p(np.clip(ch[BEHAV_LOG].to_numpy(np.float64), 0, None)).astype(np.float32))
            parts["flags"].append(ch[FLAGS].to_numpy(np.int16))
            parts["iat"].append(np.log1p(np.clip(ch[IAT].to_numpy(np.float64), 0, None)).astype(np.float32))
            parts["y"].append(ch.Label.to_numpy(np.int8))
    ts = np.concatenate(parts.pop("ts"))
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    n, N = len(ts), len(hid)

    def take(key):
        arr = np.concatenate(parts.pop(key))
        return arr[order]

    src, dst, y, cat = take("src"), take("dst"), take("y"), take("cat")
    print(f"read+sort {n:,} flows, {N:,} hosts, {time.time() - t0:.0f}s", flush=True)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    bounds = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, n)}

    def standardise(M):
        """in place, statistics from the training rows only"""
        for j in range(M.shape[1]):
            col = M[:, j]
            mu = col[:n_tr].mean(dtype=np.float64)
            sd = col[:n_tr].std(dtype=np.float64)
            sd = sd if sd > 1e-6 else 1.0
            M[:, j] = np.clip((col - mu) / sd, -8.0, 8.0)
        return M

    views = {}
    # ---- behavioural
    B = standardise(take("behav"))
    fl = take("flags")
    behav = np.empty((n, B.shape[1] + 15), np.float16)
    behav[:, :B.shape[1]] = B
    j = B.shape[1]
    for f_ in range(3):
        for b in range(5):
            behav[:, j] = (fl[:, f_] >> b) & 1
            j += 1
    views["behav"] = torch.from_numpy(behav)
    del B, fl
    # ---- temporal
    views["temp"] = torch.from_numpy(standardise(take("iat")).astype(np.float16))
    # ---- protocol
    prot, l7 = take("prot"), take("l7")
    sp_, dp_ = take("sp"), take("dp")
    top = pd.Series(l7[:n_tr]).value_counts().index[:16].to_numpy()
    P = np.zeros((n, 4 + 16 + 1 + 4), np.float16)
    for k, v in enumerate((6, 17, 1)):
        P[:, k] = prot == v
    P[:, 3] = ~np.isin(prot, [6, 17, 1])
    for k, v in enumerate(top):
        P[:, 4 + k] = l7 == v
    P[:, 20] = ~np.isin(l7, top)
    ports = standardise(np.stack([sp_ / 65535.0, dp_ / 65535.0], 1).astype(np.float32))
    P[:, 21:23] = ports
    P[:, 23] = sp_ < 1024
    P[:, 24] = dp_ < 1024
    views["proto"] = torch.from_numpy(P)
    del prot, l7, sp_, dp_, ports
    # ---- communication + node features (per split, split-size invariant)
    comm = np.empty((n, 2), np.float32)
    node_x = {}
    # raw byte counts are recovered from the standardised-view inputs, so keep a separate copy of volumes
    vol_log = None
    for s, (lo, hi) in bounds.items():
        key = src[lo:hi].astype(np.int64) * N + dst[lo:hi]
        uni, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        rkey = (uni % N) * N + uni // N
        pos = np.minimum(np.searchsorted(uni, rkey), len(uni) - 1)
        rcnt = np.where(uni[pos] == rkey, cnt[pos], 0)
        ratio = np.minimum(cnt, rcnt) / np.maximum(np.maximum(cnt, rcnt), 1)
        m = hi - lo
        comm[lo:hi, 0] = np.log1p(cnt / m * 1e6)[inv]
        comm[lo:hi, 1] = ratio[inv]
        out_deg = np.bincount(src[lo:hi], minlength=N)
        in_deg = np.bincount(dst[lo:hi], minlength=N)
        node_x[s] = np.stack([np.log1p(out_deg / m * 1e4), np.log1p(in_deg / m * 1e4)], 1).astype(np.float32)
    del vol_log
    views["comm"] = torch.from_numpy(standardise(comm).astype(np.float16))
    mu, sd = node_x["train"].mean(0), node_x["train"].std(0)
    sd[sd < 1e-6] = 1

    cats = [None] * len(cid)
    for k, v in cid.items():
        cats[v] = k
    # put Benign first
    perm = sorted(range(len(cats)), key=lambda i: (cats[i] != "Benign", cats[i]))
    remap = np.empty(len(cats), np.int8)
    remap[perm] = np.arange(len(cats))
    cat = remap[cat]
    cats = [cats[i] for i in perm]

    out = {"n_nodes": N, "hosts": list(hid), "cats": cats, "view_names": ["comm", "proto", "behav", "temp"], "splits": {}}
    summ = {"flows_total": n, "n_hosts": N, "categories": cats, "splits": {}}
    for s, (lo, hi) in bounds.items():
        z = (node_x[s] - mu) / sd
        # same 4-column layout as the UNSW cache (degrees; volume columns are not used for this dataset)
        z4 = np.concatenate([z, np.zeros_like(z)], 1).astype(np.float32)
        out["splits"][s] = {"src": torch.from_numpy(src[lo:hi].copy()), "dst": torch.from_numpy(dst[lo:hi].copy()),
                            "y": torch.from_numpy(y[lo:hi].copy()), "cat": torch.from_numpy(cat[lo:hi].copy()),
                            "x": {k: v[lo:hi] for k, v in views.items()}, "node_x": torch.from_numpy(z4)}
        yy = y[lo:hi]
        summ["splits"][s] = {"flows": int(hi - lo), "attack": int(yy.sum()), "attack_rate": float(yy.mean()),
                             "hosts_active": int(len(np.union1d(src[lo:hi], dst[lo:hi]))),
                             "t_start": int(ts[lo]), "t_end": int(ts[hi - 1]),
                             "per_category": {c: int((cat[lo:hi] == i).sum()) for i, c in enumerate(cats)}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # clone per split so that torch.save does not store the full tensor once per slice
    for s in out["splits"]:
        out["splits"][s]["x"] = {k: v.clone() for k, v in out["splits"][s]["x"].items()}
    del views, behav, P, comm
    torch.save(out, a.out)
    json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print(json.dumps(summ["splits"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
