import json, numpy as np, networkx as nx, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8})
hosts = torch.load("cache/nfv3_full.pt")["hosts"]
r = json.load(open("res/TMAGSL-ID__s1000.json"))["affinity"]
V = ["comm", "proto", "behav", "temp"]; NM = {"comm": "Communication view", "proto": "Protocol view", "behav": "Behavioral view", "temp": "Temporal view"}
N = len(hosts)
def sym(v):
    pm = np.array(r[v]["pair_mean"]); pc = np.array(r[v]["pair_cnt"])
    cnt = pc + pc.T
    return np.where(cnt > 0, (pm * pc + pm.T * pc.T) / np.maximum(cnt, 1), np.nan), cnt
U = {v: sym(v) for v in V}
union = nx.Graph(); union.add_nodes_from(range(N))
for i in range(N):
    for j in range(i + 1, N):
        if U["comm"][1][i, j] > 0: union.add_edge(i, j)
pos = nx.spring_layout(union, seed=7, k=0.9)
def col(h):
    return "#C0392B" if h.startswith("175.45.176") else ("#2E86C1" if h.startswith("149.171.126") else ("#27AE60" if h.startswith("59.166") else "#7F8C8D"))
fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.3))
for ax, v in zip(axs, V):
    A, cnt = U[v]; thr = np.nanmean(A)
    G = nx.Graph(); G.add_nodes_from(range(N))
    ew = []
    for i in range(N):
        for j in range(i + 1, N):
            if cnt[i, j] > 0 and A[i, j] >= thr: G.add_edge(i, j); ew.append(A[i, j])
    nx.draw_networkx_nodes(union, pos, ax=ax, node_size=14, node_color=[col(h) for h in hosts], linewidths=0)
    nx.draw_networkx_edges(union, pos, ax=ax, edge_color="#DDDDDD", width=0.3)
    if ew:
        w = np.array(ew); w = 0.5 + 2.5 * (w - w.min()) / max(w.max() - w.min(), 1e-9)
        nx.draw_networkx_edges(G, pos, ax=ax, width=list(w), edge_color="#1F3A5F", alpha=0.8)
    ax.set_title(f"{NM[v]}\n{G.number_of_edges()} edges ≥ mean", fontsize=8); ax.axis("off")
fig.savefig("figs/fig_fourview_graphs.png", dpi=450, bbox_inches="tight"); print("ok")




