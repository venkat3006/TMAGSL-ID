"""
analyze.py -- aggregate per-seed JSON results into the tables / figures of the revised manuscript.

    python analyze.py --res res --out analysis

Outputs (analysis/):  summary.csv, robust.csv, stats.csv, graph_quality.csv, summary.json
                      fig_*.png (300 dpi)
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.titlesize": 9, "axes.labelsize": 9,
                     "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 330})
VIEWS = ["comm", "proto", "behav", "temp"]
VNAME = {"comm": "Communication", "proto": "Protocol", "behav": "Behavioral", "temp": "Temporal"}
MAIN = "TMAGSL-ID"


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def load(res):
    rows = []
    for f in glob.glob(os.path.join(res, "*.json")):
        r = json.load(open(f))
        r["_file"] = os.path.basename(f)
        rows.append(r)
    return rows


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="res")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = [r for r in load(a.res) if "diagnostic" not in r["model"]]
    df = pd.DataFrame([{k: r.get(k) for k in ["model", "seed", "f1", "precision", "recall", "auc", "ap", "fpr", "f1_at_0.5",
                                              "train_time_s", "params", "best_epoch", "epochs_run", "degenerate", "peak_gpu_mb"]}
                       for r in R])
    order = []
    for m in df.model.unique():
        order.append(m)
    # ---------------- summary ----------------
    S = []
    for m, g in df.groupby("model"):
        lo, hi = ci95(g.f1)
        S.append({"model": m, "n_seeds": len(g), "F1_mean": g.f1.mean(), "F1_std": g.f1.std(ddof=1) if len(g) > 1 else 0.0,
                  "F1_ci_lo": lo, "F1_ci_hi": hi, "precision": g.precision.mean(), "recall": g.recall.mean(),
                  "AUC": g.auc.mean(), "AUC_std": g.auc.std(ddof=1) if len(g) > 1 else 0.0, "AP": g.ap.mean(),
                  "F1@0.5": g["f1_at_0.5"].mean(), "degenerate_seeds": int(g.degenerate.fillna(False).sum()),
                  "time_s": g.train_time_s.mean(), "params": g.params.mean(), "peak_gpu_mb": g.peak_gpu_mb.mean()})
    S = pd.DataFrame(S).sort_values("F1_mean", ascending=False)
    S.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    # ---------------- significance vs TMAGSL-ID (Welch, Holm) ----------------
    ref = df[df.model == MAIN].f1.values
    T = []
    for m, g in df.groupby("model"):
        if m == MAIN or len(g) < 2 or len(ref) < 2:
            continue
        t, p = stats.ttest_ind(ref, g.f1.values, equal_var=False)
        d = ref.mean() - g.f1.mean()
        diff = ref - g.f1.values.mean()
        T.append({"model": m, "delta_F1 (TMAGSL-ID minus model)": d, "welch_t": t, "p": p,
                  "mannwhitney_p": stats.mannwhitneyu(ref, g.f1.values).pvalue if len(g) > 1 else np.nan})
    T = pd.DataFrame(T)
    if len(T):
        T["p_holm"] = holm(T.p.fillna(1.0).values)
    T.to_csv(os.path.join(a.out, "stats.csv"), index=False)

    # ---------------- robustness ----------------
    RB = []
    for r in R:
        if "robust" in r:
            for k, v in r["robust"].items():
                RB.append({"model": r["model"], "seed": r["seed"], "scenario": k, "f1": v["f1"], "auc": v["auc"]})
            RB.append({"model": r["model"], "seed": r["seed"], "scenario": "clean", "f1": r["f1"], "auc": r["auc"]})
    RB = pd.DataFrame(RB)
    if len(RB):
        P = RB.groupby(["model", "scenario"]).f1.agg(["mean", "std"]).unstack("scenario")
        P.to_csv(os.path.join(a.out, "robust.csv"))

    # ---------------- fusion weights ----------------
    FW = []
    for r in R:
        if r.get("beta") is not None:
            FW.append({"model": r["model"], "seed": r["seed"], **{f"beta_{v}": b for v, b in zip(VIEWS, r["beta"])},
                       **({f"alpha_{v}": b for v, b in zip(VIEWS, r["alpha"])} if r.get("alpha") else {})})
    FW = pd.DataFrame(FW)
    if len(FW):
        FW.groupby("model").agg(["mean", "std"]).to_csv(os.path.join(a.out, "fusion_weights.csv"))

    # ---------------- figures ----------------
    show = S.sort_values("F1_mean")
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    y = np.arange(len(show))
    ax.barh(y, show.F1_mean, xerr=[show.F1_mean - show.F1_ci_lo, show.F1_ci_hi - show.F1_mean], color="#4C78A8", capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(show.model); ax.set_xlabel("Test F1 (mean, 95% CI over seeds)")
    lo = max(0.0, float(show.F1_ci_lo.min()) - 0.02); ax.set_xlim(lo, 1.005)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_main_f1.png")); plt.close(fig)

    if len(RB):
        keep = [m for m in [MAIN, "Fixed-uniform fusion", "TMAGSL-ID (static weights, no exchange)", "Multi-view, fixed graph (no GSL)",
                            "E-GraphSAGE", "GAT", "DySAT-style", "MV-IDGL-style (4 views)", "Random Forest", "MLP (no graph)"]
                if m in RB.model.unique()]
        sc = ["clean", "drop_comm", "drop_proto", "drop_behav", "drop_temp", "noise_1.0"]
        fig, ax = plt.subplots(figsize=(6.5, 5.2)); w = 0.8 / len(keep)
        for i, m in enumerate(keep):
            g = RB[RB.model == m].groupby("scenario").f1.mean().reindex(sc)
            ax.bar(np.arange(len(sc)) + i * w, g.values, w, label=m)
        ax.set_xticks(np.arange(len(sc)) + 0.4 - w / 2); ax.set_xticklabels(["clean", "drop\ncomm.", "drop\nprotocol", "drop\nbehavior", "drop\ntemporal", "noise\n(σ=1)"])
        ax.set_ylabel("Test F1"); ax.legend(ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22)); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fig_robust.png")); plt.close(fig)

    if len(FW):
        fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.4))
        for m, c in [("TMAGSL-ID", "#4C78A8"), ("TMAGSL-ID (static weights, no exchange)", "#F58518"), ("Fixed-uniform fusion", "#54A24B")]:
            g = FW[FW.model == m]
            if len(g):
                axs[0].errorbar(np.arange(4) + 0.1 * (["TMAGSL-ID", "TMAGSL-ID (static weights, no exchange)", "Fixed-uniform fusion"].index(m) - 1),
                                [g[f"beta_{v}"].mean() for v in VIEWS], [g[f"beta_{v}"].std() for v in VIEWS], fmt="o-", color=c, label=m, capsize=2)
        axs[0].axhline(0.25, color="gray", ls=":"); axs[0].set_xticks(range(4)); axs[0].set_xticklabels([VNAME[v][:5] + "." for v in VIEWS])
        axs[0].set_ylabel("global view weight β_k"); axs[0].legend(fontsize=8, loc="lower left")
        g = FW[FW.model == "TMAGSL-ID"]
        if len(g) and "alpha_comm" in g:
            axs[1].bar(range(4), [g[f"alpha_{v}"].mean() for v in VIEWS], yerr=[g[f"alpha_{v}"].std() for v in VIEWS], color="#4C78A8", capsize=2)
            axs[1].axhline(0.25, color="gray", ls=":"); axs[1].set_xticks(range(4)); axs[1].set_xticklabels([VNAME[v][:5] + "." for v in VIEWS])
            axs[1].set_ylabel("mean cross-view attention α_k")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_fusion_weights.png")); plt.close(fig)

    # learned affinity histograms / evolution / topology (TMAGSL-ID, first seed)
    main_runs = sorted([r for r in R if r["model"] == MAIN], key=lambda r: r["seed"])
    GQ = []
    if main_runs:
        r0 = main_runs[0]
        if "affinity" in r0:
            fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.2), sharey=True)
            for ax, v in zip(axs, VIEWS):
                h = np.array(r0["affinity"][v]["hist"]); ax.bar(np.linspace(0, 1, len(h), endpoint=False), h / h.sum(), width=1 / len(h), align="edge")
                ax.set_title(VNAME[v], fontsize=8); ax.set_xlabel("affinity")
            axs[0].set_ylabel("fraction of test edges"); fig.tight_layout()
            fig.savefig(os.path.join(a.out, "fig_affinity_hist.png")); plt.close(fig)
            # topology: host-pair mean-affinity graphs
            names = ["175.45.176", "149.171.126", "59.166.0"]
            fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.0))
            for ax, v in zip(axs, VIEWS):
                pm = np.array(r0["affinity"][v]["pair_mean"]); pc = np.array(r0["affinity"][v]["pair_cnt"])
                N = pm.shape[0]
                U = (pm * pc + pm.T * pc.T) / np.maximum(pc + pc.T, 1)
                cnt = pc + pc.T
                im = ax.imshow(np.where(cnt > 0, U, np.nan), cmap="viridis", vmin=0, vmax=1)
                ax.set_title(VNAME[v], fontsize=8); ax.set_xticks([]); ax.set_yticks([])
                thr = np.nanmean(np.where(cnt > 0, U, np.nan))
                G = nx.Graph(); G.add_nodes_from(range(N))
                for i in range(N):
                    for j in range(i + 1, N):
                        if cnt[i, j] > 0 and U[i, j] >= thr:
                            G.add_edge(i, j, weight=U[i, j])
                G0 = nx.Graph(); G0.add_nodes_from(range(N))
                for i in range(N):
                    for j in range(i + 1, N):
                        if cnt[i, j] > 0:
                            G0.add_edge(i, j)
                for nm, GG in [("fixed (any flow)", G0), (f"learned-{v}", G)]:
                    if nm.startswith("fixed") and v != "comm":
                        continue
                    comps = list(nx.connected_components(GG))
                    try:
                        mod = nx.community.modularity(GG, nx.community.greedy_modularity_communities(GG)) if GG.number_of_edges() else 0.0
                    except Exception:
                        mod = float("nan")
                    GQ.append({"graph": nm, "nodes_active": int(sum(1 for n in GG if cnt[n].sum() > 0)), "edges": GG.number_of_edges(),
                               "density": nx.density(GG), "avg_degree": 2 * GG.number_of_edges() / N, "components": len(comps),
                               "clustering": nx.average_clustering(GG), "modularity": mod,
                               "avg_edge_weight": float(np.mean([d["weight"] for *_, d in GG.edges(data=True)])) if nm.startswith("learned") and GG.number_of_edges() else 1.0})
            fig.colorbar(im, ax=axs, fraction=0.02); fig.savefig(os.path.join(a.out, "fig_topology.png"), bbox_inches="tight"); plt.close(fig)
            pd.DataFrame(GQ).to_csv(os.path.join(a.out, "graph_quality.csv"), index=False)
        if "evolution" in r0:
            fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6))
            for v in VIEWS:
                ep = [e["epoch"] for e in r0["evolution"]]
                mu = np.array([e["stats"][v]["mean"] for e in r0["evolution"]]); sd = np.array([e["stats"][v]["std"] for e in r0["evolution"]])
                axs[0].plot(ep, mu, marker="o", label=VNAME[v]); axs[0].fill_between(ep, mu - sd, mu + sd, alpha=0.15)
                axs[1].plot(ep, sd, marker="o", label=VNAME[v])
            axs[0].set_xlabel("epoch"); axs[0].set_ylabel("mean learned affinity"); axs[1].set_xlabel("epoch"); axs[1].set_ylabel("std of affinity across edges")
            axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_evolution.png")); plt.close(fig)
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for r in main_runs[:5]:
            ax.plot([h["epoch"] for h in r["history"]], [h["val_f1"] for h in r["history"]], alpha=0.7)
        ax.set_xlabel("epoch"); ax.set_ylabel("validation F1"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_curves.png")); plt.close(fig)

    json.dump({"n_runs": len(R), "models": sorted(df.model.unique().tolist())}, open(os.path.join(a.out, "summary.json"), "w"))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(S[["model", "n_seeds", "F1_mean", "F1_std", "F1_ci_lo", "F1_ci_hi", "AUC", "AP", "degenerate_seeds", "time_s"]].round(4).to_string(index=False))
    if len(T):
        print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()




