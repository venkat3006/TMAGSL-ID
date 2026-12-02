"""
run_all.py -- run every neural model for N seeds on the FULL dataset (resumable).

    python run_all.py --cache cache/nfv3_full.pt --out results --seeds 10
    python run_all.py --models "TMAGSL-ID" "GAT" --seeds 3 --max-epochs 2     # quick smoke test
"""
import argparse
import glob
import os
import sys
import time

import torch

from gsl import GData
from train import all_neural_names, run_one

MAIN_SAVE = {"TMAGSL-ID", "TMAGSL-ID (hard rewiring)", "Fixed-uniform fusion",
             "TMAGSL-ID (static weights, no exchange)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-list", type=int, nargs="*", default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--epoch-frac", type=float, default=0.5)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--min-epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--evo-epochs", type=int, nargs="*", default=[1, 2, 3, 5, 8, 12, 16, 20])
    ap.add_argument("--readout", choices=["node", "edge"], default="node")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = GData(a.cache, dev)
    names = a.models or all_neural_names()
    seeds = a.seed_list if a.seed_list else [1000 + 17 * i for i in range(a.seeds)]
    print(f"device={dev} models={len(names)} seeds={seeds}", flush=True)
    for name in names:
        for sd in seeds:
            tag = name.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "").replace(":", "").replace(",", "")
            if a.skip_existing and os.path.exists(os.path.join(a.out, f"{tag}__s{sd}.json")):
                continue
            try:
                run_one(name, sd, data, a, a.out, save_preds=(name in MAIN_SAVE),
                        evolution=(name == "TMAGSL-ID" and sd == seeds[0]),
                        log=lambda s: print(s, flush=True))
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM: {name} seed {sd}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

