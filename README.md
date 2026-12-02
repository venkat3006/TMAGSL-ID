# TMAGSL-ID

Task-driven multi-view graph structure learning for intrusion detection on NetFlow data (NF-UNSW-NB15-v3 and NF-ToN-IoT-v3).

The code trains the four-view model and all baselines on the full dataset (2,365,424 flows, no subsampling) and runs on a 2 GB GPU.

## Dataset

The dataset is not included. Download NF-UNSW-NB15-v3 from the University of Queensland:
<https://espace.library.uq.edu.au/view/UQ:6e0eda1>

## Files

| File | Purpose |
|---|---|
| `prep_data.py` | Chronological 70/15/15 split, four edge views, train-only scaling |
| `gsl.py` | TMAGSL-ID and graph baselines (GCN, GAT, E-GraphSAGE, IDGL-, GRCN-, Pro-GNN-style) |
| `temporal.py` | DySAT-, EvolveGCN- and TGN-style baselines |
| `train.py` | Model registry, training, metrics, view-dropout and noise tests |
| `run_all.py` | Runs the neural models over all seeds (skips finished runs) |
| `tabular.py` | Random Forest, gradient boosting, source-host-rule diagnostic |
| `analyze.py` | Confidence intervals, significance tests, tables and figures |
| `plot_view_graphs.py` | Figure of the four learned view graphs |
| `res/` | Per-seed results (JSON) and saved test probabilities (NPZ) |
| `analysis/` | Summary tables (CSV) and figures |
| `RESULTS.md` | Results summary |

The baselines marked "-style" are re-implementations in a shared engine, not the original authors' code.

## Run

```bash
pip install -r requirements.txt
```

```bash
python prep_data.py --csv NF-UNSW-NB15-v3.csv --out cache/nfv3_full.pt
```

The repository already holds the published results in `res/`, and finished runs are skipped. To train from scratch, write to a new folder:

```bash
python run_all.py --cache cache/nfv3_full.pt --out res_new --seeds 10 --max-epochs 14 --min-epochs 5 --patience 3 --evo-epochs 1 2 3 5 8 12 14
```

```bash
python tabular.py --cache cache/nfv3_full.pt --out res_new --seeds 10
```

```bash
python analyze.py --res res_new --out analysis_new
```

To rebuild the tables from the published results, use `python analyze.py --res res --out analysis`.
To draw the view graphs (after `prep_data.py`):

```bash
mkdir figs
```

```bash
python plot_view_graphs.py
```

Tested with Python 3.10, PyTorch 2.14 (CUDA) and an NVIDIA MX450 (2 GB). The neural runs take a few hours.

## Second dataset: NF-ToN-IoT-v3

Download it from the University of Queensland: <https://staff.itee.uq.edu.au/marius/NIDS_datasets/>
(the copy used for the published results came from the Kaggle mirror <https://www.kaggle.com/datasets/seyhed/nf-ton-iot-v3>).

| File | Purpose |
|---|---|
| `prep_ton.py` | Memory-efficient preparation of all 27,520,260 flows, read straight from the zip |
| `run_ton.py` | TMAGSL-ID, selected baselines and Random Forest (its docstring lists the settings that differ) |
| `ton_res/` | Per-seed results (JSON) and the run log |
| `ton_summary.json` | Split and per-class flow counts |

```bash
python prep_ton.py --zip <zip containing NF-ToN-IoT-v3.csv> --out cache/ton_full.pt
```

```bash
python run_ton.py --cache cache/ton_full.pt --out ton_res_new --seeds 10
```

It needs about 16 GB of system memory and several hours on the MX450. All test attack flows belong to classes absent from training, and some seeds of several models fail on this split, including TMAGSL-ID (6 of 10 seeds below F1 = 0.70).
The recorded training time of E-GraphSAGE seed 1102 includes a period in which the computer was asleep and is not a valid timing.

### Post-hoc follow-up: edge readout

`PROTOCOL_edge_readout.md` (written before the runs) describes a follow-up in which the classifier also receives the flow's own features. It was designed after the test results of the original runs were known.

```bash
python run_ton.py --cache cache/ton_full.pt --out ton_res_new --readout edge --seeds 10 --models TMAGSL-ID "Fixed-uniform fusion" "TMAGSL-ID (hard rewiring)" "Multi-view, fixed graph (no GSL)" E-GraphSAGE GAT "MV-IDGL-style (4 views)"
```

`ton_res_edge/` holds the 70 published per-seed results, and `python compare_edge.py` compares them with `ton_res/`.
The recorded training time of E-GraphSAGE seed 1102 in `ton_res/` includes a period in which the computer was asleep and is not a valid timing.

## Note on the benchmark

In NF-UNSW-NB15-v3, every attack flow comes from four source hosts (175.45.176.0 to 175.45.176.3), and every flow from those hosts is an attack.
A rule that uses only the source address reaches F1 = 1.000, so strong models saturate on this dataset and their differences should be read with that in mind.
