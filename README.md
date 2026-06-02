# FedHallucinationGuard

This is the code for FedHallucinationGuard, a federated learning framework for detecting hallucinations in large language model outputs. The idea is straightforward: instead of sending all your data to one place, each client trains locally and only shares model updates. A trust-and-drift weighting mechanism decides how much to trust each client's update based on how consistent and stable their signals are.

The framework uses three signals to judge whether a generated response is hallucinated — a semantic contradiction score from an NLI model, a retrieval consistency score from BM25, and a predictive uncertainty estimate from Monte Carlo Dropout. These get fused into the local transformer and influence how the server aggregates updates.

---

## What's in here

```
FedHallucinationGuard/
├── train_federated.py      # Core framework — model, clients, server, training loop
├── run_experiment.py       # Entry point — loads data, runs a method, saves results
├── baselines.py            # FedAvg, FedProx, FedAdam, Uncertainty-Only, Centralised
├── collect_results.py      # Aggregates seed results and prints paper tables
├── configs/
│   └── default.yaml        # All hyperparameters in one place
├── data/
│   └── load_datasets.py    # Loaders for TruthfulQA, HaluEval, FEVER, MedHallu
├── utils/
│   └── analyse_results.py  # Table generation and significance tests
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

You'll need a GPU. The experiments were run on 4× NVIDIA A100 40GB. Single GPU works fine for one seed at a time, just takes longer.

---

## Running experiments

**Single run:**
```bash
python run_experiment.py --dataset halueval --method proposed --seed 42
```

**All five seeds (for paper results):**
```bash
for SEED in 42 123 456 789 1024; do
    python run_experiment.py --dataset halueval --method proposed --seed $SEED
done
```

**Baselines use the same command, just change `--method`:**
```bash
python run_experiment.py --dataset halueval --method fedavg --seed 42
python run_experiment.py --dataset halueval --method fedprox --seed 42
python run_experiment.py --dataset halueval --method fedadam --seed 42
python run_experiment.py --dataset halueval --method centralised --seed 42
```

Supported datasets: `halueval`, `truthfulqa`, `fever`, `medhallu`

---

## Getting paper tables

Once all seeds are done, run:

```bash
python collect_results.py --dataset halueval --output_dir results/
```

This prints the performance table with mean ± std, the Wilcoxon significance test results, confusion matrix, and hardware info. Results are also saved as a JSON summary.

For the full breakdown across datasets:
```bash
python utils/analyse_results.py --results_dir results/ --dataset halueval
```

---

## Configuration

Everything lives in `configs/default.yaml`. The main things you might want to change:

| Parameter | Default | What it does |
|-----------|---------|-------------|
| `n_clients` | 50 | Number of federated clients |
| `M` | 15 | Clients sampled per round |
| `n_rounds` | 100 | Communication rounds |
| `beta` | 0.6 | Trust score mixing (semantic vs uncertainty) |
| `lambda` | 1.0 | Drift penalisation strength |
| `dirichlet_alpha` | 0.5 | Non-IID skew (lower = more heterogeneous) |

---

## Notes

- Results are saved per-seed as `results/{dataset}_{method}_seed{seed}.json`
- The data loaders pull from HuggingFace automatically on first run
- MedHallu requires access to `qchen2026/MedHallu` on HuggingFace; if that's unavailable, place a `medhallu.jsonl` file in `data/` and update the loader
- For the full NLI and BM25 retrieval pipeline, `compute_nli_scores` and `compute_retrieval_scores` in `train_federated.py` are the functions to fill in — the framework runs with placeholder signal values if you skip this
