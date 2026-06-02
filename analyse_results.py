import json
import os
import argparse
import numpy as np
import scipy.stats as stats
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_results(results_dir):
    results = {}
    for fname in os.listdir(results_dir):
        if fname.endswith('_results.json'):
            dataset = fname.replace('_results.json', '')
            with open(os.path.join(results_dir, fname)) as f:
                results[dataset] = json.load(f)
    return results


def print_main_table(results):
    print("\n" + "="*70)
    print("TABLE 6: Overall Hallucination Detection Performance")
    print("="*70)
    print(f"{'Method':<35} {'TruthfulQA F1':>15} {'HaluEval F1':>13} {'FEVER F1':>10} {'AUROC':>8}")
    print("-"*70)

    methods = ['centralized', 'fedavg', 'fedadam', 'fedprox',
               'uncertainty_only', 'proposed']
    method_labels = {
        'centralized': 'Centralized Transformer',
        'fedavg': 'FedAvg [10]',
        'fedadam': 'FedAdam [11]',
        'fedprox': 'FedProx [15]',
        'uncertainty_only': 'Uncertainty-Only',
        'proposed': 'FedHallucinationGuard'
    }

    for m in methods:
        row = []
        for ds in ['truthfulqa', 'halueval', 'fever']:
            if ds in results and m in results[ds]:
                r = results[ds][m]
                f1_str = f"{r['f1_mean']:.3f} ±{r['f1_std']:.3f}"
            else:
                f1_str = "—"
            row.append(f1_str)

        auroc_vals = [
            results[ds][m]['auroc_mean']
            for ds in ['truthfulqa', 'halueval', 'fever']
            if ds in results and m in results[ds]
        ]
        auroc_str = f"{np.mean(auroc_vals):.3f}" if auroc_vals else "—"

        label = method_labels.get(m, m)
        bold = "**" if m == 'proposed' else ""
        print(f"{bold}{label:<35}{bold} {row[0]:>15} {row[1]:>13} {row[2]:>10} {auroc_str:>8}")

    print("="*70)


def print_significance_table(results, dataset='halueval'):
    print("\n" + "="*50)
    print(f"SIGNIFICANCE TABLE (dataset: {dataset})")
    print("="*50)
    print(f"{'Comparison':<35} {'p-value':>10} {'Significant':>12}")
    print("-"*50)

    if dataset not in results:
        print("Dataset not found in results")
        return

    ds = results[dataset]
    if 'proposed' not in ds:
        print("Proposed method results not found")
        return

    proposed_scores = ds['proposed']['f1_per_seed']

    for baseline in ['fedavg', 'fedadam', 'fedprox', 'uncertainty_only']:
        if baseline not in ds:
            continue
        baseline_scores = ds[baseline]['f1_per_seed']
        try:
            stat, pval = stats.wilcoxon(proposed_scores, baseline_scores)
            sig = "Yes (p<0.05)" if pval < 0.05 else "No"
            label = f"Proposed vs {baseline.upper()}"
            print(f"{label:<35} {pval:>10.4f} {sig:>12}")
        except Exception as e:
            print(f"Could not compute significance for {baseline}: {e}")

    print("="*50)


def print_confusion_matrix(results, method='proposed', dataset='halueval'):
    print("\n" + "="*50)
    print(f"CONFUSION MATRIX — {method} on {dataset}")
    print("="*50)

    if dataset not in results or method not in results[dataset]:
        print("Results not found")
        return

    cm = results[dataset][method].get('confusion_matrix')
    if not cm:
        print("No confusion matrix in results")
        return

    cm = np.array(cm)
    if cm.shape != (2, 2):
        print(f"Unexpected CM shape: {cm.shape}")
        return

    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / cm.sum()

    print(f"{'':>30} {'Pred Hallu':>12} {'Pred Non-Hallu':>15}")
    print(f"{'Actual Hallucinated':>30} {tp:>12} {fn:>15}")
    print(f"{'Actual Non-Hallucinated':>30} {fp:>12} {tn:>15}")
    print()
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  Accuracy  : {accuracy:.4f}")
    print("="*50)


def print_hardware_table(config_path='configs/default.yaml'):
    import yaml, torch, platform
    print("\n" + "="*40)
    print("HARDWARE UTILISATION")
    print("="*40)

    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception:
        config = {}

    print(f"  GPU        : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  CUDA       : {torch.version.cuda or 'N/A'}")
    print(f"  PyTorch    : {torch.__version__}")
    print(f"  Python     : {platform.python_version()}")
    if torch.cuda.is_available():
        mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"  Peak GPU Memory: {mem:.1f} GB  (measured during eval)")
    print("  Training time: measure with `time python train_federated.py`")
    print("="*40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results/')
    parser.add_argument('--dataset', default='halueval')
    args = parser.parse_args()

    results = load_results(args.results_dir)

    if not results:
        print(f"No result files found in {args.results_dir}")
        print("Run train_federated.py and save results as JSON first.")
        return

    print_main_table(results)
    print_significance_table(results, dataset=args.dataset)
    print_confusion_matrix(results, method='proposed', dataset=args.dataset)
    print_hardware_table()


if __name__ == '__main__':
    main()
