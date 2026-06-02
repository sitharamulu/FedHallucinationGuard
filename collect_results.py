import os, json, glob, argparse
import numpy as np
import scipy.stats as stats
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

METHODS = ['proposed', 'fedavg', 'fedadam', 'fedprox',
           'centralised', 'uncertainty_only']
METHOD_LABELS = {
    'centralised':      'Centralized Transformer',
    'proposed':         'FedHallucinationGuard (proposed)',
    'fedavg':           'FedAvg [10]',
    'fedadam':          'FedAdam [11]',
    'fedprox':          'FedProx [15]',
    'uncertainty_only': 'Uncertainty-Only [22],[23]',
}


def load_all(results_dir, dataset):
    data = {m: [] for m in METHODS}
    pattern = os.path.join(results_dir, f"{dataset}_*_seed*.json")
    for fpath in sorted(glob.glob(pattern)):
        with open(fpath) as f:
            r = json.load(f)
        method = r.get('method', 'unknown')
        if method in data:
            data[method].append(r)
    return data


def summarise(results_list):
    f1s    = [r['f1']    for r in results_list]
    aurocs = [r['auroc'] for r in results_list]
    return {
        'f1_mean':    np.mean(f1s),
        'f1_std':     np.std(f1s),
        'auroc_mean': np.mean(aurocs),
        'auroc_std':  np.std(aurocs),
        'f1_per_seed': f1s,
        'n_seeds':    len(f1s),
        'confusion_matrix': results_list[-1].get('confusion_matrix'),
        'precision':  results_list[-1].get('precision'),
        'recall':     results_list[-1].get('recall'),
        'accuracy':   results_list[-1].get('accuracy'),
        'wall_time':  results_list[-1].get('wall_time_hours'),
    }


def print_table6(summaries):
    print("\n" + "="*72)
    print("TABLE 6 — Overall hallucination detection performance (mean ± std)")
    print("="*72)
    print(f"{'Method':<38} {'F1 (mean±std)':>16} {'AUROC (mean±std)':>18}")
    print("-"*72)
    for m in METHODS:
        if m not in summaries or summaries[m] is None:
            continue
        s = summaries[m]
        bold = "**" if m == 'proposed' else "  "
        f1_str    = f"{s['f1_mean']:.3f} ±{s['f1_std']:.3f}"
        auroc_str = f"{s['auroc_mean']:.3f} ±{s['auroc_std']:.3f}"
        print(f"{bold}{METHOD_LABELS[m]:<38} {f1_str:>16} {auroc_str:>18}")
    print("="*72)
    print("All results: mean ± std over 5 independent runs "
          "(seeds 42, 123, 456, 789, 1024)")


def print_significance(summaries):
    print("\n" + "="*55)
    print("STATISTICAL SIGNIFICANCE (Wilcoxon signed-rank test)")
    print("="*55)
    print(f"{'Comparison':<35} {'p-value':>10} {'Result':>10}")
    print("-"*55)
    if 'proposed' not in summaries or not summaries['proposed']:
        print("Proposed results not found"); return
    prop = summaries['proposed']['f1_per_seed']
    for m in ['fedavg', 'fedadam', 'fedprox', 'uncertainty_only']:
        if m not in summaries or not summaries[m]:
            continue
        base = summaries[m]['f1_per_seed']
        if len(prop) != len(base) or len(prop) < 2:
            continue
        try:
            _, pval = stats.wilcoxon(prop, base)
            result = "p<0.05 ✓" if pval < 0.05 else "n.s."
            label  = f"Proposed vs {m.upper()}"
            print(f"{label:<35} {pval:>10.4f} {result:>10}")
        except Exception as e:
            print(f"Could not compute for {m}: {e}")
    print("="*55)


def print_confusion_matrix(summaries, method='proposed'):
    s = summaries.get(method)
    if not s or not s.get('confusion_matrix'):
        print("No confusion matrix available"); return
    cm = np.array(s['confusion_matrix'])
    if cm.shape != (2, 2):
        print(f"Unexpected CM shape {cm.shape}"); return
    tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    print("\n" + "="*52)
    print(f"CONFUSION MATRIX — {METHOD_LABELS.get(method, method)}")
    print("="*52)
    print(f"{'':>28} {'Pred Hallu':>12} {'Pred Non-Hallu':>15}")
    print(f"{'Actual Hallucinated':>28} {tp:>12} {fn:>15}")
    print(f"{'Actual Non-Hallucinated':>28} {fp:>12} {tn:>15}")
    print()
    prec = s.get('precision', tp/(tp+fp) if tp+fp>0 else 0)
    rec  = s.get('recall',    tp/(tp+fn) if tp+fn>0 else 0)
    f1   = 2*prec*rec/(prec+rec) if prec+rec>0 else 0
    acc  = s.get('accuracy',  (tp+tn)/cm.sum())
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  Accuracy  : {acc:.4f}")
    print("="*52)


def print_hardware(summaries):
    import torch, platform
    print("\n" + "="*40)
    print("HARDWARE / ENVIRONMENT")
    print("="*40)
    print(f"  GPU     : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (no GPU)'}")
    print(f"  CUDA    : {torch.version.cuda or 'N/A'}")
    print(f"  PyTorch : {torch.__version__}")
    print(f"  Python  : {platform.python_version()}")
    wt = summaries.get('proposed', {})
    if wt and wt.get('wall_time'):
        print(f"  Training time (proposed, 1 seed): {wt['wall_time']:.2f} h")
    if torch.cuda.is_available():
        mem = torch.cuda.max_memory_allocated() / 1e9
        if mem > 0:
            print(f"  Peak GPU memory : {mem:.1f} GB")
    print("="*40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',    default='halueval')
    parser.add_argument('--output_dir', default='results/')
    args = parser.parse_args()

    data = load_all(args.output_dir, args.dataset)
    summaries = {}
    for m, rlist in data.items():
        if rlist:
            summaries[m] = summarise(rlist)
            logger.info(f"{m}: {len(rlist)} seeds loaded, "
                        f"F1={summaries[m]['f1_mean']:.3f}±{summaries[m]['f1_std']:.3f}")

    if not summaries:
        print(f"\nNo results found in {args.output_dir} for dataset '{args.dataset}'.")
        print("Run: python run_experiment.py --dataset halueval --seed 42")
        return

    print_table6(summaries)
    print_significance(summaries)
    print_confusion_matrix(summaries, method='proposed')
    print_hardware(summaries)

    summary_file = os.path.join(args.output_dir, f"{args.dataset}_summary.json")
    with open(summary_file, 'w') as f:
        clean = {}
        for m, s in summaries.items():
            if s:
                clean[m] = {k: v for k, v in s.items()
                            if isinstance(v, (int, float, list, str, type(None)))}
        json.dump(clean, f, indent=2)
    logger.info(f"\nSummary saved → {summary_file}")


if __name__ == '__main__':
    main()
