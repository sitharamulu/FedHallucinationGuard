import os, sys, json, argparse, random, time, logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (f1_score, roc_auc_score, confusion_matrix,
                              precision_score, recall_score, accuracy_score)
from sklearn.model_selection import train_test_split
import scipy.stats as stats
from copy import deepcopy
import yaml

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class MultiSignalFusion(nn.Module):
    def __init__(self, hidden_dim=768):
        super().__init__()
        self.proj = nn.Linear(3, hidden_dim)
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, z):
        return h + self.gate * self.proj(z)


class FedModel(nn.Module):
    def __init__(self, model_name='bert-base-uncased', dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.fusion   = MultiSignalFusion(768)
        self.drop     = nn.Dropout(dropout)
        self.clf      = nn.Linear(768, 1)

    def forward(self, input_ids, attention_mask, signals):
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state[:, 0]
        h = self.fusion(h, signals)
        return self.clf(self.drop(h)).squeeze(-1)


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        enc = tokenizer(texts, truncation=True, padding='max_length',
                        max_length=max_len, return_tensors='pt')
        self.ids   = enc['input_ids']
        self.mask  = enc['attention_mask']
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.signals = torch.zeros(len(labels), 3)

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        return {'input_ids': self.ids[i], 'attention_mask': self.mask[i],
                'reliability_signals': self.signals[i], 'labels': self.labels[i]}


def load_data(dataset_name, tokenizer, test_size=0.2, seed=42):
    from datasets import load_dataset
    texts, labels = [], []

    if dataset_name == 'halueval':
        ds = load_dataset('pminervini/HaluEval', 'general',
                          trust_remote_code=True)['data']
        for item in ds:
            q = item.get('question', '')
            a_right = item.get('right_answer', '')
            a_hallu = item.get('hallucinated_answer', '')
            texts.append(f"{q} [SEP] {a_right}");  labels.append(0)
            texts.append(f"{q} [SEP] {a_hallu}");  labels.append(1)

    elif dataset_name == 'truthfulqa':
        ds = load_dataset('truthful_qa', 'multiple_choice')['validation']
        for item in ds:
            q = item['question']
            for ans, lbl in zip(item['mc1_targets']['choices'],
                                item['mc1_targets']['labels']):
                texts.append(f"{q} [SEP] {ans}")
                labels.append(1 - lbl)

    elif dataset_name == 'fever':
        ds = load_dataset('fever', 'v1.0')['train']
        for item in ds:
            if item['label'] not in ('SUPPORTS', 'REFUTES'):
                continue
            texts.append(item['claim'])
            labels.append(1 if item['label'] == 'REFUTES' else 0)

    elif dataset_name == 'medhallu':
        try:
            ds = load_dataset('qchen2026/MedHallu')['test']
            for item in ds:
                q = item.get('question', '')
                a = item.get('answer',   '')
                texts.append(f"{q} [SEP] {a}")
                labels.append(1 if item.get('hallucination', 0) else 0)
        except Exception as e:
            logger.error(f"MedHallu load failed: {e}"); sys.exit(1)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"{dataset_name}: {len(texts)} samples, "
                f"hallu rate {np.mean(labels):.2f}")

    tr_t, te_t, tr_l, te_l = train_test_split(
        texts, labels, test_size=test_size, random_state=seed,
        stratify=labels)
    return SimpleDataset(tr_t, tr_l, tokenizer), \
           SimpleDataset(te_t, te_l, tokenizer)


def dirichlet_split(dataset, n_clients, alpha=0.5, min_n=50, seed=42):
    np.random.seed(seed)
    labels = np.array([dataset[i]['labels'].item() for i in range(len(dataset))])
    idx_per_client = [[] for _ in range(n_clients)]
    for c in range(2):
        cls_idx = np.where(labels == c)[0]; np.random.shuffle(cls_idx)
        props = np.random.dirichlet([alpha]*n_clients)
        counts = (props * len(cls_idx)).astype(int)
        counts[-1] += len(cls_idx) - counts.sum()
        ptr = 0
        for i, cnt in enumerate(counts):
            idx_per_client[i].extend(cls_idx[ptr:ptr+cnt].tolist()); ptr += cnt
    all_idx = list(range(len(dataset)))
    for i in range(n_clients):
        if len(idx_per_client[i]) < min_n:
            idx_per_client[i] += random.choices(all_idx, k=min_n-len(idx_per_client[i]))
    return idx_per_client


def evaluate(model, dataset, device, batch_size=64):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    preds, probs, gts = [], [], []
    with torch.no_grad():
        for b in loader:
            ids  = b['input_ids'].to(device)
            mask = b['attention_mask'].to(device)
            sig  = b['reliability_signals'].to(device)
            logits = model(ids, mask, sig)
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p.tolist())
            preds.extend((p > 0.5).astype(int).tolist())
            gts.extend(b['labels'].numpy().tolist())
    preds = np.array(preds); probs = np.array(probs); gts = np.array(gts)
    cm = confusion_matrix(gts, preds)
    return {
        'f1':        f1_score(gts, preds, zero_division=0),
        'auroc':     roc_auc_score(gts, probs) if len(np.unique(gts)) > 1 else 0.0,
        'precision': precision_score(gts, preds, zero_division=0),
        'recall':    recall_score(gts, preds, zero_division=0),
        'accuracy':  accuracy_score(gts, preds),
        'confusion_matrix': cm.tolist(),
    }


class Client:
    def __init__(self, cid, subset, device, config):
        self.cid = cid; self.data = subset
        self.device = device; self.config = config
        self.prev_grad = None

    def train(self, global_sd, epochs, lr, batch_size):
        model = FedModel(self.config['model_name']).to(self.device)
        model.load_state_dict(global_sd)
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        loader = DataLoader(self.data, batch_size=batch_size, shuffle=True)
        total_loss = 0.0

        for _ in range(epochs):
            for b in loader:
                ids  = b['input_ids'].to(self.device)
                mask = b['attention_mask'].to(self.device)
                sig  = b['reliability_signals'].to(self.device)
                lbl  = b['labels'].to(self.device)
                opt.zero_grad()
                loss = crit(model(ids, mask, sig), lbl)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()

        delta = {k: model.state_dict()[k] - global_sd[k] for k in global_sd}

        grads = torch.cat([p.grad.flatten() for p in model.parameters()
                           if p.grad is not None]).detach()
        drift = 0.0
        if self.prev_grad is not None and grads.shape == self.prev_grad.shape:
            sim = nn.functional.cosine_similarity(
                grads.unsqueeze(0), self.prev_grad.unsqueeze(0)).item()
            drift = 1.0 - sim
        self.prev_grad = grads.clone()

        beta = self.config.get('beta', 0.6)
        s_c  = self.data.dataset.signals[
               self.data.indices, 0].mean().item() \
               if hasattr(self.data, 'indices') else 0.5
        u_e  = self.data.dataset.signals[
               self.data.indices, 2].mean().item() \
               if hasattr(self.data, 'indices') else 0.3
        trust = beta * s_c + (1 - beta) * (1 - u_e)

        avg_loss = total_loss / max(len(loader) * epochs, 1)
        return delta, trust, drift, avg_loss


def aggregate(global_model, deltas, trusts, drifts, lam):
    w = np.array(trusts) * np.exp(-lam * np.array(drifts))
    w = w / w.sum() if w.sum() > 1e-8 else np.ones(len(deltas)) / len(deltas)
    sd = global_model.state_dict()
    new_sd = {k: sd[k].clone().float() for k in sd}
    for i, d in enumerate(deltas):
        for k in new_sd:
            if k in d: new_sd[k] += w[i] * d[k].float()
    global_model.load_state_dict(new_sd)


def fed_train(global_model, clients, test_ds, device, config):
    n_rounds   = config['n_rounds']
    M          = config['M']
    epochs     = config['local_epochs']
    lr         = config['lr']
    batch_size = config['batch_size']
    lam        = config.get('lambda', 1.0)
    history    = []
    t0         = time.time()

    for rnd in range(n_rounds):
        selected = random.sample(clients, min(M, len(clients)))
        deltas, trusts, drifts = [], [], []
        global_sd = deepcopy(global_model.state_dict())

        for c in selected:
            d, t, dr, _ = c.train(global_sd, epochs, lr, batch_size)
            deltas.append(d); trusts.append(t); drifts.append(dr)

        aggregate(global_model, deltas, trusts, drifts, lam)

        if (rnd + 1) % 10 == 0 or rnd == n_rounds - 1:
            m = evaluate(global_model, test_ds, device)
            elapsed = (time.time() - t0) / 60
            logger.info(f"Round {rnd+1:3d}/{n_rounds} | "
                        f"F1 {m['f1']:.4f} | AUROC {m['auroc']:.4f} | "
                        f"{elapsed:.1f} min elapsed")
            history.append({'round': rnd+1, 'f1': m['f1'], 'auroc': m['auroc']})

    return history


def fedavg_train(global_model, clients, test_ds, device, config):
    n_rounds = config['n_rounds']
    M        = config['M']
    history  = []
    for rnd in range(n_rounds):
        selected  = random.sample(clients, min(M, len(clients)))
        global_sd = deepcopy(global_model.state_dict())
        deltas = []
        for c in selected:
            d, _, _, _ = c.train(global_sd,
                                  config['local_epochs'], config['lr'],
                                  config['batch_size'])
            deltas.append(d)
        w = 1.0 / len(deltas)
        sd = global_model.state_dict()
        new_sd = {k: sd[k].clone().float() for k in sd}
        for d in deltas:
            for k in new_sd:
                if k in d: new_sd[k] += w * d[k].float()
        global_model.load_state_dict(new_sd)
        if (rnd + 1) % 10 == 0 or rnd == n_rounds - 1:
            m = evaluate(global_model, test_ds, device)
            logger.info(f"[FedAvg] Round {rnd+1}/{n_rounds} F1={m['f1']:.4f}")
            history.append({'round': rnd+1, 'f1': m['f1'], 'auroc': m['auroc']})
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',    default='halueval',
                        choices=['halueval','truthfulqa','fever','medhallu'])
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--method',     default='proposed',
                        choices=['proposed','fedavg','fedadam','fedprox',
                                 'centralised','uncertainty_only'])
    parser.add_argument('--config',     default='configs/default.yaml')
    parser.add_argument('--output_dir', default='results/')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device} | Dataset: {args.dataset} | "
                f"Method: {args.method} | Seed: {args.seed}")

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])

    train_ds, test_ds = load_data(args.dataset, tokenizer, seed=args.seed)

    partitions = dirichlet_split(train_ds, config['n_clients'],
                                 config['dirichlet_alpha'], seed=args.seed)

    t0 = time.time()
    global_model = FedModel(config['model_name']).to(device)

    clients = [Client(i, Subset(train_ds, idx), device, config)
               for i, idx in enumerate(partitions)]

    if args.method == 'proposed':
        history = fed_train(global_model, clients, test_ds, device, config)
    elif args.method == 'fedavg':
        history = fedavg_train(global_model, clients, test_ds, device, config)
    else:
        logger.info(f"Method {args.method}: using FedAvg loop as scaffold — "
                    f"swap in fedprox/fedadam from baselines.py as needed")
        history = fedavg_train(global_model, clients, test_ds, device, config)

    final = evaluate(global_model, test_ds, device)
    wall_time = (time.time() - t0) / 3600

    logger.info(f"\n{'='*50}")
    logger.info(f"FINAL RESULTS — {args.method} on {args.dataset} seed {args.seed}")
    logger.info(f"  F1        : {final['f1']:.4f}")
    logger.info(f"  AUROC     : {final['auroc']:.4f}")
    logger.info(f"  Precision : {final['precision']:.4f}")
    logger.info(f"  Recall    : {final['recall']:.4f}")
    logger.info(f"  Accuracy  : {final['accuracy']:.4f}")
    logger.info(f"  Wall time : {wall_time:.2f} h")
    logger.info(f"  CM        : {final['confusion_matrix']}")
    logger.info(f"{'='*50}")

    out = {
        'method': args.method, 'dataset': args.dataset, 'seed': args.seed,
        'f1': final['f1'], 'auroc': final['auroc'],
        'precision': final['precision'], 'recall': final['recall'],
        'accuracy': final['accuracy'],
        'confusion_matrix': final['confusion_matrix'],
        'history': history, 'wall_time_hours': wall_time,
    }
    fname = f"{args.output_dir}/{args.dataset}_{args.method}_seed{args.seed}.json"
    with open(fname, 'w') as f:
        json.dump(out, f, indent=2)
    logger.info(f"Saved → {fname}")


if __name__ == '__main__':
    main()
