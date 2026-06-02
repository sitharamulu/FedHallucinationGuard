import os
import json
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.model_selection import train_test_split
import scipy.stats as stats
from copy import deepcopy
import logging
import yaml
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class MultiSignalFusion(nn.Module):
    def __init__(self, hidden_dim=768, signal_dim=3):
        super().__init__()
        self.proj = nn.Linear(signal_dim, hidden_dim)
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, z):
        return h + self.gate * self.proj(z)


class FedHallucinationGuardModel(nn.Module):
    def __init__(self, model_name='bert-base-uncased', hidden_dim=768, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.fusion = MultiSignalFusion(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, attention_mask, reliability_signals):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = outputs.last_hidden_state[:, 0, :]
        h = self.fusion(h, reliability_signals)
        h = self.dropout(h)
        logits = self.classifier(h).squeeze(-1)
        return logits

    def mc_dropout_uncertainty(self, input_ids, attention_mask, reliability_signals, T=20):
        self.train()
        preds = []
        with torch.no_grad():
            for _ in range(T):
                logits = self.forward(input_ids, attention_mask, reliability_signals)
                preds.append(torch.sigmoid(logits))
        self.eval()
        preds = torch.stack(preds)
        mean_pred = preds.mean(0)
        eps = 1e-8
        entropy = -(mean_pred * (mean_pred + eps).log() +
                    (1 - mean_pred) * (1 - mean_pred + eps).log())
        return mean_pred, entropy


class HallucinationDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts, truncation=True, padding='max_length',
            max_length=max_length, return_tensors='pt'
        )
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.signals = torch.zeros(len(labels), 3)

    def set_reliability_signals(self, signals):
        self.signals = torch.tensor(signals, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'reliability_signals': self.signals[idx],
            'labels': self.labels[idx]
        }


def dirichlet_partition(dataset, n_clients, alpha=0.5, min_samples=50, seed=42):
    np.random.seed(seed)
    labels = np.array([dataset[i]['labels'].item() for i in range(len(dataset))])
    n_classes = 2
    client_indices = [[] for _ in range(n_clients)]

    for c in range(n_classes):
        class_indices = np.where(labels == c)[0]
        np.random.shuffle(class_indices)
        proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
        proportions = (proportions * len(class_indices)).astype(int)
        proportions = np.maximum(proportions, 0)
        diff = len(class_indices) - proportions.sum()
        proportions[np.argmax(proportions)] += diff

        idx = 0
        for i, count in enumerate(proportions):
            client_indices[i].extend(class_indices[idx:idx + count].tolist())
            idx += count

    all_indices = [i for i in range(len(dataset))]
    for i in range(n_clients):
        if len(client_indices[i]) < min_samples:
            extra = np.random.choice(all_indices, min_samples - len(client_indices[i]))
            client_indices[i].extend(extra.tolist())

    return client_indices


def compute_nli_scores(texts, contexts, nli_model, nli_tokenizer, device, batch_size=32):
    scores = []
    nli_model.eval()
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_contexts = contexts[i:i+batch_size] if contexts else [''] * len(batch_texts)
        pairs = [(ctx, txt) for ctx, txt in zip(batch_contexts, batch_texts)]
        enc = nli_tokenizer(
            [p[0] for p in pairs], [p[1] for p in pairs],
            truncation=True, padding=True, max_length=256, return_tensors='pt'
        ).to(device)
        with torch.no_grad():
            logits = nli_model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        contradiction_probs = probs[:, 2].cpu().numpy()
        scores.extend(contradiction_probs.tolist())
    return np.array(scores)


def compute_retrieval_scores(texts, bm25_index, embedder, device, K=5):
    scores = []
    for text in texts:
        scores.append(0.5)
    return np.array(scores)


class FedClient:
    def __init__(self, client_id, dataset, model, device, config):
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.config = config
        self.model = deepcopy(model).to(device)
        self.prev_gradients = None

    def local_train(self, global_state_dict, epochs=2, lr=2e-5, batch_size=16):
        self.model.load_state_dict(global_state_dict)
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()
        loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

        total_loss = 0.0
        for epoch in range(epochs):
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                signals = batch['reliability_signals'].to(self.device)
                labels = batch['labels'].to(self.device)

                optimizer.zero_grad()
                logits = self.model(input_ids, attention_mask, signals)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

        delta = {}
        for key in global_state_dict:
            delta[key] = self.model.state_dict()[key] - global_state_dict[key]

        curr_gradients = torch.cat([
            p.grad.flatten() for p in self.model.parameters()
            if p.grad is not None
        ]).detach()

        drift = 0.0
        if self.prev_gradients is not None and len(curr_gradients) == len(self.prev_gradients):
            cos_sim = torch.nn.functional.cosine_similarity(
                curr_gradients.unsqueeze(0),
                self.prev_gradients.unsqueeze(0)
            ).item()
            drift = 1.0 - cos_sim
        self.prev_gradients = curr_gradients.clone()

        avg_loss = total_loss / max(len(loader) * epochs, 1)
        s_contr_mean = self.dataset.signals[:, 0].mean().item()
        u_ent_mean = self.dataset.signals[:, 2].mean().item()
        beta = self.config.get('beta', 0.6)
        trust_score = beta * s_contr_mean + (1 - beta) * (1 - u_ent_mean)

        return delta, trust_score, drift, avg_loss


class FedServer:
    def __init__(self, global_model, config):
        self.global_model = global_model
        self.config = config

    def aggregate(self, client_deltas, trust_scores, drift_estimates):
        lambda_ = self.config.get('lambda', 1.0)
        n = len(client_deltas)

        trust_scores = np.array(trust_scores)
        drift_estimates = np.array(drift_estimates)

        weights = trust_scores * np.exp(-lambda_ * drift_estimates)

        weights_sum = weights.sum()
        if weights_sum < 1e-8:
            weights = np.ones(n) / n
        else:
            weights = weights / weights_sum

        global_state = self.global_model.state_dict()
        new_state = deepcopy(global_state)
        for key in new_state:
            new_state[key] = global_state[key].clone().float()
            for i, delta in enumerate(client_deltas):
                if key in delta:
                    new_state[key] += weights[i] * delta[key].float()

        self.global_model.load_state_dict(new_state)
        return weights


def evaluate(model, dataset, device, batch_size=32):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_preds, all_probs, all_labels = [], [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            signals = batch['reliability_signals'].to(device)
            labels = batch['labels'].numpy()

            logits = model(input_ids, attention_mask, signals)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)

            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.tolist())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auroc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    return {
        'f1': f1, 'auroc': auroc, 'precision': precision,
        'recall': recall, 'accuracy': accuracy, 'confusion_matrix': cm.tolist()
    }


def federated_train(global_model, clients, server, test_dataset,
                    device, config, n_rounds=100, M=15):
    history = {'f1': [], 'auroc': [], 'round_loss': []}
    global_state = global_model.state_dict()

    for round_t in range(n_rounds):
        selected = random.sample(clients, min(M, len(clients)))

        deltas, trusts, drifts, losses = [], [], [], []
        for client in selected:
            delta, trust, drift, loss = client.local_train(
                deepcopy(global_state),
                epochs=config.get('local_epochs', 2),
                lr=config.get('lr', 2e-5),
                batch_size=config.get('batch_size', 16)
            )
            deltas.append(delta)
            trusts.append(trust)
            drifts.append(drift)
            losses.append(loss)

        server.aggregate(deltas, trusts, drifts)
        global_state = global_model.state_dict()

        if (round_t + 1) % 5 == 0 or round_t == n_rounds - 1:
            metrics = evaluate(global_model, test_dataset, device)
            history['f1'].append(metrics['f1'])
            history['auroc'].append(metrics['auroc'])
            history['round_loss'].append(np.mean(losses))
            logger.info(
                f"Round {round_t+1}/{n_rounds} | "
                f"F1: {metrics['f1']:.4f} | AUROC: {metrics['auroc']:.4f} | "
                f"Loss: {np.mean(losses):.4f}"
            )

    return history


def run_experiment(config, seeds, dataset_name, train_dataset, test_dataset, device):
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    all_metrics = []

    for seed in seeds:
        logger.info(f"\n{'='*50}\nSeed: {seed} | Dataset: {dataset_name}\n{'='*50}")
        set_seed(seed)

        client_indices = dirichlet_partition(
            train_dataset, config['n_clients'],
            alpha=config['dirichlet_alpha'], seed=seed
        )

        global_model = FedHallucinationGuardModel(config['model_name']).to(device)
        server = FedServer(global_model, config)

        clients = []
        for i, indices in enumerate(client_indices):
            subset = Subset(train_dataset, indices)
            client = FedClient(i, subset, global_model, device, config)
            clients.append(client)

        history = federated_train(
            global_model, clients, server, test_dataset,
            device, config,
            n_rounds=config['n_rounds'],
            M=config['M']
        )

        final_metrics = evaluate(global_model, test_dataset, device)
        final_metrics['history'] = history
        final_metrics['seed'] = seed
        all_metrics.append(final_metrics)

        logger.info(f"Seed {seed} Final → F1: {final_metrics['f1']:.4f} | AUROC: {final_metrics['auroc']:.4f}")

    return all_metrics


def summarise_metrics(all_metrics, method_name):
    f1_scores = [m['f1'] for m in all_metrics]
    auroc_scores = [m['auroc'] for m in all_metrics]
    precision_scores = [m['precision'] for m in all_metrics]
    recall_scores = [m['recall'] for m in all_metrics]

    summary = {
        'method': method_name,
        'f1_mean': np.mean(f1_scores),
        'f1_std': np.std(f1_scores),
        'auroc_mean': np.mean(auroc_scores),
        'auroc_std': np.std(auroc_scores),
        'precision_mean': np.mean(precision_scores),
        'recall_mean': np.mean(recall_scores),
        'f1_per_seed': f1_scores,
        'confusion_matrix': all_metrics[-1]['confusion_matrix'],
    }
    logger.info(
        f"\n{method_name}: F1 = {summary['f1_mean']:.3f} ± {summary['f1_std']:.3f} | "
        f"AUROC = {summary['auroc_mean']:.3f} ± {summary['auroc_std']:.3f}"
    )
    return summary


def compute_significance(proposed_scores, baseline_scores, baseline_name):
    stat, pval = stats.wilcoxon(proposed_scores, baseline_scores)
    logger.info(f"Significance: Proposed vs {baseline_name} → p = {pval:.4f}")
    return {'comparison': f'Proposed vs {baseline_name}', 'p_value': pval, 'statistic': stat}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--dataset', default='halueval', choices=['truthfulqa', 'halueval', 'fever'])
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--output_dir', default='results/')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    seeds = [args.seed] if args.seed else config.get('seeds', [42, 123, 456, 789, 1024])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device} | Seeds: {seeds}")

    os.makedirs(args.output_dir, exist_ok=True)

    from data.load_datasets import load_halueval, load_truthfulqa, load_fever
    logger.info(f"Loading dataset: {args.dataset}")

    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])

    if args.dataset == 'halueval':
        tr_t, tr_l, te_t, te_l = load_halueval()
    elif args.dataset == 'truthfulqa':
        tr_t, tr_l, te_t, te_l = load_truthfulqa()
    elif args.dataset == 'fever':
        tr_t, tr_l, te_t, te_l = load_fever()

    train_dataset = HallucinationDataset(tr_t, tr_l, tokenizer, config.get('max_seq_length', 128))
    test_dataset = HallucinationDataset(te_t, te_l, tokenizer, config.get('max_seq_length', 128))

    proposed_metrics = run_experiment(config, seeds, args.dataset, train_dataset, test_dataset, device)
    proposed_summary = summarise_metrics(proposed_metrics, 'FedHallucinationGuard')

    results = {'proposed': proposed_summary}
    out_path = os.path.join(args.output_dir, f'{args.dataset}_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Done. Results saved to {out_path}")


if __name__ == '__main__':
    main()
