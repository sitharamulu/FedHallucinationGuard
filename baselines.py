import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import AutoModel
from copy import deepcopy
import numpy as np
import logging
from train_federated import (
    FedHallucinationGuardModel, FedClient, evaluate,
    federated_train, dirichlet_partition, set_seed
)

logger = logging.getLogger(__name__)


class FedAvgServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def aggregate(self, client_deltas, client_sizes):
        total = sum(client_sizes)
        weights = [s / total for s in client_sizes]
        global_state = self.global_model.state_dict()
        new_state = deepcopy(global_state)
        for key in new_state:
            new_state[key] = global_state[key].clone().float()
            for i, delta in enumerate(client_deltas):
                if key in delta:
                    new_state[key] += weights[i] * delta[key].float()
        self.global_model.load_state_dict(new_state)


class FedAvgClient:
    def __init__(self, client_id, dataset, model, device, config):
        self.client_id = client_id
        self.dataset = dataset
        self.device = device
        self.config = config
        self.model = deepcopy(model).to(device)

    def local_train(self, global_state_dict, epochs=2, lr=2e-5, batch_size=16):
        self.model.load_state_dict(global_state_dict)
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)
        total_loss = 0.0

        for _ in range(epochs):
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                signals = torch.zeros(input_ids.size(0), 3).to(self.device)
                labels = batch['labels'].to(self.device)
                optimizer.zero_grad()
                logits = self.model(input_ids, attention_mask, signals)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        delta = {}
        for key in global_state_dict:
            delta[key] = self.model.state_dict()[key] - global_state_dict[key]

        return delta, len(self.dataset), total_loss / max(len(loader) * epochs, 1)


class FedProxClient(FedAvgClient):
    def __init__(self, client_id, dataset, model, device, config, mu=0.01):
        super().__init__(client_id, dataset, model, device, config)
        self.mu = mu

    def local_train(self, global_state_dict, epochs=2, lr=2e-5, batch_size=16):
        self.model.load_state_dict(global_state_dict)
        global_params = {k: v.clone().to(self.device) for k, v in global_state_dict.items()}
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        loader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)
        total_loss = 0.0

        for _ in range(epochs):
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                signals = torch.zeros(input_ids.size(0), 3).to(self.device)
                labels = batch['labels'].to(self.device)
                optimizer.zero_grad()
                logits = self.model(input_ids, attention_mask, signals)
                loss = criterion(logits, labels)
                prox = sum(
                    ((p - global_params[n]) ** 2).sum()
                    for n, p in self.model.named_parameters()
                    if n in global_params
                )
                loss = loss + (self.mu / 2) * prox
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        delta = {}
        for key in global_state_dict:
            delta[key] = self.model.state_dict()[key] - global_state_dict[key]
        return delta, len(self.dataset), total_loss / max(len(loader) * epochs, 1)


class FedAdamServer:
    def __init__(self, global_model, server_lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.global_model = global_model
        self.server_lr = server_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {k: torch.zeros_like(v) for k, v in global_model.state_dict().items()}
        self.v = {k: torch.zeros_like(v) for k, v in global_model.state_dict().items()}
        self.t = 0

    def aggregate(self, client_deltas, client_sizes):
        self.t += 1
        total = sum(client_sizes)
        weights = [s / total for s in client_sizes]

        pseudo_grad = {}
        for key in self.global_model.state_dict():
            pseudo_grad[key] = sum(
                w * d[key].float() for w, d in zip(weights, client_deltas) if key in d
            )

        state = self.global_model.state_dict()
        new_state = {}
        for key in state:
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * pseudo_grad[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * pseudo_grad[key] ** 2
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            new_state[key] = state[key] + self.server_lr * m_hat / (v_hat.sqrt() + self.eps)
        self.global_model.load_state_dict(new_state)


class UncertaintyOnlyModel(nn.Module):
    def __init__(self, model_name='bert-base-uncased', hidden_dim=768, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim + 1, 1)

    def forward(self, input_ids, attention_mask, reliability_signals):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = outputs.last_hidden_state[:, 0, :]
        h = self.dropout(h)
        u_ent = reliability_signals[:, 2:3]
        h = torch.cat([h, u_ent], dim=-1)
        return self.classifier(h).squeeze(-1)


def train_centralised(model, train_dataset, test_dataset, device, config, seed=42):
    set_seed(seed)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get('lr', 2e-5))
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 16), shuffle=True)

    n_epochs = config.get('centralised_epochs', 10)
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            signals = batch['reliability_signals'].to(device)
            labels = batch['labels'].to(device)
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, signals)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        logger.info(f"Centralised Epoch {epoch+1}/{n_epochs} Loss: {epoch_loss/len(loader):.4f}")

    return evaluate(model, test_dataset, device)
