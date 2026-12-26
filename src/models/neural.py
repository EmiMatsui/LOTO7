"""Small PyTorch models. Experimental: a few hundred draws is very little data."""
import copy

import numpy as np
import torch
from scipy.special import logit
from torch import nn

from src.config import BASE_RATE, N_NUMBERS
from src.models.base import Model
from src.models.tabular import Tabular, usable

BIAS = float(logit(BASE_RATE))


def train(net, X, y, seed, weight_decay, batch, lr=3e-3, epochs=40, patience=5):
    """Adam with early stopping on the last 15% of rows, which are the newest."""
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)
    cut = int(len(X) * 0.85)
    X, y = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def held_out():
        net.eval()
        with torch.no_grad():
            return float(loss_fn(net(X[cut:]), y[cut:]))

    best, state, waited = held_out(), copy.deepcopy(net.state_dict()), 0
    for _ in range(epochs):
        net.train()
        for rows in torch.randperm(cut, generator=generator).split(batch):
            optimiser.zero_grad()
            loss_fn(net(X[rows]), y[rows]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        loss = held_out()
        if loss < best - 1e-6:
            best, state, waited = loss, copy.deepcopy(net.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net


def small_head(inputs, outputs):
    """Output layer that starts out close to predicting 7/37 for everything."""
    head = nn.Linear(inputs, outputs)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.constant_(head.bias, BIAS)
    return head


class MLPNet(nn.Module):
    def __init__(self, inputs, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 small_head(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLP(Tabular):
    name, label, family = "mlp", "Multilayer perceptron", "Neural (experimental)"

    @staticmethod
    def defaults():
        return {"hidden": 16, "dropout": 0.3, "weight_decay": 0.01}

    @staticmethod
    def space(trial):
        return {"hidden": trial.suggest_categorical("hidden", [8, 16, 32]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.6),
                "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1, log=True)}

    def fit(self, ctx, idx):
        X, y = self.rows(ctx, np.sort(usable(ctx, idx)))
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        torch.manual_seed(self.seed)
        net = MLPNet(X.shape[1], self.params["hidden"], self.params["dropout"])
        self.net = train(net, (X - self.mean) / self.std, y, self.seed,
                         self.params["weight_decay"], batch=512)
        return self

    def score_rows(self, X):
        with torch.no_grad():
            return self.net(torch.as_tensor((X - self.mean) / self.std)).double().numpy()


class SequenceNet(nn.Module):
    def __init__(self, kind, hidden, dropout, length):
        super().__init__()
        self.kind = kind
        self.embed = nn.Linear(N_NUMBERS, hidden)
        if kind == "transformer":
            self.position = nn.Parameter(torch.zeros(1, length, hidden))
            self.body = nn.TransformerEncoderLayer(hidden, 2, hidden * 2, dropout,
                                                   batch_first=True)
        else:
            self.body = {"lstm": nn.LSTM, "gru": nn.GRU}[kind](hidden, hidden,
                                                               batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = small_head(hidden, N_NUMBERS)

    def forward(self, x):
        h = self.drop(self.embed(x))
        if self.kind == "transformer":
            h = self.body(h + self.position).mean(1)
        else:
            h = self.body(h)[0][:, -1]
        return self.head(self.drop(h))


class Sequence(Model):
    """Reads the last `length` draws as binary vectors and scores all 37 numbers."""
    family = "Neural (experimental)"
    seeded = True

    @staticmethod
    def defaults():
        return {"hidden": 16, "dropout": 0.3, "weight_decay": 0.01, "length": 10}

    @staticmethod
    def space(trial):
        return {"hidden": trial.suggest_categorical("hidden", [8, 16, 32]),
                "dropout": trial.suggest_float("dropout", 0.1, 0.6),
                "weight_decay": trial.suggest_float("weight_decay", 1e-3, 1, log=True),
                "length": trial.suggest_categorical("length", [5, 10, 20])}

    def window(self, ctx, t):
        return ctx.Y[t - self.params["length"]:t].astype(np.float32)

    def fit(self, ctx, idx):
        idx = np.sort(usable(ctx, idx))
        X = np.stack([self.window(ctx, t) for t in idx])
        torch.manual_seed(self.seed)
        net = SequenceNet(self.name, self.params["hidden"], self.params["dropout"],
                          self.params["length"])
        self.net = train(net, X, ctx.Y[idx], self.seed, self.params["weight_decay"], batch=32)
        return self

    def score_window(self, window):
        with torch.no_grad():
            return self.net(torch.as_tensor(window[None])).double().numpy()[0]

    def score(self, ctx, t):
        return self.score_window(self.window(ctx, t))


class LSTM(Sequence):
    name, label = "lstm", "LSTM"


class GRU(Sequence):
    name, label = "gru", "GRU"


class Transformer(Sequence):
    name, label = "transformer", "Transformer"
