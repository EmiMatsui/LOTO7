"""Baselines and the Markov model."""
import numpy as np

from src.config import BASE_RATE, N_NUMBERS
from src.evaluation.probability import to_logit
from src.models.base import Model


class Uniform(Model):
    name, label, family = "uniform_random", "Uniform random", "Baseline"

    def fit(self, ctx, idx):
        return self

    def score(self, ctx, t):
        return np.zeros(N_NUMBERS)   # all tied, so the pick is random


class Frequency(Model):
    name, label, family = "historical_frequency", "Historical frequency", "Baseline"

    def fit(self, ctx, idx):
        self.rate = (ctx.Y[idx].sum(0) + BASE_RATE) / (len(idx) + 1)
        return self

    def score(self, ctx, t):
        return to_logit(self.rate)


class RecencyFrequency(Model):
    name, label, family = "recency_frequency", "Recency-weighted frequency", "Baseline"

    @staticmethod
    def defaults():
        return {"halflife": 50.0}

    @staticmethod
    def space(trial):
        return {"halflife": trial.suggest_float("halflife", 5, 400, log=True)}

    def fit(self, ctx, idx):
        idx = np.asarray(idx)
        weight = 0.5 ** ((idx.max() - idx) / self.params["halflife"])
        self.rate = (weight @ ctx.Y[idx] + BASE_RATE) / (weight.sum() + 1)
        return self

    def score(self, ctx, t):
        return to_logit(self.rate)


class BayesianFrequency(Model):
    """Posterior mean under a Beta prior centred on 7/37.

    The prior shrinks every number equally, so the ranking is that of the plain
    frequency model; only the probabilities differ.
    """
    name, label, family = "bayesian_frequency", "Bayesian frequency", "Baseline"

    @staticmethod
    def defaults():
        return {"prior_draws": 500.0}

    @staticmethod
    def space(trial):
        return {"prior_draws": trial.suggest_float("prior_draws", 10, 20000, log=True)}

    def fit(self, ctx, idx):
        k = self.params["prior_draws"]
        self.rate = (ctx.Y[idx].sum(0) + k * BASE_RATE) / (len(idx) + k)
        return self

    def score(self, ctx, t):
        return to_logit(self.rate)


class Markov(Model):
    """First-order: how often i followed each number of the previous draw."""
    name, label, family = "markov", "Markov", "Statistical"

    @staticmethod
    def defaults():
        return {"smoothing": 100.0}

    @staticmethod
    def space(trial):
        return {"smoothing": trial.suggest_float("smoothing", 5, 5000, log=True)}

    def fit(self, ctx, idx):
        idx = np.asarray(idx)
        idx = idx[idx > 0]
        before, after = ctx.Y[idx - 1].astype(float), ctx.Y[idx].astype(float)
        k = self.params["smoothing"]
        self.transition = ((before.T @ after + k * BASE_RATE)
                           / (before.sum(0)[:, None] + k))
        return self

    def score(self, ctx, t):
        return to_logit(self.transition[ctx.Y[t - 1] == 1].mean(0))
