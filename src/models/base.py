"""The interface every model shares."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Context:
    """Everything a model may look at. Row t of F uses only draws before t."""
    Y: np.ndarray
    F: np.ndarray
    warmup: int
    columns: list = field(default_factory=list)   # feature columns in use


class Model:
    """fit() learns from the target draws in idx; score() returns 37 logits.

    Implementations may read ctx.Y only at positions in idx, or, when scoring
    draw t, at positions before t.
    """
    name = ""
    label = ""
    family = ""
    uses_features = False
    seeded = False

    def __init__(self, seed=0, **params):
        self.seed, self.params = seed, {**self.defaults(), **params}

    @staticmethod
    def defaults():
        return {}

    @staticmethod
    def space(trial):
        """Optuna search space; an empty dict means nothing to tune."""
        return {}

    def fit(self, ctx, idx):
        raise NotImplementedError

    def score(self, ctx, t):
        raise NotImplementedError
