"""Expanding-window walk-forward prediction."""
import time

import numpy as np

from src.config import N_NUMBERS
from src.models.registry import MODELS


def walk_forward(name, params, ctx, targets, seed, refit_every=1):
    """Predict each target draw from a model trained only on earlier draws."""
    logits = np.zeros((len(targets), N_NUMBERS))
    fit_time = score_time = 0.0
    fits, model = 0, None
    for row, t in enumerate(targets):
        if row % refit_every == 0:
            start = time.perf_counter()
            model = MODELS[name](seed=seed, **params).fit(ctx, np.arange(t))
            fit_time += time.perf_counter() - start
            fits += 1
        start = time.perf_counter()
        logits[row] = model.score(ctx, t)
        score_time += time.perf_counter() - start
    return {"logits": logits, "seconds_per_fit": fit_time / fits,
            "seconds_per_prediction": score_time / len(targets)}


def fit_once(name, params, ctx, train_end, targets, seed):
    """One fit on draws before train_end; used for tuning and ablation."""
    model = MODELS[name](seed=seed, **params).fit(ctx, np.arange(train_end))
    return model, np.array([model.score(ctx, t) for t in targets])
