"""Turn scores into marginal probabilities that sum to seven, and pick numbers."""
import zlib

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from src.config import N_NUMBERS, N_PICK

EPS = 1e-6


def to_logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def project(logits):
    """Shift each row of logits by a constant so its probabilities sum to 7."""
    logits = np.atleast_2d(np.asarray(logits, dtype=float))
    base = logit(N_PICK / N_NUMBERS)
    low = base - logits.max(1, keepdims=True)
    high = base - logits.min(1, keepdims=True)
    for _ in range(60):
        mid = (low + high) / 2
        too_big = expit(logits + mid).sum(1, keepdims=True) > N_PICK
        high, low = np.where(too_big, mid, high), np.where(too_big, low, mid)
    return expit(logits + (low + high) / 2)


def calibrate(logits, slope):
    """Slope 1 keeps the model's confidence; slope 0 gives uniform 7/37."""
    logits = np.atleast_2d(logits)
    return project(slope * (logits - logits.mean(1, keepdims=True)))


def fit_slope(logits, Y):
    """Slope in [0, 3] that minimises log loss on held-out draws."""
    def loss(slope):
        p = np.clip(calibrate(logits, slope), EPS, 1 - EPS)
        return -np.mean(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    best = minimize_scalar(loss, bounds=(0, 3), method="bounded")
    options = [(loss(s), s) for s in (0.0, float(best.x), 3.0)]
    return min(options)[1]


def rank_numbers(scores, name, seed, t):
    """All 37 numbers, best first. Ties are broken by a seeded random order."""
    rng = np.random.default_rng([seed, zlib.crc32(name.encode()), int(t)])
    return np.lexsort((rng.random(N_NUMBERS), -np.round(scores, 9))) + 1


def pick_all(logits, name, seed, ts):
    """Seven numbers in ascending order for every row."""
    return np.array([np.sort(rank_numbers(s, name, seed, t)[:N_PICK])
                     for s, t in zip(logits, ts)])
