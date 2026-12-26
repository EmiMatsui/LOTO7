"""Five ways to combine model scores. Fitted on validation predictions only."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from src.evaluation.metrics import log_loss
from src.evaluation.probability import project, to_logit


def _stack_inputs(logits, members):
    return np.stack([logits[m] - logits[m].mean(1, keepdims=True) for m in members], -1)


def _performance_weights(probs, Y):
    names = list(probs)
    P = np.stack([probs[n] for n in names])

    def loss(w):
        return log_loss(np.tensordot(w, P, 1), Y).mean() * 1000

    start = np.full(len(names), 1 / len(names))
    fit = minimize(loss, start, method="SLSQP", bounds=[(0, 1)] * len(names),
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(fit.x if fit.success else start, 0, None)
    w[w < 1e-6] = 0
    return dict(zip(names, (w / w.sum()).tolist()))


def _diverse_members(probs, Y, penalty, low, high):
    """Greedy selection: log loss plus a penalty for correlated predictions."""
    signal = {n: (p - p.mean(1, keepdims=True)).ravel() for n, p in probs.items()}
    left = list(probs)
    chosen = [min(left, key=lambda n: log_loss(probs[n], Y).mean())]
    left.remove(chosen[0])

    def corr(a, b):
        sa, sb = signal[a], signal[b]
        scale = np.sqrt((sa @ sa) * (sb @ sb))
        return float(sa @ sb / scale) if scale > 0 else 0.0

    def cost(members):
        mean = np.mean([probs[m] for m in members], axis=0)
        pairs = [corr(a, b) for i, a in enumerate(members) for b in members[:i]]
        return log_loss(mean, Y).mean() + penalty * (np.mean(pairs) if pairs else 1.0)

    while left and len(chosen) < high:
        best = min(left, key=lambda n: cost(chosen + [n]))
        if len(chosen) >= low and cost(chosen + [best]) >= cost(chosen):
            break
        chosen.append(best)
        left.remove(best)
    return chosen


def fit_ensembles(logits, Y, cfg):
    """Learn ensemble settings from out-of-fold validation logits."""
    probs = {n: project(s) for n, s in logits.items()}
    members = [n for n in logits if n != "uniform_random"]
    X = _stack_inputs(logits, members)
    scale = np.maximum(X.reshape(-1, len(members)).std(0), 1e-9)
    meta = LogisticRegression(C=cfg["stacking_C"], max_iter=1000)
    meta.fit(X.reshape(-1, len(members)) / scale, Y.ravel())
    return {
        "equal_weight": {"weights": {m: 1 / len(members) for m in members}},
        "performance_weighted": {"weights": _performance_weights(probs, Y)},
        "rank_aggregation": {"members": members, "k": cfg["rrf_k"]},
        "stacking": {"coefficients": dict(zip(members, (meta.coef_[0] / scale).tolist()))},
        "diversity_aware": {"weights": (lambda c: {m: 1 / len(c) for m in c})(
            _diverse_members({m: probs[m] for m in members}, Y, cfg["diversity_penalty"],
                             cfg["diversity_min"], cfg["diversity_max"]))},
    }


def apply_ensembles(settings, logits):
    """Return ensemble logits (n, 37) for each method."""
    out = {}
    for name, s in settings.items():
        if "weights" in s:
            out[name] = to_logit(sum(w * project(logits[m]) for m, w in s["weights"].items()))
        elif "coefficients" in s:
            out[name] = sum(c * (logits[m] - logits[m].mean(1, keepdims=True))
                            for m, c in s["coefficients"].items())
        else:   # reciprocal rank fusion, scaled to a modest spread of log-odds
            ranks = [rankdata(-np.round(logits[m], 9), axis=1) for m in s["members"]]
            fused = sum(1 / (s["k"] + r) for r in ranks)
            fused = fused - fused.mean(1, keepdims=True)
            out[name] = 0.1 * fused / np.maximum(fused.std(1, keepdims=True), 1e-12)
    return out
