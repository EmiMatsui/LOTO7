"""Per-draw and summary metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def matches(picks, Y):
    return np.take_along_axis(np.asarray(Y), np.asarray(picks) - 1, axis=1).sum(1).astype(int)


def brier(prob, Y):
    return ((prob - Y) ** 2).mean(1)


def log_loss(prob, Y):
    p = np.clip(prob, EPS, 1 - EPS)
    return -(Y * np.log(p) + (1 - Y) * np.log(1 - p)).mean(1)


def calibration_error(prob, Y, bins=10):
    """Expected calibration error over equal-count bins."""
    order = np.argsort(prob.ravel(), kind="stable")
    p, y = prob.ravel()[order], Y.ravel()[order]
    if np.ptp(p) < 1e-9:      # one distinct value: one bin
        return float(abs(p.mean() - y.mean()))
    return float(sum(len(a) / len(p) * abs(a.mean() - b.mean())
                     for a, b in zip(np.array_split(p, bins), np.array_split(y, bins))))


def summarise(picks, logits, prob, Y):
    m = matches(picks, Y)
    scores = np.round(logits, 9)
    out = {
        "draws": len(m),
        "mean_matches": m.mean(),
        "precision_at_7": m.mean() / 7,
        "recall_at_7": m.mean() / 7,
        "jaccard": (m / (14 - m)).mean(),
        "brier": brier(prob, Y).mean(),
        "log_loss": log_loss(prob, Y).mean(),
        "auroc": np.mean([roc_auc_score(y, s) for y, s in zip(Y, scores)]),
        "pr_auc": np.mean([average_precision_score(y, s) for y, s in zip(Y, scores)]),
        "calibration_error": calibration_error(prob, Y),
        "pct_3_plus": (m >= 3).mean() * 100,
        "pct_4_plus": (m >= 4).mean() * 100,
        "pct_5_plus": (m >= 5).mean() * 100,
        "pct_exact_7": (m == 7).mean() * 100,
    }
    out.update({f"draws_with_{k}": int((m == k).sum()) for k in range(8)})
    return {k: v if isinstance(v, int) else float(v) for k, v in out.items()}
