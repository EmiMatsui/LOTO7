"""Why models score numbers as they do. Describes models, not lottery causes."""
import numpy as np

from src.evaluation.metrics import log_loss
from src.evaluation.probability import project, to_logit
from src.features.build import FEATURES, GROUP_OF

TREES = ("random_forest", "extra_trees", "xgboost", "lightgbm")


def contributions(model, X):
    """Per-row, per-feature contributions: SHAP for trees, coefficients for logistic."""
    if model.name in TREES:
        import shap
        values = shap.TreeExplainer(model.estimator).shap_values(X, check_additivity=False)
        if isinstance(values, list):
            values = values[1]
        return values[..., 1] if values.ndim == 3 else values
    if model.name == "logistic_regression":
        scaler, linear = model.estimator[0], model.estimator[1]
        return scaler.transform(X) * linear.coef_[0]
    return None


def model_importance(model, ctx, t):
    """SHAP or coefficient importance across the 37 numbers of draw t."""
    values = contributions(model, ctx.F[t][:, model.columns])
    if values is None:
        return []
    if model.name == "logistic_regression":
        method, size = "standardised coefficient", model.estimator[1].coef_[0]
    else:
        method, size = "mean |SHAP|, next draw", np.abs(values).mean(0)
    return [_row(model.name, FEATURES[c], method, s) for c, s in zip(model.columns, size)]


def permutation_importance(model, ctx, targets, seed, repeats=5):
    """Increase in held-out log loss when an input is shuffled."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    Y, rows = ctx.Y[targets], []

    def loss(logits):
        return log_loss(project(logits), Y).mean()

    if model.uses_features:
        X = ctx.F[targets][:, :, model.columns]
        flat = X.reshape(-1, X.shape[-1])
        base = loss(model.score_rows(flat).reshape(len(targets), -1))
        for j, column in enumerate(model.columns):
            change = []
            for _ in range(repeats):
                shuffled = flat.copy()
                shuffled[:, j] = rng.permutation(shuffled[:, j])
                change.append(loss(model.score_rows(shuffled).reshape(len(targets), -1)) - base)
            rows.append(_row(model.name, FEATURES[column], "permutation, validation log loss",
                             np.mean(change)))
    elif hasattr(model, "window"):
        windows = np.stack([model.window(ctx, t) for t in targets])
        base = loss(np.array([model.score_window(w) for w in windows]))
        for lag in range(1, windows.shape[1] + 1):
            change = []
            for _ in range(repeats):
                shuffled = windows.copy()
                shuffled[:, -lag] = windows[rng.permutation(len(windows)), -lag]
                change.append(loss(np.array([model.score_window(w) for w in shuffled])) - base)
            rows.append({**_row(model.name, f"draw_{lag}_back", "permutation, validation log loss",
                                np.mean(change)), "group": "sequence"})
    return rows


def _row(model, feature, method, value):
    return {"model": model, "feature": feature, "group": GROUP_OF.get(feature, ""),
            "method": method, "importance": float(value)}


def explain_picks(model, ctx, T, picks, logits, slope_is_zero):
    """One sentence per selected number."""
    ranks = np.argsort(np.argsort(-logits, kind="stable")) + 1
    count = ctx.Y[:T].sum(0)
    out = []
    X = ctx.F[T][:, model.columns] if model.uses_features else None
    values = contributions(model, X) if model.uses_features else None
    for number in picks:
        i = number - 1
        if model.name == "uniform_random":
            out.append("Drawn at random.")
        elif model.name in ("historical_frequency", "bayesian_frequency"):
            out.append(f"Drawn {count[i]} times in {T} draws, against {T * 7 / 37:.0f} expected.")
        elif model.name == "recency_frequency":
            out.append(f"Weighted rate {model.rate[i]:.3f} against 0.189 expected; "
                       f"drawn {int(ctx.Y[T - 20:T, i].sum())} times in the last 20 draws.")
        elif model.name == "markov":
            before = np.flatnonzero(ctx.Y[T - 1])
            top = before[np.argmax(model.transition[before, i])]
            out.append(f"Followed the previous draw's numbers slightly more often than average, "
                       f"most of all {top + 1}.")
        elif values is not None:
            order = np.argsort(-values[i])[:2]
            why = [f"{FEATURES[model.columns[j]]} = {X[i, j]:.3g}" for j in order
                   if values[i, j] > 1e-9]
            out.append("Raised most by " + " and ".join(why) + "." if why
                       else "No feature raised its score; the others scored lower.")
        else:
            out.append(f"Ranked {ranks[i]} of 37 by network or kernel score; "
                       "no per-number attribution is available.")
    if slope_is_zero and model.name != "uniform_random":
        out = [s + " Calibration found no usable signal." for s in out]
    return out
