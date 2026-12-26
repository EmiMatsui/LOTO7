"""Stage 5: refit on every draw, predict the next one and explain the result."""
import numpy as np
import joblib
import pandas as pd

from src.ensembles.combine import apply_ensembles
from src.evaluation.probability import calibrate, pick_all, rank_numbers
from src.explainability.explain import (explain_picks, model_importance, permutation_importance)
from src.models.registry import FAMILIES, LABELS, MODELS
from src.pipeline.common import (PICK_COLUMNS, load, load_frozen, now, parallel, stage)

LIMITATIONS = {
    "Baseline": "Uses only how often numbers appeared; fair draws have no such memory.",
    "Statistical": "Assumes simple effects of past draws; none are expected in a fair lottery.",
    "Tree / kernel": "Flexible enough to fit noise, so it is heavily regularised.",
    "Neural (experimental)": "Far too few draws for a neural network; treat as experimental.",
    "Ensemble": "Combines models that may carry no signal; weights come from validation only.",
}


def refit(name, params, ctx, T, seed, stability_refits, train_end, validation):
    """Final model, its scores, scores from perturbed refits, and importances."""
    model = MODELS[name](seed=seed, **params).fit(ctx, np.arange(T))
    logits = model.score(ctx, T)
    repeats = []
    for k in range(stability_refits):
        # Refit with another seed on a random 90% of the target draws.
        rng = np.random.default_rng([seed, 77, k])
        idx = np.sort(rng.choice(T, int(T * 0.9), replace=False))
        repeats.append(MODELS[name](seed=seed + k + 1, **params).fit(ctx, idx).score(ctx, T))
    importance = model_importance(model, ctx, T) if model.uses_features else []
    if model.uses_features or hasattr(model, "window"):
        held_out = MODELS[name](seed=seed, **params).fit(ctx, np.arange(train_end))
        importance += permutation_importance(held_out, ctx, validation, [seed, 78])
    return model, logits, repeats, importance


def main():
    cfg = stage(__doc__)
    draws, ctx, split = load(cfg)
    frozen = load_frozen(cfg, draws)
    if frozen["dropped_groups"]:
        draws, ctx, split = load(cfg, frozen["dropped_groups"])
    results, seed, T = cfg["paths"]["results"], cfg["seed"], len(draws)
    slopes = frozen["calibration_slopes"]
    n_repeats = cfg["stability_refits"]

    order = sorted(MODELS, key=lambda n: n not in ("random_forest", "mlp", "extra_trees"))
    fitted = dict(zip(order, parallel(cfg, refit, [
        (n, frozen["params"][n], ctx, T, seed, n_repeats, split.train_end,
         list(split.validation)) for n in order])))

    logits = {n: fitted[n][1][None] for n in MODELS}
    logits.update(apply_ensembles(frozen["ensembles"], logits))
    repeats = []
    for k in range(n_repeats):
        again = {n: fitted[n][2][k][None] for n in MODELS}
        repeats.append({**again, **apply_ensembles(frozen["ensembles"], again)})

    comparison = pd.read_csv(results / "model_comparison.csv").set_index("model")
    stamp = {"predicted_draw": int(draws.df["draw_no"].iloc[-1]) + 1,
             "expected_date": str(draws.dates[-1]), "training_cutoff": str(draws.dates[-2]),
             "generated_at": now(), "seed": seed}
    rows, numbers = [], []
    for name, scores in logits.items():
        picks = pick_all(scores, name, seed, [T])[0]
        prob = calibrate(scores, slopes[name])[0]
        ranking = rank_numbers(scores[0], name, seed, T)
        # A different tie-break seed per refit, so tied models show as unstable.
        overlap = [len(set(picks) & set(pick_all(r[name], name, seed + k + 1, [T])[0]))
                   for k, r in enumerate(repeats)]
        perf = comparison.loc[name]
        zero = slopes[name] < 1e-3
        if name in MODELS:
            reasons = explain_picks(fitted[name][0], ctx, T, picks, scores[0], zero)
            detail = {"parameters": str(frozen["params"][name])}
        else:
            used = _ensemble_weights(frozen["ensembles"][name])
            votes = {n: [m for m in used if n in pick_all(logits[m], m, seed, [T])[0]]
                     for n in picks}
            reasons = [f"Picked by {len(v)} of {len(used)} contributing models." for v in
                       votes.values()]
            detail = {"weights": "; ".join(f"{LABELS[m]} {w:.3f}" for m, w in used.items())}
        rows.append({"model": name, "label": LABELS[name], "family": FAMILIES[name],
                     **dict(zip(PICK_COLUMNS, picks)),
                     "ranking": " ".join(map(str, ranking)),
                     "test_mean_matches": perf.mean_matches, "test_log_loss": perf.log_loss,
                     "p_vs_random_holm": perf.p_vs_random_holm,
                     "calibration_slope": slopes[name],
                     "stability": np.mean(overlap) / 7,
                     "reasons": " | ".join(f"{n}: {r}" for n, r in zip(picks, reasons)),
                     "limitations": ("Pure chance, kept as the reference." if name == "uniform_random"
                                     else LIMITATIONS[FAMILIES[name]]), **detail, **stamp})
        position = {n: r for r, n in enumerate(ranking, 1)}
        numbers += [{"model": name, "number": n, "score": scores[0][n - 1],
                     "probability": prob[n - 1], "rank": position[n],
                     "selected": n in picks, **stamp} for n in range(1, 38)]
        if name in MODELS:
            joblib.dump({"model": fitted[name][0], "calibration_slope": slopes[name], **stamp},
                        cfg["paths"]["models"] / f"{name}.joblib")

    table = pd.DataFrame(rows)
    ensemble = table.family == "Ensemble"
    table[~ensemble].drop(columns="weights").to_csv(results / "individual_predictions.csv",
                                                    index=False)
    table[ensemble].drop(columns="parameters").to_csv(results / "ensemble_predictions.csv",
                                                      index=False)
    probabilities = pd.DataFrame(numbers)
    probabilities.to_csv(results / "number_probabilities.csv", index=False)
    pd.DataFrame([r for n in MODELS for r in fitted[n][3]]).to_csv(
        results / "feature_importance.csv", index=False)
    totals = probabilities.groupby("model").probability.sum()
    assert np.allclose(totals, 7, atol=1e-6), "marginal probabilities must sum to seven"
    print(table[["label", *PICK_COLUMNS, "stability"]].to_string(index=False))


def _ensemble_weights(settings):
    if "weights" in settings:
        return {m: w for m, w in settings["weights"].items() if w > 0}
    if "coefficients" in settings:
        return settings["coefficients"]
    return {m: 1 / len(settings["members"]) for m in settings["members"]}


if __name__ == "__main__":
    main()
