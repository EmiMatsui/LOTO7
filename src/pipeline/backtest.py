"""Stage 3: final walk-forward test with the frozen method."""
import numpy as np
import pandas as pd

from src.ensembles.combine import apply_ensembles
from src.models.registry import FAMILIES, LABELS
from src.pipeline.common import (evaluate, load, load_frozen, parallel, prediction_frame, stage,
                                 walk_all, write_json)
from src.statistics.significance import (EXPECTED_MATCHES, SD_MATCHES, best_of_many, bootstrap_ci,
                                         compare_models, detectable_effect, match_probabilities,
                                         random_baseline)


def main():
    cfg = stage(__doc__)
    draws, ctx, split = load(cfg)
    frozen = load_frozen(cfg, draws)
    if frozen["dropped_groups"]:
        draws, ctx, split = load(cfg, frozen["dropped_groups"])
    results, ev, seed = cfg["paths"]["results"], cfg["evaluation"], cfg["seed"]

    targets = split.test
    Y = ctx.Y[list(targets)]
    walked = walk_all(cfg, ctx, frozen["params"], targets)
    logits = {n: r["logits"] for n, r in walked.items()}
    logits.update(apply_ensembles(frozen["ensembles"], logits))
    evaluated = evaluate(logits, frozen["calibration_slopes"], Y, targets, seed)

    validation = pd.read_csv(results / "validation_predictions.csv")
    test = prediction_frame(evaluated, draws, targets, "test", cfg)
    pd.concat([validation, test]).to_csv(results / "backtest_predictions.csv", index=False)

    rows = []
    for name, r in evaluated.items():
        low, high = bootstrap_ci(r["matches"], ev["bootstrap"], [seed, 5])
        rows.append({"model": name, "label": LABELS[name], "family": FAMILIES[name],
                     **r["summary"], "matches_ci_low": low, "matches_ci_high": high,
                     "calibration_slope": frozen["calibration_slopes"][name],
                     "seconds_per_fit": walked.get(name, {}).get("seconds_per_fit"),
                     "seconds_per_prediction": walked.get(name, {}).get("seconds_per_prediction")})
    table = pd.DataFrame(rows).sort_values("log_loss")

    tests = compare_models(evaluated, ev, seed)
    holm = tests[tests.family == "Matches vs theoretical random"].set_index("model")
    table["p_vs_random"] = table.model.map(holm.p_value)
    table["p_vs_random_holm"] = table.model.map(holm.p_holm)
    table.to_csv(results / "model_comparison.csv", index=False)

    randomness = pd.read_csv(results / "randomness_tests.csv")
    randomness.insert(0, "section", "Dataset randomness")
    tests.insert(0, "section", "Model performance")
    pd.concat([tests, randomness]).to_csv(results / "statistical_tests.csv", index=False)

    baseline, best = parallel(cfg, _call, [
        (random_baseline, len(targets), ev["monte_carlo"], [seed, 11]),
        (best_of_many, {n: r["picks"] for n, r in evaluated.items()}, ev["monte_carlo"],
         [seed, 12])])
    observed = table.set_index("model").mean_matches
    pd.DataFrame({"random_mean_matches": baseline, "best_of_all_models": best}).to_csv(
        results / "random_baseline.csv", index=False)
    write_json(results / "randomness_benchmark.json", {
        "test_draws": len(targets), "expected_matches": EXPECTED_MATCHES,
        "sd_matches_per_draw": SD_MATCHES,
        "match_probabilities": match_probabilities().tolist(),
        "monte_carlo_runs": ev["monte_carlo"], "monte_carlo_mean": baseline.mean(),
        "monte_carlo_95_interval": np.quantile(baseline, [0.025, 0.975]).tolist(),
        "best_model": observed.idxmax(), "best_mean_matches": observed.max(),
        "best_of_all_models_95_interval": np.quantile(best, [0.025, 0.975]).tolist(),
        "p_best_of_all_models": float((np.sum(best >= observed.max() - 1e-9) + 1)
                                      / (len(best) + 1)),
        "detectable_gain_80pct_power": detectable_effect(len(targets), ev["alpha"])})
    print(table[["label", "mean_matches", "log_loss", "p_vs_random_holm"]].to_string(index=False))


def _call(function, *args):
    return function(*args)


if __name__ == "__main__":
    main()
