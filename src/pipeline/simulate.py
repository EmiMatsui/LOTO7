"""Stage 4: repeat model selection on simulated fair lotteries.

Shows how good the best model looks when there is nothing to find. Tuned
settings are reused; fitting, calibration, ensembles and selection are redone.
"""
import numpy as np
import pandas as pd

from src.data.load import simulate_fair
from src.ensembles.combine import apply_ensembles, fit_ensembles
from src.evaluation.probability import fit_slope
from src.evaluation.walkforward import walk_forward
from src.config import per_model
from src.features.build import build_features, feature_columns
from src.models.base import Context
from src.pipeline.common import evaluate, load, load_frozen, parallel, stage
from src.statistics.significance import exact_p_total


def experiment(Y, B, dates, split, frozen, cfg):
    names, factor = cfg["simulation"]["models"], cfg["simulation"]["refit_multiplier"]
    ctx = Context(Y, build_features(Y, B, dates), cfg["warmup"],
                  feature_columns(frozen["dropped_groups"]))
    logits = {}
    for phase, targets in (("val", split.validation), ("test", split.test)):
        logits[phase] = {n: walk_forward(n, frozen["params"][n], ctx, targets, cfg["seed"],
                                         per_model(cfg["refit_every"], n) * factor)["logits"]
                         for n in names}
    Y_val, Y_test = Y[list(split.validation)], Y[list(split.test)]
    settings = fit_ensembles(logits["val"], Y_val, cfg["ensembles"])
    for phase in logits:
        logits[phase].update(apply_ensembles(settings, logits[phase]))
    slopes = {n: fit_slope(s, Y_val) for n, s in logits["val"].items()}
    val = evaluate(logits["val"], slopes, Y_val, split.validation, cfg["seed"])
    test = evaluate(logits["test"], slopes, Y_test, split.test, cfg["seed"])
    rivals = [n for n in test if n != "uniform_random"]
    chosen = min(val, key=lambda n: val[n]["summary"]["log_loss"])
    best = max(rivals, key=lambda n: test[n]["matches"].mean())
    p = [exact_p_total(test[n]["matches"].sum(), len(Y_test)) for n in rivals]
    uniform = test["uniform_random"]["log_loss"].mean()
    return {"selected_on_validation": chosen,
            "selected_validation_matches": val[chosen]["matches"].mean(),
            "selected_test_matches": test[chosen]["matches"].mean(),
            "best_on_test": best, "best_test_matches": test[best]["matches"].mean(),
            "best_log_loss_gain": max(uniform - test[n]["log_loss"].mean() for n in rivals),
            "models_with_raw_p_below_0.05": int(np.sum(np.array(p) < 0.05)),
            "any_holm_significant": bool(min(p) * len(p) < 0.05)}


def one_simulation(k, T, dates, split, frozen, cfg):
    rng = np.random.default_rng([cfg["seed"], 900, k])
    return {"dataset": f"fair_{k + 1}", **experiment(
        simulate_fair(rng, T), simulate_fair(rng, T, picks=2), dates, split, frozen, cfg)}


def main():
    cfg = stage(__doc__)
    draws, _, split = load(cfg)
    frozen = load_frozen(cfg, draws)
    jobs = [(k, len(draws), draws.dates, split, frozen, cfg)
            for k in range(cfg["simulation"]["datasets"])]
    rows = parallel(cfg, one_simulation, jobs)
    rows.insert(0, {"dataset": "real", **experiment(draws.Y, draws.B, draws.dates, split,
                                                    frozen, cfg)})
    table = pd.DataFrame(rows)
    table.to_csv(cfg["paths"]["results"] / "fair_lottery_simulation.csv", index=False)
    fair = table[1:]
    print(f"Best test matches: real {table.best_test_matches[0]:.3f}, fair lotteries "
          f"{fair.best_test_matches.mean():.3f} on average")


if __name__ == "__main__":
    main()
