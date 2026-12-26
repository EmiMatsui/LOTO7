"""Stage 2: tune, ablate, walk through validation, then freeze the method.

Nothing here reads a draw from the final test period.
"""
import numpy as np
import optuna
import pandas as pd

from src.config import per_model
from src.ensembles.combine import apply_ensembles, fit_ensembles
from src.evaluation.metrics import log_loss
from src.evaluation.probability import fit_slope, project
from src.evaluation.walkforward import fit_once
from src.features.build import GROUPS, feature_columns
from src.models.registry import MODELS
from src.pipeline.common import (evaluate, load, now, parallel, prediction_frame, stage,
                                 walk_all, write_json)
from src.statistics.significance import bootstrap_ci

ABLATION_MODELS = ("logistic_regression", "extra_trees", "lightgbm")


def before(ctx, end):
    """A copy of the context that contains no draw from `end` onwards."""
    return type(ctx)(ctx.Y[:end], ctx.F[:end], ctx.warmup, ctx.columns)


def tune(name, ctx, split, trials, seed):
    """Fit on early training draws; score on the last part of the training period."""
    targets = np.arange(split.tune_start, split.train_end)
    model_class = MODELS[name]

    def loss(params):
        _, logits = fit_once(name, params, ctx, split.tune_start, targets, seed)
        return float(log_loss(project(logits), ctx.Y[targets]).mean())

    probe = optuna.trial.FixedTrial(model_class.defaults())
    if not model_class.space(probe):
        return {}, loss({}), 0
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(model_class.defaults())
    study.optimize(lambda trial: loss(model_class.space(trial)), n_trials=trials)
    return study.best_params, study.best_value, trials


def ablate(name, params, ctx, split, seed, dropped):
    ctx = type(ctx)(ctx.Y, ctx.F, ctx.warmup, feature_columns(dropped))
    targets = np.arange(split.tune_start, split.train_end)
    _, logits = fit_once(name, params, ctx, split.tune_start, targets, seed)
    return log_loss(project(logits), ctx.Y[targets])


def ablation_table(cfg, ctx, split, params):
    jobs = [(m, params[m], ctx, split, cfg["seed"], dropped)
            for m in ABLATION_MODELS for dropped in [(), *[(g,) for g in GROUPS]]]
    losses = parallel(cfg, ablate, jobs)
    full = {job[0]: loss for job, loss in zip(jobs, losses) if not job[5]}
    rows = []
    for job, loss in zip(jobs, losses):
        if job[5]:
            change = loss - full[job[0]]      # positive: the group was helping
            low, high = bootstrap_ci(change, cfg["evaluation"]["bootstrap"], [cfg["seed"], 3])
            rows.append({"model": job[0], "group_removed": job[5][0],
                         "log_loss_increase": change.mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def main():
    cfg = stage(__doc__)
    draws, full_ctx, split = load(cfg)
    results = cfg["paths"]["results"]
    ctx = before(full_ctx, split.val_end)

    names = sorted(MODELS, key=lambda n: n not in ("random_forest", "mlp", "extra_trees"))
    tuned = dict(zip(names, parallel(cfg, tune, [
        (n, ctx, split, per_model(cfg["tuning_trials"], n), cfg["seed"]) for n in names])))
    params = {n: tuned[n][0] for n in MODELS}
    print("Tuning done", flush=True)

    ablation = ablation_table(cfg, ctx, split, params)
    ablation.to_csv(results / "ablation.csv", index=False)
    # Drop a group only if every ablation model is clearly better without it.
    dropped = [g for g, rows in ablation.groupby("group_removed") if (rows.ci_high < 0).all()]
    ctx.columns = feature_columns(dropped)
    print(f"Ablation done; dropped feature groups: {dropped or 'none'}", flush=True)

    targets = split.validation
    Y = ctx.Y[list(targets)]
    walked = walk_all(cfg, ctx, params, targets)
    logits = {n: r["logits"] for n, r in walked.items()}
    ensembles = fit_ensembles(logits, Y, cfg["ensembles"])
    logits.update(apply_ensembles(ensembles, logits))
    slopes = {n: fit_slope(s, Y) for n, s in logits.items()}
    evaluated = evaluate(logits, slopes, Y, targets, cfg["seed"])
    prediction_frame(evaluated, draws, targets, "validation", cfg).to_csv(
        results / "validation_predictions.csv", index=False)
    summary = pd.DataFrame({n: r["summary"] for n, r in evaluated.items()}).T
    summary.rename_axis("model").reset_index().to_csv(
        results / "validation_comparison.csv", index=False)

    write_json(results / "frozen_methodology.json", {
        "frozen_at": now(), "seed": cfg["seed"], "data_sha256": draws.sha256,
        "training_cutoff": str(draws.dates[split.val_end - 1]),
        "test_starts": str(draws.dates[split.val_end]),
        "split": vars(split), "refit_every": {n: per_model(cfg["refit_every"], n) for n in MODELS},
        "dropped_groups": dropped, "params": params,
        "tuning_log_loss": {n: tuned[n][1] for n in MODELS},
        "tuning_trials": {n: tuned[n][2] for n in MODELS},
        "calibration_slopes": slopes, "ensembles": ensembles,
        "selected_on_validation": summary["log_loss"].idxmin(),
        "note": "Validation scores of the three fitted ensembles, and all calibration "
                "slopes, are in-sample. Only the test period is an unbiased comparison."})
    print(f"Validation done; method frozen in {results / 'frozen_methodology.json'}")


if __name__ == "__main__":
    main()
