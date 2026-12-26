"""Stage 6: write the charts and the research report from saved results."""
import pandas as pd

from src.models.registry import ENSEMBLES, LABELS
from src.pipeline.common import PICK_COLUMNS, load, load_frozen, read_json, stage
from src.visualization.figures import write_all

TABLES = ("model_comparison", "validation_comparison", "backtest_predictions", "statistical_tests",
          "randomness_tests", "random_baseline", "fair_lottery_simulation", "ablation",
          "individual_predictions", "ensemble_predictions", "number_probabilities",
          "feature_importance")


def load_results(results):
    r = {name: pd.read_csv(results / f"{name}.csv") for name in TABLES}
    r["benchmark"] = read_json(results / "randomness_benchmark.json")
    r["frozen"] = read_json(results / "frozen_methodology.json")
    r["quality"] = read_json(results / "data_quality_report.json")
    r["chi2"] = read_json(results / "chi2_validation.json")
    return r


def findings(r, alpha=0.05):
    """The conclusions, derived from the saved tests."""
    tests = r["statistical_tests"]
    perf = tests[tests.section == "Model performance"]
    against_random = perf[perf.family != "Matches vs historical frequency"]
    whole = r["randomness_tests"]
    comparison = r["model_comparison"]
    sim, bench = r["fair_lottery_simulation"], r["benchmark"]
    fair = sim[sim.dataset != "real"].best_test_matches
    rivals = comparison[comparison.model != "uniform_random"]
    winners = perf[(perf.p_holm < alpha) & perf.family.isin(against_random.family)]
    return {
        "dataset_signals": whole[whole.p_holm < alpha],
        "raw_dataset_hits": int((whole.p_value < alpha).sum()),
        "dataset_tests": len(whole),
        "significant": winners,
        "advantage": len(winners) > 0,
        "raw_hits": int((against_random.p_value < alpha).sum()),
        "model_tests": len(against_random),
        "best_matches": rivals.loc[rivals.mean_matches.idxmax()],
        "best_log_loss": comparison.loc[comparison.log_loss.idxmin()],
        "p_best": bench["p_best_of_all_models"],
        "sim_share": float((fair >= sim.best_test_matches.iloc[0] - 1e-9).mean()),
        "sim_real": float(sim.best_test_matches.iloc[0]),
        "sim_mean": float(fair.mean()), "sim_n": len(fair),
        "zero_slopes": [m for m, s in r["frozen"]["calibration_slopes"].items()
                        if s < 1e-3 and m != "uniform_random"],
        "chosen": r["frozen"]["selected_on_validation"],
    }


def md_table(frame, formats=None):
    formats = formats or {}
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        cells = []
        for column, value in zip(frame.columns, row):
            cells.append("" if pd.isna(value) else formats.get(column, "{}").format(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def conclusion(f, bench):
    if not f["advantage"]:
        return ("**No model reliably outperformed random prediction.** After correcting for "
                "multiple comparisons, none beat random on matching numbers, log loss or Brier "
                "score in the final test period.")
    names = ", ".join(sorted({LABELS[m] for m in f["significant"].model}))
    return (f"**Some results passed the corrected significance test: {names}.** Treat this as a "
            "lead to check on future draws, not as proof: it comes from one test period of "
            f"{bench['test_draws']} draws.")


def write_report(r, warmup):
    f, bench, frozen, quality = findings(r), r["benchmark"], r["frozen"], r["quality"]
    best, comparison = f["best_matches"], r["model_comparison"]
    split = quality["split"]
    low, high = bench["monte_carlo_95_interval"]
    blow, bhigh = bench["best_of_all_models_95_interval"]

    leader = comparison.assign(ci=[f"{a:.2f} to {b:.2f}" for a, b in
                                   zip(comparison.matches_ci_low, comparison.matches_ci_high)])
    leader = leader[["label", "mean_matches", "ci", "precision_at_7", "jaccard", "brier", "log_loss",
                     "auroc", "pr_auc", "calibration_error", "pct_3_plus", "pct_4_plus",
                     "p_vs_random", "p_vs_random_holm"]]
    leader.columns = ["Model", "Mean matches", "95% CI", "Precision@7", "Jaccard", "Brier",
                      "Log loss", "AUROC", "PR-AUC", "Calibration error", "3+ %", "4+ %", "p",
                      "p (Holm)"]
    fmt = {"Mean matches": "{:.3f}", "Precision@7": "{:.3f}", "Jaccard": "{:.3f}",
           "Brier": "{:.5f}", "Log loss": "{:.5f}", "AUROC": "{:.3f}", "PR-AUC": "{:.3f}",
           "Calibration error": "{:.4f}", "3+ %": "{:.1f}", "4+ %": "{:.1f}", "p": "{:.3f}",
           "p (Holm)": "{:.3f}"}

    whole = r["randomness_tests"]
    whole = whole[whole.family == "Whole history"][["test", "statistic", "expected_if_fair",
                                                    "p_value", "p_holm"]]
    whole.columns = ["Test", "Observed", "Expected if fair", "p", "p (Holm)"]
    families = r["randomness_tests"].groupby("family").agg(
        tests=("p_value", "size"), raw=("p_value", lambda p: (p < 0.05).sum()),
        holm=("p_holm", lambda p: (p < 0.05).sum()), bh=("p_bh", lambda p: (p < 0.05).sum()))
    families = families.reset_index()
    families.columns = ["Family", "Tests", "Raw p < 0.05", "After Holm", "After BH"]

    ablation = r["ablation"].copy()
    clear = ablation[(ablation.ci_low > 0) | (ablation.ci_high < 0)]
    both = pd.concat([r["individual_predictions"], r["ensemble_predictions"]])
    picks = pd.DataFrame({"Model": both.label,
                          "Numbers": both[PICK_COLUMNS].astype(str).agg(" ".join, axis=1),
                          "Stability": both.stability})
    pmf = pd.DataFrame({"Matches": range(8), "Probability": bench["match_probabilities"]})
    weights = frozen["ensembles"]["performance_weighted"]["weights"]
    weights = {LABELS[m]: w for m, w in weights.items() if w > 0.001}
    members = frozen["ensembles"]["diversity_aware"]["weights"]
    signals = f["dataset_signals"]
    first = both.iloc[0]
    zero = (", ".join(LABELS[m] for m in f["zero_slopes"]) or "none")

    return f"""# LOTO7 prediction experiment

## Conclusion

{conclusion(f, bench)}

- The best model on matches was **{best.label}** with {best.mean_matches:.3f} per draw. Random
  tickets average {bench['expected_matches']:.4f}. Picking the best of {len(comparison)} methods
  by luck alone scores at least this well with probability {f['p_best']:.2f}.
- The lowest log loss belonged to **{f['best_log_loss'].label}**. On validation the choice
  was **{LABELS[f['chosen']]}**.
- Of {f['model_tests']} tests of models against random, {f['raw_hits']} had a raw p below 0.05
  and {len(f['significant'])} did after Holm correction.
- Repeating model selection with a faster subset of the models gave a best score of
  {f['sim_real']:.3f} on the real draws and {f['sim_mean']:.3f} on average over {f['sim_n']} simulated
  fair lotteries. {f['sim_share']:.0%} of the fair lotteries scored at least as well as the real one.

**What this test could detect.** With {bench['test_draws']} test draws, one test has an 80% chance
of detecting a gain of about {bench['detectable_gain_80pct_power']:.2f} matches per draw. Smaller
effects cannot be ruled out, but nothing here supports one.

## Data

{quality['rows_used']} draws from {quality['first_date']} to {quality['last_date']}
({quality['rows_in_file'] - quality['rows_used']} rows excluded, {len(quality['missing_draw_numbers'])}
draw numbers missing).

{md_table(pd.DataFrame([{"Period": k.capitalize(), "Draws": v["draws"], "From": v["from"], "To": v["to"]} for k, v in split.items()]))}

Sales, prizes, carryover and ball set are published with or after the draw they describe. They are
not used as features.

## Do the draws look random?

{len(signals)} of {f['dataset_tests']} tests were significant after Holm correction within their
family{': ' + ', '.join(signals.test) if len(signals) else ''}. {f['raw_dataset_hits']} had a raw
p below 0.05; about {f['dataset_tests'] * 0.05:.0f} would be expected by chance.

{md_table(families)}

{md_table(whole, {"Observed": "{:.3f}", "Expected if fair": "{:.3f}", "p": "{:.3f}", "p (Holm)": "{:.3f}"})}

The usual chi-squared test assumes independent picks, but a draw never repeats a number. The
statistic is therefore multiplied by 36/30. On simulated fair data the corrected test gave
{r['chi2']['scaled_chi2_false_positive_rate']:.1%} false positives at the 5% level, against
{r['chi2']['unscaled_chi2_false_positive_rate']:.1%} without the correction.

## Method

1. Features for a draw use earlier draws only. The first {warmup}
   draws serve as history and are never training targets for feature-based models.
2. Settings were tuned with Optuna inside the training period.
3. Validation was predicted walk-forward. It set the calibration, ensemble weights and stacking.
4. The method was frozen ({frozen['frozen_at']}) before the test period was scored.
5. The test period was predicted walk-forward. Cheap models were refitted for every draw, slower
   ones every {min(v for v in frozen['refit_every'].values() if v > 1)} to
   {max(frozen['refit_every'].values())} draws. Features were always up to date.

Feature-based models share one classifier across the 37 numbers, which gives 37 times more rows
than one model per number. The SVM uses the Nystroem approximation to an RBF kernel. The four
neural models are experimental: a few hundred draws is far too little data for them.

The Bayesian model shrinks all numbers equally, so it ranks them exactly like historical frequency.
Their picks differ only where numbers are tied.

## Results on the final test period

Every prediction and every draw has seven numbers, so
**Precision@7 = Recall@7 = matches / 7**.

{md_table(leader, fmt)}

p is one-sided, for more matches than random. Log loss, Brier and calibration error use calibrated
probabilities. AUROC is averaged over draws, where 0.5 is chance.

### Random benchmark

Matches between a random ticket and a fair draw follow Hypergeometric(37, 7, 7).

{md_table(pmf, {"Probability": "{:.7f}"})}

Over {bench['monte_carlo_runs']:,} simulated random backtests, mean matches averaged
{bench['monte_carlo_mean']:.4f}, with 95% between {low:.3f} and {high:.3f}. For the best of all
{len(comparison)} methods, the 95% range under pure chance is {blow:.3f} to {bhigh:.3f}.

### Calibration

Calibration scales each model's confidence using validation results. A slope of zero means the
model's scores did not help, so its probabilities become 7/37 for every number. Models with zero
slope: {zero}. Their picks still follow their raw ranking, but carry no measured signal.

### Ensembles

- Performance-weighted: {', '.join(f'{k} {v:.0%}' for k, v in weights.items())}. Uniform was
  allowed as a member.
- Diversity-aware: {', '.join(LABELS[m] for m in members)}.
- Validation scores for the fitted ensembles are in-sample, so only test results are compared.

### Feature groups

Removing one feature group at a time from three models gave {len(ablation)} comparisons, of which
{len(clear)} had a 95% interval excluding zero (not corrected for multiple comparisons). Dropped
groups: {', '.join(frozen['dropped_groups']) or 'none'}.

## Predictions for draw {first.predicted_draw} (expected {first.expected_date})

Trained on draws up to {first.training_cutoff}. Seed {first.seed}. Stability is the average share of
the seven numbers that stays the same when a model is refitted on a random 90% of draws.

{md_table(picks, {"Stability": "{:.0%}"})}

A probability in `number_probabilities.csv` is the chance that one number appears, not the chance
that a combination wins. Every combination has the same chance in a fair lottery: 1 in 10,295,472.

## Limitations

- One lottery and one test period of {bench['test_draws']} draws.
- The fair-lottery simulation reuses the tuned settings, refits less often, and leaves out random
  forest and the neural models to save time.
- Feature importance describes what a model reacts to. It does not show that a feature affects
  the lottery.
- The expected date of the next draw is inferred from the weekly schedule and past New Year breaks.
- The data comes from one unofficial website and has not been checked against official results.
"""


def main():
    cfg = stage(__doc__)
    draws, _, _ = load(cfg)
    load_frozen(cfg, draws)
    results = cfg["paths"]["results"]
    r = load_results(results)
    (results / "research_report.md").write_text(write_report(r, cfg["warmup"]), "utf-8")
    tests = r["statistical_tests"]
    highlight = list(dict.fromkeys(
        [r["frozen"]["selected_on_validation"], "historical_frequency", "equal_weight"]))
    names = write_all(results / "figures", draws, r["randomness_tests"], r["model_comparison"],
                      r["backtest_predictions"], tests[tests.section == "Model performance"],
                      r["random_baseline"], r["benchmark"], r["fair_lottery_simulation"],
                      r["ablation"], r["number_probabilities"], r["feature_importance"], highlight)
    print(f"Wrote {len(names)} charts and {results / 'research_report.md'}")


if __name__ == "__main__":
    main()
