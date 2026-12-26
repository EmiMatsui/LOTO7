"""LOTO7 dashboard: streamlit run app/main.py"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.config import load_config
from src.data.load import load_draws
from src.models.registry import ENSEMBLES, LABELS
from src.pipeline.common import PICK_COLUMNS
from src.pipeline.report import conclusion, findings, load_results
from src.visualization import figures as fg

st.set_page_config(page_title="LOTO7 experiment", layout="wide")


@st.cache_data
def get_data(stamp, data, out):
    cfg = load_config(data=data, out=out)
    return load_draws(cfg["data"]["path"], cfg["data"]["columns"]), load_results(
        cfg["paths"]["results"])


def show(fig):
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False})


def table(frame, **kw):
    st.dataframe(frame, hide_index=True, use_container_width=True, **kw)


# These variables let the dashboard open a trial run; normally they are unset.
data, out = os.environ.get("LOTO7_DATA"), os.environ.get("LOTO7_OUT")
results_dir = load_config(data=data, out=out)["paths"]["results"]
report = results_dir / "research_report.md"
if not report.exists():
    st.error("No results yet. Run `python -m src.pipeline.run_all` first.")
    st.stop()
draws, r = get_data(report.stat().st_mtime, data, out)
comparison, bench = r["model_comparison"], r["benchmark"]
found = findings(r)


def dataset_page():
    st.title("Dataset overview")
    q = r["quality"]
    a, b, c, d = st.columns(4)
    a.metric("Draws", q["rows_used"])
    b.metric("Excluded rows", q["rows_in_file"] - q["rows_used"])
    c.metric("First draw", q["first_date"])
    d.metric("Latest draw", q["last_date"])
    tabs = st.tabs(["Frequency", "Pairs and gaps", "Randomness tests", "Draws", "Data quality"])
    with tabs[0]:
        show(fg.frequency_heatmap(draws))
        left, right = st.columns(2)
        number = left.selectbox("Number", fg.NUMBERS)
        window = right.select_slider("Window (draws)", [20, 50, 100, 200], 50)
        show(fg.rolling_frequency(draws, number, window))
        count = draws.Y.sum(0)
        last = [int(len(draws) - 1 - draws.Y[:, i].nonzero()[0][-1]) for i in range(37)]
        table(pd.DataFrame({"Number": fg.NUMBERS, "Times drawn": count,
                            "Expected": round(len(draws) * 7 / 37, 1),
                            "Last 20 draws": draws.Y[-20:].sum(0),
                            "Draws since last seen": last}).sort_values(
                                "Times drawn", ascending=False))
    with tabs[1]:
        show(fg.cooccurrence_heatmap(draws))
        show(fg.interarrival_histogram(draws))
    with tabs[2]:
        st.write(f"{found['raw_dataset_hits']} of {found['dataset_tests']} tests have a raw p below "
                 f"0.05. {len(found['dataset_signals'])} remain after Holm correction.")
        show(fg.randomness_chart(r["randomness_tests"]))
        family = st.selectbox("Test family", r["randomness_tests"].family.unique())
        table(r["randomness_tests"].query("family == @family"))
    with tabs[3]:
        table(draws.df.sort_values("draw_no", ascending=False).assign(
            draw_date=lambda x: x.draw_date.dt.date))
    with tabs[4]:
        st.json(q)


METRICS = {"Mean matches": "mean_matches", "Log loss": "log_loss", "Brier score": "brier",
           "Jaccard": "jaccard", "Precision@7 (= Recall@7)": "precision_at_7", "AUROC": "auroc",
           "PR-AUC": "pr_auc", "Calibration error": "calibration_error",
           "Draws with 3+ matches (%)": "pct_3_plus", "Draws with 4+ matches (%)": "pct_4_plus",
           "Draws with 5+ matches (%)": "pct_5_plus", "Exact match (%)": "pct_exact_7"}


def benchmark_page():
    st.title("Model benchmark")
    st.write(f"Final test period: {bench['test_draws']} draws, each predicted from earlier draws only.")
    a, b, c, d = st.columns(4)
    a.metric("Random ticket, mean matches", f"{bench['expected_matches']:.3f}")
    b.metric("Best model, mean matches", f"{bench['best_mean_matches']:.3f}")
    c.metric("Chance of that by luck", f"{bench['p_best_of_all_models']:.0%}",
             help="Probability that the best of all methods does this well on fair draws.")
    d.metric("Significant after correction", len(found["significant"]))
    tabs = st.tabs(["Leaderboard", "Backtest", "Random baseline", "Significance", "Features"])
    with tabs[0]:
        metric = st.selectbox("Metric", list(METRICS))
        show(fg.leaderboard(comparison, METRICS[metric], metric))
        table(comparison.drop(columns="model"))
    with tabs[1]:
        defaults = list(dict.fromkeys([found["chosen"], "historical_frequency", "equal_weight"]))
        chosen = st.multiselect("Highlight up to three models", list(LABELS), defaults,
                                format_func=LABELS.get, max_selections=3)
        show(fg.performance_over_time(r["backtest_predictions"], chosen))
        if chosen:
            show(fg.calibration_chart(r["backtest_predictions"], chosen))
        show(fg.match_distribution(comparison))
        rows = r["backtest_predictions"]
        rows = rows[(rows.phase == "test") & rows.model.isin(chosen)]
        table(rows[["model", "draw_no", "draw_date", *PICK_COLUMNS, "actual", "matches"]])
    with tabs[2]:
        show(fg.null_histogram(r["random_baseline"], bench))
        show(fg.simulation_chart(r["fair_lottery_simulation"]))
    with tabs[3]:
        perf = r["statistical_tests"].query("section == 'Model performance'")
        show(fg.gain_chart(perf))
        family = st.selectbox("Comparison", perf.family.unique())
        table(perf.query("family == @family")[["model", "test", "mean_difference", "ci_low", "ci_high",
                                               "effect_size", "p_value", "p_holm", "p_bh"]])
    with tabs[4]:
        show(fg.ablation_chart(r["ablation"]))


def numbers_line(row):
    st.markdown("### " + " · ".join(str(int(row[c])) for c in PICK_COLUMNS))


def prediction_details(row):
    a, b, c, d = st.columns(4)
    a.metric("Test mean matches", f"{row.test_mean_matches:.3f}",
             f"{row.test_mean_matches - bench['expected_matches']:+.3f} vs random", "off")
    b.metric("p vs random (Holm)", "n/a" if pd.isna(row.p_vs_random_holm)
             else f"{row.p_vs_random_holm:.2f}")
    c.metric("Stability", f"{row.stability:.0%}",
             help="Share of numbers kept when refitted on a random 90% of draws.")
    d.metric("Calibration slope", f"{row.calibration_slope:.2f}",
             help="0 means validation found no usable signal, so all probabilities equal 7/37.")
    st.write("**Why these numbers**")
    for reason in row.reasons.split(" | "):
        st.write("- " + reason)
    st.caption(row.limitations)
    scores = r["number_probabilities"].query("model == @row.model").sort_values("rank")
    with st.expander("Scores for all 37 numbers"):
        table(scores[["rank", "number", "score", "probability", "selected"]])


def heading(title):
    first = r["individual_predictions"].iloc[0]
    st.title(title)
    st.write(f"Draw {first.predicted_draw}, expected {first.expected_date}. "
             f"Trained on draws up to {first.training_cutoff}.")
    if not found["advantage"]:
        st.info("No model beat random prediction in testing. Treat these numbers as random picks.")


def individual_page():
    heading("Individual predictions")
    rows = r["individual_predictions"]
    show(fg.pick_grid(r["number_probabilities"][~r["number_probabilities"].model.isin(ENSEMBLES)]))
    name = st.selectbox("Model", rows.model, format_func=LABELS.get)
    row = rows.set_index("model", drop=False).loc[name]
    numbers_line(row)
    prediction_details(row)
    if name in set(r["feature_importance"].model):
        show(fg.importance_chart(r["feature_importance"], name))
    show(fg.rank_heatmap(r["number_probabilities"]))


def ensemble_page():
    heading("Integrated predictions")
    rows = r["ensemble_predictions"]
    table(rows[["label", *PICK_COLUMNS, "test_mean_matches", "stability"]])
    name = st.selectbox("Ensemble", rows.model, format_func=LABELS.get)
    row = rows.set_index("model", drop=False).loc[name]
    numbers_line(row)
    prediction_details(row)
    weights = [w.rsplit(" ", 1) for w in row.weights.split("; ")]
    st.write("**Model weights**" if name != "stacking" else "**Stacking coefficients**")
    table(pd.DataFrame(weights, columns=["Model", "Weight"]).astype({"Weight": float}))
    single = r["number_probabilities"][~r["number_probabilities"].model.isin(ENSEMBLES)]
    votes = single.groupby("number").selected.sum().sort_values(ascending=False)
    st.write("**Numbers picked by the most individual models**")
    table(votes.head(10).rename("Models").rename_axis("Number").reset_index())
    show(fg.agreement_matrix(r["number_probabilities"]))


def findings_page():
    st.title("Research findings")
    (st.warning if found["advantage"] else st.info)(conclusion(found, bench))
    text = report.read_text("utf-8")
    st.markdown(text.split("\n", 2)[2].replace("## Conclusion", "## Summary", 1))


page = st.navigation([
    st.Page(dataset_page, title="Dataset overview", default=True),
    st.Page(benchmark_page, title="Model benchmark", url_path="benchmark"),
    st.Page(individual_page, title="Individual predictions", url_path="individual"),
    st.Page(ensemble_page, title="Integrated predictions", url_path="integrated"),
    st.Page(findings_page, title="Research findings", url_path="findings")])
page.run()
