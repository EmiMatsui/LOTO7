"""Interactive Plotly charts, shared by the exported files and the dashboard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.config import BASE_RATE, N_NUMBERS
from src.models.registry import LABELS
from src.statistics.significance import EXPECTED_MATCHES, SD_MATCHES, match_probabilities

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
FAMILY_COLORS = {"Baseline": BLUE, "Statistical": ORANGE, "Tree / kernel": AQUA,
                 "Neural (experimental)": YELLOW, "Ensemble": MAGENTA}
SERIES = [BLUE, ORANGE, AQUA]
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#c4c4c4"
SEQUENTIAL = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
DIVERGING = [[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]]
NUMBERS = list(range(1, N_NUMBERS + 1))


def style(fig, title, height=460, x=None, y=None, legend=False):
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": INK}, "x": 0, "xanchor": "left",
               "xref": "paper"},
        height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "system-ui, sans-serif", "size": 12, "color": MUTED},
        margin={"l": 60, "r": 30, "t": 90 if legend else 60, "b": 55}, showlegend=legend,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}})
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def heatmap(z, x, y, hover, scale, title, height, xt=None, yt=None, **kw):
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=scale, hovertemplate=hover + "<extra></extra>",
                               xgap=1, ygap=1, colorbar={"thickness": 12, "outlinewidth": 0}, **kw))
    style(fig, title, height, xt, yt)
    return fig.update_xaxes(showgrid=False).update_yaxes(showgrid=False)


# --- Dataset ---------------------------------------------------------------

def frequency_heatmap(draws):
    years = pd.DatetimeIndex(draws.dates[:-1]).year
    rate = pd.DataFrame(draws.Y, columns=NUMBERS).groupby(years).mean() * 100
    fig = heatmap(rate.values, NUMBERS, rate.index, "%{y}, number %{x}<br>in %{z:.1f}% of draws",
                  SEQUENTIAL, "Share of draws containing each number, by year (%)", 460, "Number")
    return fig.update_yaxes(dtick=1, autorange="reversed").update_xaxes(dtick=2)


def rolling_frequency(draws, number=1, window=50):
    rate = pd.DataFrame(draws.Y, columns=NUMBERS).rolling(window).mean() * 100
    low, high = stats.binom.ppf([0.025, 0.975], window, BASE_RATE) / window * 100
    fig = go.Figure(go.Scatter(x=draws.dates[:-1], y=rate[number], line={"color": BLUE, "width": 2},
                               hovertemplate="%{x|%d %b %Y}: %{y:.0f}%<extra></extra>"))
    fig.add_hrect(low, high, fillcolor=GREY, opacity=0.25, line_width=0)
    fig.add_hline(BASE_RATE * 100, line={"color": MUTED, "dash": "dot", "width": 1})
    return style(fig, f"Number {number}: share of the last {window} draws "
                      "(band: 95% range for a fair lottery)", 380, None, "% of draws")


def rolling_frequency_menu(draws, window=50):
    fig = rolling_frequency(draws, 1, window)
    rate = pd.DataFrame(draws.Y, columns=NUMBERS).rolling(window).mean() * 100
    title = fig.layout.title.text
    fig.update_layout(updatemenus=[{"x": 1, "xanchor": "right", "y": 1.16, "buttons": [
        {"label": f"Number {n}", "method": "update",
         "args": [{"y": [rate[n]]}, {"title.text": title.replace("Number 1:", f"Number {n}:")}]}
        for n in NUMBERS]}])
    return fig


def cooccurrence_heatmap(draws):
    T = len(draws)
    count = (draws.Y.T.astype(int) @ draws.Y).astype(float)
    p = 42 / (37 * 36)
    z = (count - T * p) / np.sqrt(T * p * (1 - p))
    np.fill_diagonal(z, np.nan)
    fig = heatmap(z, NUMBERS, NUMBERS,
                  "%{x} and %{y}: together %{customdata} times<br>z = %{z:.1f}", DIVERGING,
                  "Number pairs: drawn together more or less often than expected (z)", 620,
                  "Number", "Number", zmin=-4, zmax=4, customdata=count)
    return fig.update_yaxes(autorange="reversed", dtick=2).update_xaxes(dtick=2)


def interarrival_histogram(draws):
    gaps = np.concatenate([np.diff(np.flatnonzero(draws.Y[:, i])) for i in range(N_NUMBERS)])
    k = np.arange(1, 31)
    fig = go.Figure(go.Bar(x=k, y=[(gaps == g).mean() * 100 for g in k], marker_color=BLUE,
                           name="Observed", hovertemplate="%{x} draws: %{y:.1f}%<extra></extra>"))
    fig.add_scatter(x=k, y=stats.geom.pmf(k, BASE_RATE) * 100, name="Expected if fair",
                    mode="lines+markers", line={"color": ORANGE, "width": 2},
                    hovertemplate="Expected: %{y:.1f}%<extra></extra>")
    return style(fig, "Draws between appearances of the same number", 400, "Draws", "% of gaps", True)


def randomness_chart(tests):
    t = tests[tests.family == "Whole history"].iloc[::-1]
    fig = go.Figure()
    for column, name, color in (("p_value", "Raw p-value", BLUE),
                                ("p_holm", "Holm-adjusted", ORANGE)):
        fig.add_scatter(x=t[column], y=t.test, mode="markers", name=name,
                        marker={"color": color, "size": 10, "line": {"color": "#fff", "width": 2}},
                        hovertemplate="%{y}<br>p = %{x:.3f}<extra>" + name + "</extra>")
    fig.add_vline(0.05, line={"color": MUTED, "dash": "dot", "width": 1},
                  annotation_text="0.05", annotation_position="bottom right")
    return style(fig, "Whole-history randomness tests", 660, "p-value", None, True).update_xaxes(
        range=[-0.02, 1.03])


# --- Benchmark -------------------------------------------------------------

def leaderboard(comparison, metric="mean_matches", title="Mean matching numbers per draw"):
    c = comparison.sort_values(metric, ascending=metric not in ("brier", "log_loss",
                                                               "calibration_error"))
    fig = go.Figure()
    for family, color in FAMILY_COLORS.items():
        rows = c[c.family == family]
        error = None
        if metric == "mean_matches":
            error = {"type": "data", "symmetric": False, "thickness": 1.5, "width": 0,
                     "array": rows.matches_ci_high - rows.mean_matches,
                     "arrayminus": rows.mean_matches - rows.matches_ci_low}
        fig.add_scatter(x=rows[metric], y=rows.label, mode="markers", name=family, error_x=error,
                        marker={"color": color, "size": 11},
                        hovertemplate="%{y}: %{x:.4f}<extra></extra>")
    if metric == "mean_matches":
        half = 1.96 * SD_MATCHES / np.sqrt(c.draws.iloc[0])
        fig.add_vrect(EXPECTED_MATCHES - half, EXPECTED_MATCHES + half, fillcolor=GREY,
                      opacity=0.25, line_width=0)
        fig.add_vline(EXPECTED_MATCHES, line={"color": MUTED, "dash": "dot", "width": 1})
        title += " (dotted: random, band: 95% range of random)"
    style(fig, title, 640, None, None, True)
    return fig.update_yaxes(categoryorder="array", categoryarray=c.label)


def match_distribution(comparison):
    c = comparison.sort_values("mean_matches")
    share = c[[f"draws_with_{k}" for k in range(8)]].to_numpy() / c.draws.to_numpy()[:, None]
    z = np.vstack([share, match_probabilities()]) * 100
    return heatmap(z, [str(k) for k in range(8)], [*c.label, "Theory: random"],
                   "%{y}<br>%{x} matches in %{z:.2f}% of draws", SEQUENTIAL,
                   "How often each model matched 0 to 7 numbers (% of test draws)", 640,
                   "Matching numbers", texttemplate="%{z:.1f}")


def performance_over_time(predictions, highlight):
    test = predictions[predictions.phase == "test"]
    fig = go.Figure()
    n = np.arange(1, test.draw_no.nunique() + 1)
    dates = np.sort(test.draw_date.unique())
    band = 1.96 * SD_MATCHES * np.sqrt(n)
    fig.add_scatter(x=np.concatenate([dates, dates[::-1]]), y=np.concatenate([band, -band[::-1]]),
                    fill="toself", fillcolor="rgba(196,196,196,0.25)", line={"width": 0},
                    name="95% range of random", hoverinfo="skip")
    highlight = list(highlight)[:3]
    for name, rows in sorted(test.groupby("model"), key=lambda g: g[0] in highlight):
        rows = rows.sort_values("draw_no")
        chosen = name in highlight
        color = SERIES[highlight.index(name)] if chosen else GREY
        fig.add_scatter(x=rows.draw_date, y=(rows.matches - EXPECTED_MATCHES).cumsum(),
                        name=LABELS[name], showlegend=chosen, mode="lines",
                        line={"color": color, "width": 2 if chosen else 1},
                        hovertemplate="%{x}: %{y:+.1f}<extra>" + LABELS[name] + "</extra>")
    fig.add_hline(0, line={"color": MUTED, "dash": "dot", "width": 1})
    return style(fig, "Cumulative matches above random over the test period (grey: other models)",
                 460, None, "Matches above expectation", True)


def calibration_chart(predictions, models, bins=5):
    test = predictions[predictions.phase == "test"]
    fig = go.Figure()
    probs = [c for c in predictions if c.startswith("p") and c[1:].isdigit()]
    seen = []
    for name, color in zip(list(models)[:3], SERIES):
        rows = test[test.model == name]
        p = rows[probs].to_numpy().ravel()
        hit = np.zeros((len(rows), N_NUMBERS))
        hit[:] = np.stack(rows["actual"].map(lambda s: np.isin(NUMBERS, [int(v) for v in s.split()])))
        order = np.argsort(p, kind="stable")
        groups = [order] if np.ptp(p) < 1e-5 else np.array_split(order, bins)
        x = [p[g].mean() * 100 for g in groups]
        y = [hit.ravel()[g].mean() * 100 for g in groups]
        error = [196 * np.sqrt(v / 100 * (1 - v / 100) / len(g)) for v, g in zip(y, groups)]
        fig.add_scatter(x=x, y=y, name=LABELS[name], mode="markers+lines",
                        line={"color": color, "width": 2}, marker={"size": 9, "color": color},
                        error_y={"type": "data", "array": error, "thickness": 1, "width": 0},
                        hovertemplate="Predicted %{x:.1f}%, observed %{y:.1f}%<extra></extra>")
        seen += x
    low, high = min(seen) - 0.5, max(seen) + 0.5
    fig.add_scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect calibration",
                    line={"color": MUTED, "dash": "dot", "width": 1}, hoverinfo="skip")
    return style(fig, "Predicted against observed frequency, test period (bars: 95%)", 460,
                 "Predicted probability (%)", "Observed frequency (%)", True)


def gain_chart(tests):
    t = tests[tests.family == "Log loss vs uniform"].sort_values("mean_difference")
    from src.models.registry import FAMILIES
    fig = go.Figure()
    for family, color in FAMILY_COLORS.items():
        r = t[t.model.map(FAMILIES) == family]
        fig.add_scatter(x=r.mean_difference * 1000, y=r.model.map(LABELS), mode="markers",
                        name=family, marker={"color": color, "size": 11},
                        error_x={"type": "data", "symmetric": False, "thickness": 1.5, "width": 0,
                                 "array": (r.ci_high - r.mean_difference) * 1000,
                                 "arrayminus": (r.mean_difference - r.ci_low) * 1000},
                        hovertemplate="%{y}: %{x:+.3f}<extra></extra>")
    fig.add_vline(0, line={"color": MUTED, "dash": "dot", "width": 1})
    style(fig, "Ensembles and individual models: log-loss gain over uniform "
               "(x1000, right is better)", 640, "Gain x 1000, with 95% interval", None, True)
    return fig.update_yaxes(categoryorder="array", categoryarray=t.model.map(LABELS))


def null_histogram(random_baseline, benchmark):
    fig = go.Figure()
    # Bins hold a whole number of possible scores, or the bars look jagged.
    step = 3 / benchmark["test_draws"]
    for column, name, color in (("random_mean_matches", "One random ticket per draw", BLUE),
                                ("best_of_all_models", "Best of all models, by luck alone", ORANGE)):
        fig.add_histogram(x=random_baseline[column], name=name, marker_color=color, opacity=0.65,
                          histnorm="percent", xbins={"start": step / 6, "end": 3, "size": step},
                          hovertemplate="%{x}: %{y:.1f}%<extra></extra>")
    fig.add_vline(benchmark["best_mean_matches"], line={"color": INK, "width": 2},
                  annotation_text=f"Best model: {benchmark['best_mean_matches']:.3f}")
    fig.update_layout(barmode="overlay")
    return style(fig, "Best model against 10,000 random backtests", 420,
                 "Mean matches over the test period", "% of simulations", True)


def simulation_chart(simulation):
    fair, real = simulation[1:], simulation.iloc[0]
    fig = go.Figure(go.Histogram(x=fair.best_test_matches, marker_color=BLUE, xbins={"size": 0.03},
                                 hovertemplate="%{x}: %{y} datasets<extra></extra>"))
    fig.add_vline(real.best_test_matches, line={"color": INK, "width": 2},
                  annotation_text=f"Real data: {real.best_test_matches:.3f}")
    fig.add_vline(EXPECTED_MATCHES, line={"color": MUTED, "dash": "dot", "width": 1})
    fig.update_layout(bargap=0.04)
    return style(fig, f"Best model's test score on {len(fair)} simulated fair lotteries "
                      "(dotted: random)", 400, "Mean matches of the best model", "Datasets")


def ablation_chart(ablation):
    fig = go.Figure()
    groups = list(ablation.group_removed.unique())
    for k, ((name, r), color) in enumerate(zip(ablation.groupby("model"), SERIES)):
        fig.add_scatter(x=r.log_loss_increase * 1000,
                        y=[groups.index(g) + (k - 1) * 0.2 for g in r.group_removed],
                        customdata=r.group_removed, name=LABELS[name],
                        mode="markers", marker={"color": color, "size": 10},
                        error_x={"type": "data", "symmetric": False, "thickness": 1.5, "width": 0,
                                 "array": (r.ci_high - r.log_loss_increase) * 1000,
                                 "arrayminus": (r.log_loss_increase - r.ci_low) * 1000},
                        hovertemplate="%{customdata}: %{x:+.3f}<extra>" + LABELS[name] + "</extra>")
    fig.add_vline(0, line={"color": MUTED, "dash": "dot", "width": 1})
    style(fig, "Effect of removing a feature group (right: the group was helping)", 440,
          "Increase in log loss x 1000", None, True)
    return fig.update_yaxes(tickvals=list(range(len(groups))), ticktext=groups)


# --- Predictions -----------------------------------------------------------

def _matrix(probabilities, column):
    order = [m for m in LABELS if m in set(probabilities.model)]
    table = probabilities.pivot(index="model", columns="number", values=column).loc[order]
    return table, [LABELS[m] for m in order]


def pick_grid(probabilities):
    selected, labels = _matrix(probabilities, "selected")
    rank, _ = _matrix(probabilities, "rank")
    fig = heatmap(selected.astype(int).values, NUMBERS, labels,
                  "%{y}<br>Number %{x}, ranked %{customdata}", [[0, "#f5f5f5"], [1, BLUE]],
                  "Numbers picked by each model for the next draw", 600, "Number",
                  customdata=rank.values, showscale=False)
    return fig.update_yaxes(autorange="reversed").update_xaxes(dtick=1, tickfont={"size": 10})


def rank_heatmap(probabilities):
    rank, labels = _matrix(probabilities, "rank")
    prob, _ = _matrix(probabilities, "probability")
    fig = heatmap(rank.values, NUMBERS, labels,
                  "%{y}<br>Number %{x}: rank %{z}<br>calibrated probability %{customdata:.4f}",
                  SEQUENTIAL[::-1], "Rank of all 37 numbers by model (1 = highest score)", 600,
                  "Number", customdata=prob.values)
    return fig.update_yaxes(autorange="reversed").update_xaxes(dtick=1, tickfont={"size": 10})


def agreement_matrix(probabilities):
    selected, labels = _matrix(probabilities, "selected")
    s = selected.astype(int).values
    fig = heatmap(s @ s.T, labels, labels, "%{y} and %{x}<br>share %{z} of 7 numbers", SEQUENTIAL,
                  "Numbers shared between models' predictions (1.3 expected by chance)", 720,
                  zmin=0, zmax=7, texttemplate="%{z}")
    return fig.update_yaxes(autorange="reversed").update_xaxes(tickangle=-45)


def importance_chart(importance, model):
    rows = importance[importance.model == model]
    method = rows.method.iloc[0]
    rows = rows[rows.method == method].copy()
    rows = rows.reindex(rows.importance.abs().sort_values().index).tail(15)
    fig = go.Figure(go.Bar(x=rows.importance, y=rows.feature, orientation="h", marker_color=BLUE,
                           hovertemplate="%{y}: %{x:.5f}<extra></extra>"))
    return style(fig, f"{LABELS[model]}: {method}", 460)


def write_all(folder, draws, tests, comparison, predictions, performance, random_baseline,
              benchmark, simulation, ablation, probabilities, importance, highlight):
    figures = {
        "frequency_heatmap": frequency_heatmap(draws),
        "rolling_frequency": rolling_frequency_menu(draws),
        "pair_cooccurrence": cooccurrence_heatmap(draws),
        "interarrival_intervals": interarrival_histogram(draws),
        "randomness_tests": randomness_chart(tests),
        "leaderboard": leaderboard(comparison),
        "match_distribution": match_distribution(comparison),
        "performance_over_time": performance_over_time(predictions, highlight),
        "calibration": calibration_chart(predictions, highlight),
        "ensemble_vs_individual": gain_chart(performance),
        "random_baseline": null_histogram(random_baseline, benchmark),
        "fair_lottery_simulation": simulation_chart(simulation),
        "feature_ablation": ablation_chart(ablation),
        "prediction_comparison": pick_grid(probabilities),
        "number_ranks": rank_heatmap(probabilities),
        "model_agreement": agreement_matrix(probabilities),
    }
    for model in importance.model.unique():
        figures[f"importance_{model}"] = importance_chart(importance, model)
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.write_html(folder / f"{name}.html", include_plotlyjs="directory",
                       config={"displaylogo": False})
    return list(figures)
