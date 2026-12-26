"""Tests on simulated fair draws; no results files are needed."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data.load import detect_columns, load_draws, multi_hot, next_draw_date, simulate_fair
from src.data.split import chronological_split
from src.ensembles.combine import apply_ensembles, fit_ensembles
from src.evaluation import metrics
from src.evaluation.probability import calibrate, fit_slope, pick_all, project, rank_numbers
from src.evaluation.walkforward import walk_forward
from src.features.build import FEATURES, build_features, feature_columns
from src.models.base import Context
from src.models.registry import MODELS
from src.statistics import significance as sig

T, CUT = 260, 230
SETTINGS = {"rrf_k": 60, "stacking_C": 0.01, "diversity_penalty": 0.002,
            "diversity_min": 3, "diversity_max": 6}


def context(Y, B):
    dates = np.datetime64("2015-01-02") + 7 * np.arange(len(Y) + 1)
    return Context(Y, build_features(Y, B, dates), 100, feature_columns())


@pytest.fixture(scope="module")
def draws():
    rng = np.random.default_rng(0)
    return simulate_fair(rng, T), simulate_fair(rng, T, picks=2)


@pytest.fixture(scope="module")
def ctx(draws):
    return context(*draws)


def write_csv(path, rows):
    names = ["draw_no", "draw_date", *[f"n{i}" for i in range(1, 8)], "b1", "b2"]
    pd.DataFrame(rows, columns=names).to_csv(path, index=False)
    return path


GOOD = [[2, "2020-01-17", 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, "2020-01-10", 9, 12, 20, 31, 35, 36, 37, 1, 2]]


# --- Dataset ---------------------------------------------------------------

def test_draws_are_sorted_and_encoded(tmp_path):
    d = load_draws(write_csv(tmp_path / "a.csv", GOOD))
    assert list(d.df.draw_no) == [1, 2]
    assert (d.Y.sum(1) == 7).all() and (d.B.sum(1) == 2).all()
    assert list(np.flatnonzero(d.Y[1]) + 1) == [1, 2, 3, 4, 5, 6, 7]


def test_excel_matches_csv(tmp_path):
    csv = load_draws(write_csv(tmp_path / "a.csv", GOOD))
    pd.read_csv(tmp_path / "a.csv").to_excel(tmp_path / "a.xlsx", index=False)
    assert (load_draws(tmp_path / "a.xlsx").Y == csv.Y).all()


@pytest.mark.parametrize("row,reason", [
    ([3, "2020-01-24", 0, 2, 3, 4, 5, 6, 7, 8, 9], "number_out_of_range"),
    ([3, "2020-01-24", 1, 2, 3, 4, 5, 6, 38, 8, 9], "number_out_of_range"),
    ([3, "2020-01-24", 1, 1, 3, 4, 5, 6, 7, 8, 9], "repeated_number"),
    ([3, "2020-01-24", 1, 2, 3, 4, 5, 6, 7, 7, 9], "repeated_number"),
    ([3, "2020-01-24", None, 2, 3, 4, 5, 6, 7, 8, 9], "missing_value"),
    ([2, "2020-01-24", 1, 2, 3, 4, 5, 6, 7, 8, 9], "duplicated_draw_number")])
def test_bad_rows_are_excluded_and_reported(tmp_path, row, reason):
    d = load_draws(write_csv(tmp_path / "a.csv", GOOD + [row]))
    assert len(d) == 2 and d.quality["excluded_rows"][reason] == [4]


def test_multi_hot_rejects_invalid_numbers():
    for bad in ([[0, 1]], [[38, 1]], [[5, 5]]):
        with pytest.raises(ValueError):
            multi_hot(bad)


def test_japanese_columns_are_detected():
    cols = detect_columns(["抽選回", "抽選日", *[f"本数字{i}" for i in range(1, 8)],
                           "ボーナス数字1", "ボーナス数字2"])
    assert cols["draw"] == "抽選回" and len(cols["main"]) == 7 and len(cols["bonus"]) == 2


def test_next_draw_skips_new_year():
    day = lambda s: pd.Timestamp(s).date()
    assert next_draw_date(day("2020-12-25")) == day("2021-01-08")
    assert next_draw_date(day("2022-12-30")) == day("2023-01-06")


def test_split_is_chronological_and_complete():
    s = chronological_split(709)
    assert 0 < s.tune_start < s.train_end < s.val_end < s.total == 709
    assert s.validation[-1] + 1 == s.test[0]


# --- Features and leakage --------------------------------------------------

def test_feature_values(draws, ctx):
    Y, t, i = draws[0], 200, 11
    seen = np.flatnonzero(Y[:t, i])
    value = dict(zip(FEATURES, ctx.F[t, i]))
    assert value["gap"] == t - seen[-1]
    assert value["life_freq"] == pytest.approx(Y[:t, i].mean())
    assert value["freq_10"] == pytest.approx(Y[t - 10:t, i].mean())
    assert value["mean_gap"] == pytest.approx(np.diff(seen).mean(), rel=1e-5)
    assert [value["lag_1"], value["lag_2"]] == [Y[t - 1, i], Y[t - 2, i]]
    assert value["prev_overlap"] == Y[t - 1] @ Y[t - 2]


def test_follow_rate_against_direct_count(draws, ctx):
    Y, t, i, k = draws[0].astype(float), 150, 5, 50
    prev = np.flatnonzero(Y[t - 1])
    rate = [(Y[1:t, i][Y[:t - 1, j] == 1].sum() + k * 7 / 37) / (Y[:t - 1, j].sum() + k)
            for j in prev]
    assert ctx.F[t, i, FEATURES.index("follow_rate")] == pytest.approx(np.mean(rate), rel=1e-5)


@pytest.fixture(scope="module")
def altered(draws):
    """The same history up to CUT, and different draws from CUT onwards."""
    rng = np.random.default_rng(99)
    Y, B = draws[0].copy(), draws[1].copy()
    Y[CUT:], B[CUT:] = simulate_fair(rng, T - CUT), simulate_fair(rng, T - CUT, picks=2)
    return context(Y, B)


def test_features_ignore_the_target_and_later_draws(ctx, altered):
    assert np.array_equal(ctx.F[:CUT + 1], altered.F[:CUT + 1])
    assert not np.array_equal(ctx.F[CUT + 1], altered.F[CUT + 1])


@pytest.mark.parametrize("name", MODELS)
def test_model_output_leakage_and_reproducibility(name, ctx, altered):
    targets = [CUT - 1, CUT]
    first = walk_forward(name, {}, ctx, targets, seed=3)["logits"]
    assert first.shape == (2, 37) and np.isfinite(first).all()
    # Changing draw CUT and everything after must not change the prediction of
    # draw CUT; a second identical run must reproduce the first.
    assert np.array_equal(first, walk_forward(name, {}, altered, targets, seed=3)["logits"])
    prob = project(first)
    assert ((prob > 0) & (prob < 1)).all() and np.allclose(prob.sum(1), 7)
    for t, row in zip(targets, first):
        assert sorted(rank_numbers(row, name, 3, t)) == list(range(1, 38))
    picks = pick_all(first, name, 3, targets)
    assert picks.shape == (2, 7) and all(len(set(p)) == 7 for p in picks)


# --- Probabilities and ensembles -------------------------------------------

def test_calibration():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(400, 37))
    assert np.allclose(calibrate(logits, 0), 7 / 37)
    assert np.allclose(project(logits * 20).sum(1), 7)
    noise = simulate_fair(rng, 400)
    assert fit_slope(logits, noise) < 0.15
    truth = (np.argsort(np.argsort(-logits, 1), 1) < 7).astype(int)
    assert fit_slope(logits, truth) > 1


@pytest.fixture(scope="module")
def ensemble_inputs():
    rng = np.random.default_rng(5)
    Y = simulate_fair(rng, 100)
    logits = {n: rng.normal(size=(100, 37)) * 0.3 for n in ("a", "b", "c", "d")}
    logits["good"] = Y * 1.0 + rng.normal(size=(100, 37)) * 0.3
    logits["uniform_random"] = np.zeros((100, 37))
    return logits, Y


def test_ensembles(ensemble_inputs):
    logits, Y = ensemble_inputs
    settings = fit_ensembles(logits, Y, SETTINGS)
    out = apply_ensembles(settings, logits)
    assert len(out) == 5 and all(v.shape == (100, 37) for v in out.values())
    weights = settings["performance_weighted"]["weights"]
    assert sum(weights.values()) == pytest.approx(1) and min(weights.values()) >= 0
    assert max(weights, key=weights.get) == "good"
    assert "good" in settings["diversity_aware"]["weights"]
    coefficients = settings["stacking"]["coefficients"]
    assert max(coefficients, key=coefficients.get) == "good"
    average = np.mean([project(logits[m]) for m in "abcd"] + [project(logits["good"])], axis=0)
    assert np.allclose(project(out["equal_weight"]), average, atol=1e-6)


def test_uniform_can_win_the_weighting():
    rng = np.random.default_rng(6)
    Y = simulate_fair(rng, 300)
    logits = {"bad": rng.normal(size=(300, 37)) * 2, "uniform_random": np.zeros((300, 37))}
    logits["worse"] = -2.0 * Y
    weights = fit_ensembles(logits, Y, SETTINGS)["performance_weighted"]["weights"]
    assert weights["uniform_random"] > 0.9


# --- Metrics and statistics ------------------------------------------------

def test_metrics():
    Y = multi_hot([[1, 2, 3, 4, 5, 6, 7]] * 2)
    picks = np.array([[1, 2, 3, 4, 5, 6, 7], [5, 6, 7, 8, 9, 10, 11]])
    prob = np.full((2, 37), 7 / 37)
    s = metrics.summarise(picks, np.zeros((2, 37)), prob, Y)
    assert list(metrics.matches(picks, Y)) == [7, 3]
    assert s["precision_at_7"] == s["recall_at_7"] == pytest.approx(5 / 7)
    assert s["jaccard"] == pytest.approx((1 + 3 / 11) / 2)
    assert s["pct_exact_7"] == 50 and s["pct_3_plus"] == 100 and s["auroc"] == 0.5
    assert s["brier"] == pytest.approx(7 / 37 * 30 / 37)
    assert s["calibration_error"] == pytest.approx(0)


def test_random_baseline():
    p = sig.match_probabilities()
    assert p.sum() == pytest.approx(1) and p @ np.arange(8) == pytest.approx(49 / 37)
    assert p[7] == pytest.approx(1 / 10295472)
    runs = sig.random_baseline(107, 2000, 1)
    assert runs.mean() == pytest.approx(49 / 37, abs=0.01)
    assert runs.std() == pytest.approx(sig.SD_MATCHES / np.sqrt(107), rel=0.1)
    assert sig.exact_p_total(0, 107) == pytest.approx(1)
    assert sig.exact_p_total(150, 107) == pytest.approx((runs * 107 >= 150 - 1e-6).mean(), abs=0.04)


def test_p_value_adjustment():
    p = [0.01, 0.04, 0.03, 0.5]
    assert np.allclose(sig.adjust(p, "holm"), [0.04, 0.09, 0.09, 0.5])
    assert np.allclose(sig.adjust(p, "bh"), stats.false_discovery_control(p))


def test_paired_test_detects_only_real_gains():
    rng = np.random.default_rng(2)
    assert sig.paired_test(rng.normal(0.5, 1, 200), 2000, 1) < 0.01
    assert sig.paired_test(rng.normal(-0.5, 1, 200), 2000, 1) > 0.9
    assert sig.paired_test(np.zeros(50), 2000, 1) == 1


def test_a_planted_signal_is_found():
    """The pipeline must be able to detect a biased lottery, not just fail to."""
    rng = np.random.default_rng(4)
    weights = np.ones(37)
    weights[:7] = 4
    Y = np.zeros((T, 37), dtype=np.int8)
    for row in Y:
        row[rng.choice(37, 7, replace=False, p=weights / weights.sum())] = 1
    ctx = context(Y, simulate_fair(rng, T, picks=2))
    targets = range(200, T)
    for name in ("historical_frequency", "logistic_regression", "lightgbm"):
        logits = walk_forward(name, {}, ctx, targets, 1, refit_every=20)["logits"]
        hits = metrics.matches(pick_all(logits, name, 1, targets), Y[200:])
        assert sig.exact_p_total(hits.sum(), len(hits)) < 0.001, name
