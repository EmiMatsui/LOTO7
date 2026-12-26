"""Tests of whether the draws look fair, checked against simulated fair draws."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import BASE_RATE, N_NUMBERS, N_PICK
from src.data.load import simulate_fair
from src.statistics.significance import adjust

TRIPLES = np.array(list(combinations(range(N_PICK), 3)))
PAIR_INDEX = np.triu_indices(N_NUMBERS, 1)
LAGS = range(1, 11)


def number_lists(Y):
    return np.nonzero(Y)[1].reshape(-1, N_PICK)


def triplet_counts(numbers):
    a, b, c = (numbers[:, TRIPLES[:, k]] for k in range(3))
    return np.bincount((a * N_NUMBERS ** 2 + b * N_NUMBERS + c).ravel(),
                       minlength=N_NUMBERS ** 3)


def runs_z(Y):
    """Wald-Wolfowitz z for each number's appear/absent sequence."""
    n, ones = len(Y), Y.sum(0).astype(float)
    zeros = n - ones
    runs = 1 + (Y[1:] != Y[:-1]).sum(0)
    mean = 1 + 2 * ones * zeros / n
    var = (mean - 1) * (mean - 2) / (n - 1)
    return (runs - mean) / np.sqrt(np.maximum(var, 1e-9))


def lag_z(Y):
    """Autocorrelation times sqrt(n), for each lag and number."""
    X = Y - Y.mean(0)
    var = (X ** 2).sum(0)
    return np.stack([(X[k:] * X[:-k]).sum(0) / var * np.sqrt(len(Y)) for k in LAGS])


def global_statistics(Y):
    """Whole-history statistics; each is compared with simulated fair histories."""
    T = len(Y)
    Yf = Y.astype(np.float32)
    counts = Yf.sum(0)
    numbers = number_lists(Y)
    expected = T * BASE_RATE
    # Seven numbers are drawn without replacement, so rescale to chi2(36).
    chi2 = ((counts - expected) ** 2 / expected).sum() * 36 / 30
    pairs = (Yf.T @ Yf)[PAIR_INDEX]
    pair_expected = T * 7 * 6 / (37 * 36)
    half = T // 2
    first, second = Yf[:half].mean(0), Yf[half:].mean(0)
    overlap = (Yf[1:] * Yf[:-1]).sum(1)
    follow = Yf[:-1].T @ Yf[1:]
    return {
        "Number frequencies (chi-squared)": chi2,
        "Largest number count": counts.max(),
        "Smallest number count": counts.min(),
        "Pair co-occurrence spread": ((pairs - pair_expected) ** 2 / pair_expected).sum(),
        "Largest pair count": pairs.max(),
        "Largest triplet count": triplet_counts(numbers).max(),
        "First half vs second half drift": ((first - second) ** 2).sum() * T,
        "Autocorrelation, lags 1-10 (sum of squares)": (lag_z(Yf) ** 2).sum(),
        "Runs tests (sum of squared z)": (runs_z(Y) ** 2).sum(),
        "Draw-to-draw transitions": ((follow - (T - 1) * BASE_RATE ** 2) ** 2).sum(),
        "Mean overlap with previous draw": overlap.mean(),
        "Mean sum of numbers": (numbers + 1).sum(1).mean(),
        "Variance of sum of numbers": (numbers + 1).sum(1).var(),
        "Mean count of odd numbers": (numbers % 2 == 0).sum(1).mean(),
        "Mean count of low numbers (1-18)": (numbers < 18).sum(1).mean(),
        "Mean count of consecutive pairs": (np.diff(numbers, axis=1) == 1).sum(1).mean(),
        "Mean range": (numbers[:, -1] - numbers[:, 0]).mean(),
        "Mean standard deviation": numbers.std(1).mean(),
    }


UPPER_TAIL = {"Number frequencies (chi-squared)", "Pair co-occurrence spread",
              "First half vs second half drift", "Draw-to-draw transitions",
              "Autocorrelation, lags 1-10 (sum of squares)",
              "Runs tests (sum of squared z)", "Largest number count",
              "Largest pair count", "Largest triplet count"}


def simulate_statistics(T, n, seed, batch=100):
    rng = np.random.default_rng(seed)
    rows = []
    for start in range(0, n, batch):
        rows += [global_statistics(Y) for Y in simulate_fair(rng, T, min(batch, n - start))]
    return pd.DataFrame(rows)


def mc_p(value, null, upper):
    null = np.asarray(null, dtype=float)
    tol = 1e-9 * max(1.0, abs(value))
    above = (np.sum(null >= value - tol) + 1) / (len(null) + 1)
    below = (np.sum(null <= value + tol) + 1) / (len(null) + 1)
    return above if upper else min(1.0, 2 * min(above, below))


def randomness_tests(draws, simulated, seed, n_permutations=2000):
    """One row per test, with Holm and BH adjustment within each family."""
    Y, T = draws.Y, len(draws)
    rows = []

    def add(family, test, statistic, p, expected=np.nan, method=""):
        rows.append({"family": family, "test": test, "statistic": float(statistic),
                     "expected_if_fair": float(expected), "p_value": float(p),
                     "method": method})

    n_sims = len(simulated)
    for name, value in global_statistics(Y).items():
        add("Whole history", name, value,
            mc_p(value, simulated[name], name in UPPER_TAIL), simulated[name].mean(),
            f"{n_sims:,} simulated fair histories")
    overlap = np.bincount((Y[1:] * Y[:-1]).sum(1), minlength=8)
    fair = stats.hypergeom(37, 7, 7).pmf(np.arange(8)) * (T - 1)
    seen = np.append(overlap[:4], overlap[4:].sum())
    exp = np.append(fair[:4], fair[4:].sum())
    add("Whole history", "Distribution of overlap with previous draw",
        *stats.chisquare(seen, exp), 4, "Chi-squared against hypergeometric")

    rng = np.random.default_rng([seed, 1])
    if draws.B.any():
        count = draws.B.sum(0)
        rate = 2 * T / 37
        chi2 = ((count - rate) ** 2 / rate).sum() * 36 / 35
        add("Whole history", "Bonus number frequencies (chi-squared)", chi2,
            stats.chi2.sf(chi2, 36), 36, "Chi-squared, without-replacement scaling")
    if "ball_set" in draws.df:
        codes = pd.factorize(draws.df["ball_set"])[0]
        onehot = np.eye(codes.max() + 1)[codes]
        size = onehot.sum(0)[:, None]

        def spread(order):
            return ((onehot[order].T @ Y - size * Y.mean(0)) ** 2 / size).sum()

        null = [spread(rng.permutation(T)) for _ in range(n_permutations)]
        value = spread(np.arange(T))
        add("Whole history", "Numbers differ between ball sets", value,
            mc_p(value, null, True), np.mean(null), f"{n_permutations:,} permutations")

    counts = Y.sum(0)
    for i in range(N_NUMBERS):
        p = stats.binomtest(int(counts[i]), T, BASE_RATE).pvalue
        add("Frequency of each number", f"Number {i + 1}", counts[i], p, T * BASE_RATE,
            "Exact binomial")
    for i, z in enumerate(runs_z(Y)):
        add("Runs test of each number", f"Number {i + 1}", z, 2 * stats.norm.sf(abs(z)), 0,
            "Wald-Wolfowitz z")
    for lag, row in zip(LAGS, lag_z(Y.astype(float))):
        for i, z in enumerate(row):
            add("Autocorrelation of each number and lag", f"Number {i + 1}, lag {lag}", z,
                2 * stats.norm.sf(abs(z)), 0, "Autocorrelation x sqrt(n)")

    table = pd.DataFrame(rows)
    for method in ("holm", "bh"):
        table[f"p_{method}"] = table.groupby("family")["p_value"].transform(
            lambda p: adjust(p, method))
    return table


def chi2_validation(simulated):
    """False-positive rate of the chi-squared test on fair data, at 5%."""
    value = simulated["Number frequencies (chi-squared)"]
    return {"scaled_chi2_false_positive_rate": float((stats.chi2.sf(value, 36) < 0.05).mean()),
            "unscaled_chi2_false_positive_rate":
                float((stats.chi2.sf(value * 30 / 36, 36) < 0.05).mean()),
            "nominal_rate": 0.05, "simulations": len(value)}
