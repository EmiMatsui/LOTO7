"""Random baseline, paired tests and multiple-comparison adjustment."""
import numpy as np
import pandas as pd
from scipy import stats

from src.config import N_NUMBERS, N_PICK
from src.data.load import simulate_fair

HYPER = stats.hypergeom(N_NUMBERS, N_PICK, N_PICK)
EXPECTED_MATCHES = float(HYPER.mean())          # 49/37
SD_MATCHES = float(HYPER.std())


def match_probabilities():
    return HYPER.pmf(np.arange(N_PICK + 1))


def random_baseline(n_draws, n_runs, seed):
    """Mean matches of n_runs random backtests, simulated ticket by ticket."""
    rng = np.random.default_rng(seed)
    ticket = simulate_fair(rng, n_draws)        # any fixed tickets: draws are fair
    # The dtype matters: 8-bit sums would overflow.
    out = [np.einsum("sti,ti->s", simulate_fair(rng, n_draws, min(200, n_runs - s)), ticket,
                     dtype=np.int64)
           for s in range(0, n_runs, 200)]
    return np.concatenate(out) / n_draws


def exact_p_total(total, n_draws):
    """P(random total matches >= total), by convolving the hypergeometric pmf."""
    pmf = np.array([1.0])
    for _ in range(n_draws):
        pmf = np.convolve(pmf, match_probabilities())
    return float(min(1.0, pmf[int(total):].sum()))


def adjust(p, method="holm"):
    p = np.asarray(p, dtype=float)
    order, n = np.argsort(p), len(p)
    out = np.empty(n)
    if method == "holm":
        out[order] = np.maximum.accumulate(p[order] * (n - np.arange(n)))
    else:
        scaled = p[order] * n / np.arange(1, n + 1)
        out[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return np.minimum(out, 1.0)


def bootstrap_ci(values, n, seed, level=0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return tuple(np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))


def paired_test(difference, n, seed):
    """One-sided sign-flip permutation p-value that the mean difference is > 0."""
    d = np.asarray(difference, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    signs = np.random.default_rng(seed).integers(0, 2, (n, len(d))) * 2 - 1
    null = (signs * d).mean(1)
    return float((np.sum(null >= d.mean() - 1e-12) + 1) / (n + 1))


def detectable_effect(n_draws, alpha=0.05, power=0.8):
    """Smallest true gain in mean matches that one test would usually detect."""
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return float(z * SD_MATCHES / np.sqrt(n_draws))


def best_of_many(picks, n, seed):
    """Null distribution of the best model's mean matches, given the real picks.

    Every model is scored on the same simulated fair draws, so overlap between
    the models' picks is taken into account.
    """
    rng = np.random.default_rng(seed)
    names = list(picks)
    n_draws = len(picks[names[0]])
    total = np.zeros((n, len(names)))
    onehot = np.zeros((len(names), n_draws, N_NUMBERS), dtype=np.float32)
    for m, name in enumerate(names):
        np.put_along_axis(onehot[m], picks[name] - 1, 1, axis=1)
    for t in range(n_draws):
        total += simulate_fair(rng, n).astype(np.float32) @ onehot[:, t].T
    return (total / n_draws).max(1)


def compare_models(records, cfg, seed):
    """Test every model against random and against historical frequency.

    records: name -> dict with per-draw arrays matches, log_loss, brier.
    """
    n, rows = cfg["bootstrap"], []
    uniform, frequency = records["uniform_random"], records["historical_frequency"]

    def add(family, name, test, diff, p):
        low, high = bootstrap_ci(diff, n, [seed, 7])
        sd = np.std(diff, ddof=1)
        rows.append({"family": family, "model": name, "test": test, "n": len(diff),
                     "mean_difference": float(np.mean(diff)), "ci_low": low, "ci_high": high,
                     "effect_size": float(np.mean(diff) / sd) if sd > 1e-12 else 0.0,
                     "p_value": p})

    for name, r in records.items():
        m = r["matches"]
        if name != "uniform_random":
            add("Matches vs theoretical random", name, "Exact hypergeometric convolution",
                m - EXPECTED_MATCHES, exact_p_total(m.sum(), len(m)))
            for key, label in (("log_loss", "Log loss vs uniform"),
                               ("brier", "Brier score vs uniform")):
                gain = uniform[key] - r[key]
                add(label, name, "Paired sign-flip permutation", gain,
                    paired_test(gain, n, [seed, 8]))
        if name not in ("uniform_random", "historical_frequency"):
            gain = m - frequency["matches"]
            add("Matches vs historical frequency", name, "Paired sign-flip permutation",
                gain.astype(float), paired_test(gain, n, [seed, 9]))
    table = pd.DataFrame(rows)
    for method in ("holm", "bh"):
        table[f"p_{method}"] = table.groupby("family")["p_value"].transform(
            lambda p: adjust(p, method))
    return table
