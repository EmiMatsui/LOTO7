"""Features for each (draw, number) pair, using only earlier draws.

build_features returns F with shape (T + 1, 37, K). F[t] describes draw t using
draws 0..t-1 and the scheduled date of draw t. F[T] is the next, unknown draw.
"""
import numpy as np

from src.config import BASE_RATE, N_NUMBERS

ROLLING = (5, 10, 20, 50, 100)
GROUPS = {
    "frequency": ["life_freq", *[f"freq_{w}" for w in ROLLING], "ewm_freq",
                  "short_minus_long"],
    "temporal": ["gap", "mean_gap", "gap_ratio", "streak", "lag_1", "lag_2", "lag_3"],
    "relationship": ["follow_rate", "pair_lift_prev", "history_corr_prev",
                     "neighbour_prev", "prev_overlap"],
    "bonus": ["bonus_prev", "bonus_freq_20"],
    "calendar": ["month_sin", "month_cos"],
    "number": ["number_value"],
}
FEATURES = [name for names in GROUPS.values() for name in names]
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}


def feature_columns(dropped_groups=()):
    return [i for i, f in enumerate(FEATURES) if GROUP_OF[f] not in dropped_groups]


def _rolling(cumulative, window):
    t = np.arange(len(cumulative))
    start = np.maximum(t - window, 0)
    used = (t - start)[:, None]
    return np.where(used > 0, (cumulative - cumulative[start]) / np.maximum(used, 1),
                    BASE_RATE)


def build_features(Y, B, dates, ewm_halflife=20.0, smoothing=50.0):
    T = len(Y)
    if len(dates) != T + 1:
        raise ValueError("dates must include the draw to be predicted")
    Y, B = Y.astype(float), B.astype(float)
    f = {}
    cum = np.vstack([np.zeros(N_NUMBERS), Y.cumsum(0)])
    f["life_freq"] = _rolling(cum, T + 1)
    for w in ROLLING:
        f[f"freq_{w}"] = _rolling(cum, w)
    f["short_minus_long"] = f["freq_10"] - f["life_freq"]
    f["bonus_freq_20"] = _rolling(np.vstack([np.zeros(N_NUMBERS), B.cumsum(0)]), 20)

    looped = ["ewm_freq", "gap", "mean_gap", "streak", "follow_rate",
              "pair_lift_prev", "history_corr_prev", "neighbour_prev", "prev_overlap"]
    for name in looped:
        f[name] = np.zeros((T + 1, N_NUMBERS))
    for lag in (1, 2, 3):
        f[f"lag_{lag}"] = np.vstack([np.zeros((lag, N_NUMBERS)), Y])[:T + 1]
    f["bonus_prev"] = np.vstack([np.zeros(N_NUMBERS), B])

    decay = 0.5 ** (1 / ewm_halflife)
    num, den = np.full(N_NUMBERS, BASE_RATE), 1.0
    first, last = np.full(N_NUMBERS, -1), np.full(N_NUMBERS, -1)
    streak = np.zeros(N_NUMBERS)
    together = np.zeros((N_NUMBERS, N_NUMBERS))   # i and j in the same draw
    follows = np.zeros((N_NUMBERS, N_NUMBERS))    # j in one draw, i in the next
    for t in range(T + 1):
        # State here depends on draws 0..t-1 only.
        count = cum[t]
        f["ewm_freq"][t] = num / den
        f["gap"][t] = t - last
        f["mean_gap"][t] = np.where(count > 1, (last - first) / np.maximum(count - 1, 1),
                                    1 / BASE_RATE)
        f["streak"][t] = streak
        if t > 0:
            prev = Y[t - 1] == 1
            rate = f["life_freq"][t]
            # Previous-draw numbers have been followed by a draw count - 1 times.
            seen = (count[prev] - 1)[:, None]
            f["follow_rate"][t] = ((follows[prev] + smoothing * BASE_RATE)
                                   / (seen + smoothing)).mean(0)
            others = prev[:, None] & ~np.eye(N_NUMBERS, dtype=bool)
            n_others = others.sum(0)
            joint = together / t
            expected = np.outer(rate, rate)
            lift = (together + smoothing * 0.03) / (expected * t + smoothing * 0.03)
            sd = np.sqrt(np.maximum(rate * (1 - rate), 1e-9))
            corr = (joint - expected) / np.outer(sd, sd)
            f["pair_lift_prev"][t] = (lift * others).sum(0) / n_others
            f["history_corr_prev"][t] = (corr * others).sum(0) / n_others
            f["neighbour_prev"][t, 1:] += prev[:-1]
            f["neighbour_prev"][t, :-1] += prev[1:]
            if t > 1:
                f["prev_overlap"][t] = Y[t - 1] @ Y[t - 2]
        if t < T:
            now = Y[t]
            num, den = num * decay + now, den * decay + 1
            first = np.where((first < 0) & (now == 1), t, first)
            last = np.where(now == 1, t, last)
            streak = np.where(now == 1, streak + 1, 0)
            together += np.outer(now, now)
            if t > 0:
                follows += np.outer(Y[t - 1], now)
    f["gap_ratio"] = f["gap"] / np.maximum(f["mean_gap"], 1)
    month = (np.asarray(dates).astype("datetime64[M]").astype(int) % 12) * 2 * np.pi / 12
    f["month_sin"] = np.repeat(np.sin(month)[:, None], N_NUMBERS, 1)
    f["month_cos"] = np.repeat(np.cos(month)[:, None], N_NUMBERS, 1)
    f["number_value"] = np.tile(np.arange(1, N_NUMBERS + 1) / N_NUMBERS, (T + 1, 1))
    return np.stack([f[name] for name in FEATURES], axis=-1).astype(np.float32)
