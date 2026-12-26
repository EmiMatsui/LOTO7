"""Load CSV/Excel draws, check them, and encode them as 37-dim binary vectors."""
from __future__ import annotations

import datetime as dt
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import N_NUMBERS, N_PICK

PATTERNS = {
    "draw": r"draw_?no|draw(_?number)?|抽選回|回別|回号|開催回|回",
    "date": r"draw_?date|date|抽選日|日付",
    "main": r"(?:n|main_?|number_?|num_?|本数字|第)([1-7])(?:数字)?",
    "bonus": r"(?:b|bonus_?|ボーナス数字|bonus数字)([12])",
}


@dataclass
class Draws:
    df: pd.DataFrame       # draw_no, draw_date, n1..n7, b1, b2, extra columns
    Y: np.ndarray          # (T, 37) main numbers
    B: np.ndarray          # (T, 37) bonus numbers; all zero if unavailable
    dates: np.ndarray      # (T + 1,) draw dates, ending with the expected next one
    quality: dict
    sha256: str

    def __len__(self):
        return len(self.Y)


def detect_columns(columns):
    found = {"draw": None, "date": None, "main": {}, "bonus": {}}
    for column in columns:
        name = str(column).strip().lower()
        for role, pattern in PATTERNS.items():
            match = re.fullmatch(pattern, name)
            if not match:
                continue
            if role in ("main", "bonus"):
                found[role][int(match.group(1))] = column
            elif found[role] is None:
                found[role] = column
            break
    found["main"] = [found["main"][k] for k in sorted(found["main"])]
    found["bonus"] = [found["bonus"][k] for k in sorted(found["bonus"])]
    return found


def multi_hot(numbers):
    """(T, k) numbers in 1..37 -> (T, 37) zeros and ones."""
    numbers = np.asarray(numbers, dtype=int)
    if numbers.size and (numbers.min() < 1 or numbers.max() > N_NUMBERS):
        raise ValueError("numbers must be between 1 and 37")
    out = np.zeros((len(numbers), N_NUMBERS), dtype=np.int8)
    out[np.arange(len(numbers))[:, None], numbers - 1] = 1
    if (out.sum(1) != numbers.shape[1]).any():
        raise ValueError("numbers within a draw must be unique")
    return out


def next_draw_date(last):
    """Expected next draw: a week later, skipping the New Year break.

    In this dataset no draw has ever fallen between 31 December and 3 January.
    """
    date = last + dt.timedelta(days=7)
    while (date.month, date.day) in {(12, 31), (1, 1), (1, 2), (1, 3)}:
        date += dt.timedelta(days=7)
    return date


def load_draws(path, columns=None) -> Draws:
    path = Path(path)
    excel = path.suffix.lower() in (".xlsx", ".xls", ".xlsm")
    raw = pd.read_excel(path) if excel else pd.read_csv(path)
    cols = columns or detect_columns(raw.columns)
    if not cols["draw"] or not cols["date"] or len(cols["main"]) != N_PICK:
        raise ValueError(f"could not find draw, date and seven main columns: {cols}")

    has_bonus = len(cols["bonus"]) == 2
    names = [f"n{i}" for i in range(1, 8)] + (["b1", "b2"] if has_bonus else [])
    source = cols["main"] + (cols["bonus"] if has_bonus else [])
    renamed = dict(zip([cols["draw"], cols["date"], *source],
                       ["draw_no", "draw_date", *names]))
    df = raw.rename(columns=renamed)
    df["draw_date"] = pd.to_datetime(df["draw_date"], errors="coerce")
    for name in ["draw_no", *names]:
        df[name] = pd.to_numeric(df[name], errors="coerce")

    # Rows that cannot be used are excluded and reported, never repaired.
    values = df[names]
    checks = {
        "missing_value": df[["draw_no", "draw_date", *names]].isna().any(axis=1),
        "number_out_of_range": ((values < 1) | (values > N_NUMBERS)).any(axis=1),
        "not_a_whole_number": (values % 1 != 0).any(axis=1) & values.notna().all(axis=1),
        "repeated_number": values.nunique(axis=1).lt(len(names)) & values.notna().all(axis=1),
        "duplicated_draw_number": df["draw_no"].duplicated(keep="first"),
        "duplicated_date": df["draw_date"].duplicated(keep="first"),
    }
    bad = np.logical_or.reduce([c.to_numpy() for c in checks.values()])
    clean = df[~bad].sort_values(["draw_date", "draw_no"]).reset_index(drop=True)
    clean = clean.astype({n: int for n in ["draw_no", *names]})
    dates = [d.date() for d in clean["draw_date"]]
    gaps = clean["draw_date"].diff().dt.days
    numbers = set(clean["draw_no"])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    quality = {
        "file": path.name,
        "sha256": sha,
        "rows_in_file": len(raw),
        "rows_used": len(clean),
        "columns_detected": {k: v for k, v in cols.items()},
        "first_draw": int(clean["draw_no"].iloc[0]),
        "last_draw": int(clean["draw_no"].iloc[-1]),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
        "excluded_rows": {k: [int(i) + 2 for i in np.flatnonzero(c)]
                          for k, c in checks.items()},
        "missing_draw_numbers": sorted(set(range(min(numbers), max(numbers) + 1)) - numbers),
        "draw_numbers_follow_dates": bool(clean["draw_no"].is_monotonic_increasing),
        "gaps_other_than_7_days": [
            {"draw_no": int(n), "days": int(g)}
            for n, g in zip(clean["draw_no"][1:], gaps[1:]) if g != 7],
        "empty_values_by_column": {k: int(v) for k, v in raw.isna().sum().items() if v},
        "bonus_available": has_bonus,
    }
    Y = multi_hot(clean[names[:7]])
    B = multi_hot(clean[["b1", "b2"]]) if has_bonus else np.zeros_like(Y)
    all_dates = np.array([*dates, next_draw_date(dates[-1])], dtype="datetime64[D]")
    return Draws(clean, Y, B, all_dates, quality, sha)


def simulate_fair(rng, n_draws, n_sims=None, picks=N_PICK):
    """Fair draws without replacement as binary vectors (n_sims, T, 37)."""
    shape = (n_sims or 1, n_draws, N_NUMBERS)
    order = np.argpartition(rng.random(shape, dtype=np.float32), picks, axis=-1)
    out = np.zeros(shape, dtype=np.int8)
    np.put_along_axis(out, order[..., :picks], 1, axis=-1)
    return out if n_sims else out[0]
