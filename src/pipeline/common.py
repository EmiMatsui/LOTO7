"""Helpers shared by the pipeline stages."""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import N_NUMBERS, load_config, per_model
from src.data.load import load_draws
from src.data.split import chronological_split
from src.evaluation import metrics
from src.evaluation.probability import calibrate, pick_all
from src.evaluation.walkforward import walk_forward
from src.features.build import build_features, feature_columns
from src.models.base import Context
from src.models.registry import MODELS

PICK_COLUMNS = [f"pick_{i}" for i in range(1, 8)]
PROB_COLUMNS = [f"p{i:02d}" for i in range(1, N_NUMBERS + 1)]


def stage(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path, help="CSV or Excel file of draws")
    parser.add_argument("--out", type=Path, help="write results/ and models/ under this folder")
    args = parser.parse_args()
    return load_config(args.config, args.data, args.out)


def load(cfg, dropped_groups=()):
    draws = load_draws(cfg["data"]["path"], cfg["data"]["columns"])
    ctx = Context(draws.Y, build_features(draws.Y, draws.B, draws.dates), cfg["warmup"],
                  feature_columns(dropped_groups))
    split = chronological_split(len(draws), cfg["split"]["train"], cfg["split"]["validation"])
    return draws, ctx, split


def parallel(cfg, function, jobs):
    return Parallel(n_jobs=cfg["workers"])(delayed(function)(*job) for job in jobs)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), "utf-8")


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def load_frozen(cfg, draws):
    path = cfg["paths"]["results"] / "frozen_methodology.json"
    if not path.exists():
        sys.exit("Run `python -m src.pipeline.train` first.")
    frozen = read_json(path)
    if frozen["data_sha256"] != draws.sha256:
        sys.exit("The dataset has changed since training. Run the train stage again.")
    return frozen


def walk_all(cfg, ctx, params, targets, names=None, multiplier=1):
    """Walk every model over the same target draws, slowest models first."""
    names = list(names or MODELS)
    slow = ["random_forest", "mlp", "extra_trees", "lstm", "gru", "transformer", "svm"]
    order = sorted(names, key=lambda n: slow.index(n) if n in slow else len(slow))
    results = parallel(cfg, walk_forward, [
        (n, params.get(n, {}), ctx, list(targets), cfg["seed"],
         per_model(cfg["refit_every"], n) * multiplier) for n in order])
    found = dict(zip(order, results))
    return {n: found[n] for n in names}


def evaluate(logits, slopes, Y, targets, seed):
    """Picks, calibrated probabilities, per-draw records and summaries."""
    out = {}
    for name, scores in logits.items():
        picks = pick_all(scores, name, seed, targets)
        prob = calibrate(scores, slopes[name])
        out[name] = {"picks": picks, "prob": prob, "logits": scores,
                     "matches": metrics.matches(picks, Y),
                     "log_loss": metrics.log_loss(prob, Y), "brier": metrics.brier(prob, Y),
                     "summary": metrics.summarise(picks, scores, prob, Y)}
    return out


def prediction_frame(evaluated, draws, targets, phase, cfg):
    frames = []
    targets = np.asarray(list(targets))
    for name, r in evaluated.items():
        frame = pd.DataFrame({
            "phase": phase, "model": name,
            "draw_no": draws.df["draw_no"].to_numpy()[targets],
            "draw_date": draws.dates[targets],
            "training_cutoff": draws.dates[targets - 1],
            "actual": [" ".join(map(str, np.flatnonzero(y) + 1)) for y in draws.Y[targets]],
            "matches": r["matches"], "log_loss": r["log_loss"], "brier": r["brier"],
            "seed": cfg["seed"], "generated_at": now()})
        frames.append(pd.concat([frame, pd.DataFrame(r["picks"], columns=PICK_COLUMNS),
                                 pd.DataFrame(r["prob"], columns=PROB_COLUMNS).round(6)], axis=1))
    return pd.concat(frames, ignore_index=True)
