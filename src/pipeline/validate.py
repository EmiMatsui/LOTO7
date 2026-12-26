"""Stage 1: data quality, exploratory tables and randomness tests."""
import numpy as np

from src.pipeline.common import load, parallel, stage, write_json
from src.statistics.randomness import chi2_validation, randomness_tests, simulate_statistics


def main():
    import pandas as pd
    cfg = stage(__doc__)
    draws, _, split = load(cfg)
    results = cfg["paths"]["results"]
    draws.quality["split"] = {
        name: {"draws": len(r), "from": str(draws.dates[r[0]]), "to": str(draws.dates[r[-1]])}
        for name, r in (("training", range(split.train_end)),
                        ("validation", split.validation), ("test", split.test))}
    write_json(results / "data_quality_report.json", draws.quality)

    n, workers = cfg["randomness"]["simulations"], cfg["workers"]
    sizes = [len(part) for part in np.array_split(np.arange(n), workers)]
    simulated = pd.concat(parallel(cfg, simulate_statistics, [
        (len(draws), size, [cfg["seed"], 50, k]) for k, size in enumerate(sizes)]))
    tests = randomness_tests(draws, simulated, cfg["seed"])
    tests.to_csv(results / "randomness_tests.csv", index=False)
    write_json(results / "chi2_validation.json", chi2_validation(simulated))
    alpha = cfg["evaluation"]["alpha"]
    print(f"{len(draws)} draws checked, {draws.quality['rows_in_file'] - len(draws)} excluded")
    print(f"{len(tests)} randomness tests: {(tests.p_value < alpha).sum()} with raw p < {alpha}, "
          f"{(tests.p_holm < alpha).sum()} after Holm correction")


if __name__ == "__main__":
    main()
