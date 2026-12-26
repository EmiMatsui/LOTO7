"""Run every stage in order."""
import subprocess
import sys

STAGES = ("validate", "train", "backtest", "simulate", "predict", "report")

if __name__ == "__main__":
    for name in STAGES:
        print(f"\n== {name}", flush=True)
        subprocess.run([sys.executable, "-m", f"src.pipeline.{name}", *sys.argv[1:]], check=True)
