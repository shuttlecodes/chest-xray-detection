import argparse
from pathlib import Path

from cxr.config import BUDGETS
from cxr.data import ChestXrays
from cxr.experiment import run_sweep
from cxr.models import MODELS


def main():
    parser = argparse.ArgumentParser(description="Run the parameter sweeps.")
    parser.add_argument("models", nargs="*", help=f"any of: {', '.join(MODELS)}")
    parser.add_argument("--budget", choices=BUDGETS, default="standard")
    parser.add_argument("--data-dir", type=Path, default=Path("data/arrays"))
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()
    if unknown := set(args.models) - set(MODELS):
        parser.error(f"unknown model: {', '.join(sorted(unknown))}")

    results_dir = args.results_dir or Path("results") / args.budget
    data = ChestXrays(args.data_dir, BUDGETS[args.budget])
    for model in args.models or MODELS:
        run_sweep(model, data, results_dir / "runs")


if __name__ == "__main__":
    main()
