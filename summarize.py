import argparse
from pathlib import Path

from cxr import figures, results
from cxr.config import BUDGETS
from cxr.data import ChestXrays


def main():
    parser = argparse.ArgumentParser(description="Make the result tables and figures.")
    parser.add_argument("--budget", choices=BUDGETS, default="standard")
    parser.add_argument("--data-dir", type=Path, default=Path("data/arrays"))
    parser.add_argument("--results-dir", type=Path)
    args = parser.parse_args()

    results_dir = args.results_dir or Path("results") / args.budget
    runs_dir = results_dir / "runs"
    data = ChestXrays(args.data_dir, BUDGETS[args.budget])
    prevalence = data.test_labels.mean(0)

    runs = results.load_runs(runs_dir)
    best = results.select_best(runs)
    sweeps = results.sweep_table(runs)
    summary = results.test_summary(best)

    table_dir = results_dir / "tables"
    table_dir.mkdir(exist_ok=True)
    sweeps.to_csv(table_dir / "sweeps.csv", index=False)
    summary.to_csv(table_dir / "test_summary.csv", index=False)
    results.per_finding_table(best).to_csv(table_dir / "per_finding.csv", index=False)

    figure_dir = results_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    plots = {
        "parameter_sweeps": figures.parameter_sweeps(sweeps),
        "test_comparison": figures.test_comparison(best, prevalence),
        "auroc_by_finding": figures.auroc_by_finding(best, prevalence),
        "specificity_by_prevalence": figures.specificity_by_prevalence(
            best, prevalence
        ),
        "roc_examples": figures.roc_examples(
            best, prevalence, data.test_labels, runs_dir
        ),
    }
    if "mlp" in best or "cnn" in best:
        plots["learning_curves"] = figures.learning_curves(best)
    for name, fig in plots.items():
        fig.savefig(figure_dir / f"{name}.png")

    print(summary[["model", "config", "test_auroc", "test_spec_at_sens"]].round(3))
    print(f"Saved tables and figures to {results_dir}")


if __name__ == "__main__":
    main()
