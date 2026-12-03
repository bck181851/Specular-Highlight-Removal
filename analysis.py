import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

def load_results(file_name):
    with open(file_name, "r") as file:
        return list(csv.DictReader(file))

def summarize_results(results):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in results:
        method = row["method"]
        for metric, value in row.items():
            if metric in ["image", "method", "highlight_coverage"]:
                continue
            grouped[method][metric].append(float(value))
    summary = {}

    for method, metrics in grouped.items():
        summary[method] = {}
        for metric, values in metrics.items():
            summary[method][metric] = {
                "mean": np.nanmean(values),
                "std": np.nanstd(values)
            }
    return summary

def print_summary(summary):
    for method, metrics in summary.items():
        print(f"\n{method}")
        for metric, values in metrics.items():
            mean = values["mean"]
            std = values["std"]
            print(f"{metric}: {mean:.6f} +/- {std:.6f}")

def plot_metric(summary, metric):
    methods = list(summary.keys())
    means = [
        summary[method][metric]["mean"]
        for method in methods
    ]
    stds = [
        summary[method][metric]["std"]
        for method in methods
    ]
    plt.figure(figsize=(8, 5))
    plt.bar(methods, means, yerr=stds, capsize=5)

    plt.ylabel(metric)
    plt.title(f"Comparison of {metric}")
    plt.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    plt.savefig(f"plots/{metric}.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    results = load_results("benchmark_results.csv")
    summary = summarize_results(results)
    print_summary(summary)
    for metric in summary["original"]:
        plot_metric(summary, metric)