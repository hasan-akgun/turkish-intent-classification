"""Plot train and validation metrics from a completed neural run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter


def plot_curves(run_dir):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    history = pd.read_csv(run_dir / "history.csv").set_index("epoch")
    best = summary["best_epoch"]
    if best != history["validation_macro_f1_60"].idxmax():
        raise ValueError("The selected epoch does not match the validation history.")

    config = summary["config"]
    model = {"textcnn": "TextCNN", "bilstm": "BiLSTM"}[config["model"]]
    navy, teal, muted = "#183653", "#007868", "#536778"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.72, bottom=0.20, wspace=0.28)
    fig.text(0.03, 0.88, f"{model} learning curves", fontsize=19, weight="bold", color=navy)
    fig.text(0.03, 0.80, f"MASSIVE tr-TR    /    {run_dir.name}    /    Seed {config['seed']}", color=muted)

    metrics = [("loss", "Cross-entropy loss"), ("accuracy", "Accuracy"), ("macro_f1_60", "Macro-F1 (60 classes)")]
    for ax, (key, title) in zip(axes, metrics):
        validation = history[f"validation_{key}"]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ed")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        ax.axvline(best, color="#b5c2cd", linestyle="--", zorder=1)
        ax.plot(history.index, history[f"train_{key}"], "o-", color=navy, ms=4, lw=2, label="Train")
        ax.plot(history.index, validation, "o-", color=teal, ms=4, lw=2, label="Validation")
        ax.scatter(best, validation.loc[best], s=90, color=teal, edgecolor="white", zorder=3)
        ax.set_title(title, loc="left", color=navy, weight="bold", pad=12)
        ax.set_xlabel("Epoch", color=muted)
        if key == "loss":
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2,
               bbox_to_anchor=(0.99, 0.94), frameon=False)
    score = history.loc[best, "validation_macro_f1_60"]
    fig.text(0.03, 0.035, f"Selected epoch {best}    /    Validation Macro-F1 {score:.2%}", color=teal, weight="bold")
    path = run_dir / "training_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing history.csv and summary.json.")
    print(plot_curves(parser.parse_args().run_dir))
