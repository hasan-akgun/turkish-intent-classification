"""Check top-label calibration on the official validation split without fitting a model."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.evaluate import calculate_metrics

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs/comparison/confidence_seed42_reproduced"
REPORTS = ROOT / "results/baselines"
NAMES = {"tfidf": "TF-IDF", "textcnn": "TextCNN", "bilstm": "BiLSTM"}


def read(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("sample_id")
    if not df.index.is_unique or "" in df.index:
        raise ValueError(f"Missing or repeated IDs in {path}")
    return df


def load_predictions(model, validation):
    meta = json.loads((REPORTS / model / "summary.json").read_text(encoding="utf8"))
    run = meta["config"]["run_name"]
    filename = f"{run}_validation.csv"
    pred = read(ROOT / "outputs/predictions" / filename)
    reload = read(ROOT / "outputs/inference" / filename)
    assert set(validation.index) == set(pred.index) == set(reload.index)
    reload = reload.loc[pred.index]
    assert reload.status.eq("ok").all() and reload.predicted_label.equals(pred.predicted_label)
    assert reload.model_version.eq(f"{model}:{meta['checkpoint_sha256']}").all()
    pred["confidence"] = pred.confidence.astype(float)
    assert pred.confidence.between(0, 1).all()
    np.testing.assert_allclose(pred.confidence, reload.confidence.astype(float), atol=1e-5, rtol=0)
    df = validation.join(pred, validate="one_to_one")
    scores, _, _ = calculate_metrics(df.label, df.predicted_label)
    for key, score in scores.items():
        assert abs(score - meta["validation"][key]) < 1e-12
    df["correct"] = df.label.eq(df.predicted_label)
    df["model"] = model
    df["run_name"] = run
    return df


def reliability(df, k):
    # Left-closed bins. Include confidence 1 in the final bin.
    edges = np.arange(1, k) / k
    ids = np.searchsorted(edges, df.confidence, side="right")
    bins = df.groupby(ids).agg(rows=("correct", "size"), correct=("correct", "sum"),
                               mean_confidence=("confidence", "mean")).reindex(range(k))
    bins[["rows", "correct"]] = bins[["rows", "correct"]].fillna(0).astype(int)
    bins["accuracy"] = bins.correct / bins.rows
    bins["gap"] = bins.mean_confidence - bins.accuracy
    bins["lower"] = bins.index / k
    bins["upper"] = (bins.index + 1) / k
    assert bins.rows.sum() == len(df) and bins.correct.sum() == df.correct.sum()
    ece = (bins.rows * bins.gap.abs()).sum() / len(df)
    return bins, ece


def summarize(df):
    stats = dict(run_name=df.run_name.iloc[0], rows=len(df), accuracy=df.correct.mean(),
                 mean_confidence=df.confidence.mean(), errors=(~df.correct).sum(),
                 mean_wrong=df.loc[~df.correct, "confidence"].mean(),
                 mean_correct=df.loc[df.correct, "confidence"].mean())
    stats["gap"] = stats["mean_confidence"] - stats["accuracy"]
    for k in (5, 10, 15, 20):
        table, stats[f"ece_{k}"] = reliability(df, k)
        if k == 10:
            bins = table
    for pct in (90, 99):
        group = df[df.confidence >= pct / 100]
        stats[f"rows_ge_{pct}"] = len(group)
        stats[f"share_ge_{pct}"] = len(group) / len(df)
        stats[f"errors_ge_{pct}"] = (~group.correct).sum()
        stats[f"accuracy_ge_{pct}"] = group.correct.mean()
        stats[f"mean_confidence_ge_{pct}"] = group.confidence.mean()
    assert stats["rows_ge_90"] == bins.rows.iloc[-1]
    return stats, bins


def plot(tables, summary):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), height_ratios=[3, 1], sharex=True,
                             sharey="row")
    fig.subplots_adjust(top=.77, bottom=.19, left=.085, right=.98, hspace=.15, wspace=.17)
    fig.text(.045, .93, "How closely does confidence track accuracy?", fontsize=18,
             weight="bold", color="#16324c")
    fig.text(.045, .875, "MASSIVE tr-TR   /   Validation   /   2,033 examples per model   /   Seed 42",
             color="#46596d")
    for i, (model, table) in enumerate(tables.items()):
        top, bottom = axes[:, i]
        top.set_title(f"{NAMES[model]}     ECE {summary[model]['ece_10'] * 100:.2f} pp",
                      fontsize=12, weight="bold", color="#16324c", pad=10)
        for ax in (top, bottom):
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#e2e9ef")
            ax.tick_params(length=0, labelsize=9, pad=4)
            ax.set_axisbelow(True)
        top.plot([0, 100], [0, 100], "--", color="#77899b", lw=1.3)
        c = np.where(table.gap > 0, "#b5491b", "#00776f")
        top.scatter(100 * table.mean_confidence, 100 * table.accuracy,
                    s=52, color=c, edgecolors="white", linewidths=.7, zorder=4)
        top.set(ylim=(-3, 103), xlim=(-2, 102), yticks=range(0, 101, 20))
        bars = bottom.bar(100 * table.lower + 5, table.rows, width=8.6, color="#496881")
        bottom.bar_label(bars, labels=[str(v) if v else "" for v in table.rows], fontsize=8, padding=2)
        bottom.set(ylim=(0, 1650), yticks=[0, 700, 1400], xticks=range(0, 101, 20))
    axes[0, 0].set_ylabel("Observed accuracy (%)")
    axes[1, 0].set_ylabel("Rows")
    fig.text(.53, .105, "Predicted confidence (%)", ha="center", fontsize=11)
    fig.text(.045, .035, "Each dot represents one nonempty bin. Above the line = underconfident (teal). Below = overconfident (orange). ECE uses 10 equal-width bins.", fontsize=9)
    fig.savefig(HERE / "reliability.png", dpi=145)
    plt.close(fig)


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    validation = read(ROOT / "data/processed/validation.csv")
    assert len(validation) == 2033
    tables, stats, mistakes = {}, {}, []
    for model in NAMES:
        df = load_predictions(model, validation)
        stats[model], tables[model] = summarize(df)
        mistakes.append(df.loc[~df.correct].sort_values("confidence", ascending=False))
    summary = pd.DataFrame.from_dict(stats, orient="index").rename_axis("model")
    summary.to_csv(HERE / "summary.csv")
    pd.concat(tables, names=["model", "bin"]).to_csv(HERE / "bins.csv")
    pd.concat(mistakes).to_csv(HERE / "errors.csv", encoding="utf-8-sig")
    plot(tables, stats)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
