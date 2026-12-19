"""Recompute the local validation diagnostics from the repository root."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.evaluation.evaluate import ALL_LABELS, calculate_metrics
from src.models.train_neural import build_vocab, tokenize
from src.models.train_tfidf import load_model

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs/comparison/selected_seed42_reproduced"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "results/baselines"
MODELS = ["tfidf", "textcnn", "bilstm"]


def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("sample_id")
    assert frame.index.is_unique and "" not in frame.index
    return frame


def load_inputs():
    train = read(ROOT / "data/processed/train.csv")
    val = read(ROOT / "data/processed/validation.csv")
    experiments = pd.read_csv(REPORTS / "experiments.csv").set_index("run_name")
    assert len(train) == 11514 and len(val) == 2033
    train_labels = train.groupby("text").label.agg(set)
    val["train_match"] = val.text.isin(train_labels.index)
    val["train_labels"] = val.text.map(lambda t: "|".join(sorted(train_labels.get(t, set()))))
    vocab = build_vocab(train.text, min_freq=2)
    val["unknown_tokens"] = val.text.map(lambda t: " ".join(w for w in tokenize(t) if w not in vocab))
    runs = {}
    for name in MODELS:
        meta = json.loads((REPORTS / name / "summary.json").read_text(encoding="utf8"))
        run = meta["config"]["run_name"]
        assert experiments.loc[run, "selected"] and experiments.loc[run, "model"] == name
        runs[name] = run
        if name != "tfidf":
            path = ROOT / meta["checkpoint"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert saved["vocab"] == vocab
            assert val.text.map(lambda t: len(tokenize(t))).max() <= saved["max_length"]
    runs.update(word_c1="tfidf_word1_c1_seed42", char_c1="tfidf_charwb35_c1_seed42")
    for name, run in runs.items():
        pred = read(OUTPUTS / "predictions" / f"{run}_validation.csv")
        assert set(val.index) == set(pred.index)
        val[name] = pred.predicted_label
        scores, _, matrix = calculate_metrics(val.label, val[name])
        for key, score in scores.items():
            assert abs(score - experiments.loc[run, key]) < 1e-12
        ref = pd.read_csv(OUTPUTS / "metrics" / run / "validation_confusion_matrix.csv", index_col=0)
        assert (matrix == ref.loc[ALL_LABELS, ALL_LABELS].to_numpy()).all()
    return val, runs


def explain_example(val):
    """Decompose the linear score difference for a specific observed disagreement."""
    meta = json.loads((REPORTS / "tfidf/summary.json").read_text(encoding="utf8"))
    path = ROOT / meta["checkpoint"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["checkpoint_sha256"]
    pipeline, labels = load_model(path)
    row = val.loc["validation_638"]
    assert row.label == row.tfidf and row.textcnn == row.bilstm != row.label
    vec, clf = pipeline["tfidf"], pipeline["classifier"]
    x = vec.transform([row.text])
    a, b = labels[row.label], labels[row.textcnn]
    names = vec.get_feature_names_out()
    delta = clf.coef_[a] - clf.coef_[b]
    contributions = [(names[i], value * delta[i]) for i, value in zip(x.indices, x.data, strict=True)]
    contributions.append(("<intercept>", clf.intercept_[a] - clf.intercept_[b]))
    scores = clf.decision_function(x)[0]
    assert abs(sum(v for _, v in contributions) - (scores[a] - scores[b])) < 1e-10
    return pd.DataFrame(contributions, columns=["feature", "score_difference"]).sort_values(
        "score_difference", ascending=False)


def plot_metrics(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=.105, right=.975, top=.73, bottom=.24, wspace=.38)
    fig.text(.025, .91, "Where the baselines differ", fontsize=18, weight="bold", color="#142d45")
    fig.text(.025, .84, "MASSIVE tr-TR   /   Validation   /   2,033 utterances   /   Seed 42", color="#425e76")
    panels = [
        ("accuracy", "Accuracy (%)", ("has_unk", "known_only"),
         ("Unknown token (954)", "All known (1,079)"), (58, 95)),
        ("macro_f1_60", "Macro-F1 across 60 classes (%)", ("no_train_match", "all"),
         ("No train match (1,910)", "Full split (2,033)"), (67, 82.5)),
    ]
    for ax, (metric, title, groups, legends, limits) in zip(axes, panels):
        ax.set_title(title, loc="left", fontsize=12, pad=10, weight="bold")
        values = metrics.pivot(index="model", columns="group", values=metric).loc[MODELS] * 100
        y = [2, 1, 0]
        ax.hlines(y, values[groups[0]], values[groups[1]], color="#adbcca", lw=2)
        for i, group in enumerate(groups):
            ax.scatter(values[group], y, s=55, color=["#b34b1c", "#006e75"][i], label=legends[i], zorder=3)
            for pos, value in zip(y, values[group]):
                ax.annotate(f"{value:.2f}", (value, pos), xytext=(9 if i else -9, 0),
                            textcoords="offset points", ha="left" if i else "right", va="center", fontsize=9)
        ax.set(xlim=limits, ylim=(-.5, 2.5), yticks=y, yticklabels=["TF-IDF", "TextCNN", "BiLSTM"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e7edf3")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=9)
    fig.text(.025, .042, "Unknown tokens use the shared neural vocabulary. Train matches require identical text. Both comparisons are descriptive.", fontsize=9)
    fig.savefig(HERE / "validation_diagnostics.png", dpi=170)
    plt.close(fig)


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    val, runs = load_inputs()
    match = val.train_match
    unk = val.unknown_tokens.ne("")
    groups = {"all": val, "train_match": val[match], "no_train_match": val[~match],
              "has_unk": val[unk], "known_only": val[~unk],
              "no_match_has_unk": val[~match & unk], "no_match_known": val[~match & ~unk]}
    scores = []
    for group, frame in groups.items():
        for model, run in runs.items():
            metrics, _, _ = calculate_metrics(frame.label, frame[model])
            scores.append(dict(group=group, model=model, run=run,
                               correct=frame.label.eq(frame[model]).sum(), **metrics))
    metrics = pd.DataFrame(scores)
    plot_metrics(metrics)
    explain_example(val).to_csv(HERE / "validation_638_features.csv", index=False, encoding="utf-8-sig")
    correct = val[MODELS].eq(val.label, axis=0)
    errors = val[~correct.any(axis=1)].copy()
    errors["same_wrong_label"] = errors[MODELS].nunique(axis=1).eq(1)
    pairs = []
    for name in MODELS:
        counts = val.loc[~correct[name]].groupby(["label", name]).size()
        for (label, prediction), count in counts.items():
            pairs.append(dict(model=name, true_label=label, predicted_label=prediction,
                              count=count, support=val.label.eq(label).sum()))
    pairs = pd.DataFrame(pairs).sort_values("count", ascending=False, kind="stable")
    agreement = correct.value_counts().rename("rows").reset_index()
    assert agreement.rows.sum() == len(val)
    for name, frame in {"scores": metrics, "agreement": agreement, "confusions": pairs,
                        "shared_errors": errors.reset_index(), "predictions": val.reset_index()}.items():
        frame.to_csv(HERE / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(metrics.pivot(index="group", columns="model", values="correct"))
    print(metrics[metrics.model.isin(MODELS)].drop(columns="run").to_string(index=False))
    print(agreement.to_string(index=False))
    print(pairs.groupby("model").head(5).to_string(index=False))
    print("Distinct matched texts", val[match].text.nunique())
    print("Shared errors, unanimous wrong, matched", len(errors), errors.same_wrong_label.sum(),
          errors.train_match.sum())


if __name__ == "__main__":
    main()
