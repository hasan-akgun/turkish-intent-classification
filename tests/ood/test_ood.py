import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "ood"))
from detect_ood import apply_threshold, choose_threshold, ood_scores  # noqa: E402
from evaluate_ood import compute_metrics  # noqa: E402
from prepare_ood import assign_splits, resolve_label, cohens_kappa, near_duplicates_across_splits, tr_normalize  # noqa: E402


def test_turkish_normalisation():
    assert tr_normalize("İSTANBUL'a  Işık!") == "istanbul a ışık"


def test_kappa_perfect_agreement():
    assert cohens_kappa(["near", "far"], ["near", "far"]) == 1.0


def test_groups_never_cross_splits():
    frame = pd.DataFrame({"ood_type": ["near"] * 6, "group_id": ["a", "a", "b", "b", "c", "c"]})
    split = assign_splits(frame, per_type=2, seed=0)
    assert frame.assign(split=split).groupby("group_id")["split"].nunique().max() == 1


def test_threshold_meets_id_acceptance_target():
    id_scores = np.linspace(0, 1, 101)
    threshold = choose_threshold(id_scores, np.array([0.99]), 0.95)
    assert (id_scores <= threshold).mean() >= 0.95


def test_failures_are_not_rejections():
    id_frame = pd.DataFrame({"sample_id": ["i1", "i2"], "predicted_label": ["a", "b"], "confidence": [0.9, 0.2]})
    ood_frame = pd.DataFrame({"sample_id": ["o1", "o2"], "predicted_label": ["a", "a"],
                              "confidence": [0.1, 0.1], "status": ["ok", "error"]})
    scored_id = apply_threshold(id_frame, ood_scores(id_frame), 0.5)
    scored_ood = apply_threshold(ood_frame, ood_scores(ood_frame), 0.5)
    assert scored_ood["final_label"].tolist() == ["UNKNOWN", ""]
    metrics = compute_metrics(scored_id, scored_ood)
    assert metrics["id_false_rejection_rate"] == 0.5
    assert metrics["ood_correct_rejection_rate"] == 0.5 and metrics["ood_failure_rate"] == 0.5
    assert metrics["auroc"] == 1.0


def test_annotation_sheet_roundtrip():
    import annotation_sheets as sheets

    pool = pd.DataFrame({
        "text": ["uçak modunu aç", "bu kodu düzelt", "hava nasıl"],
        "ood_type": ["near", "far", "near"], "source": ["m"] * 3, "group_id": ["a", "b", "c"],
        "annotator_1": [""] * 3, "annotator_2": [""] * 3, "adjudicated": [""] * 3,
    })
    sheet = sheets.export_sheet(pool, "annotator_1")
    assert list(sheet.columns) == ["row_id", "text", "label"]
    sheet["label"] = sheet["text"].map({"uçak modunu aç": "near", "bu kodu düzelt": "far", "hava nasıl": "id"})
    merged, done, empty = sheets.merge_sheet(pool, sheet, "annotator_1")
    assert (done, empty) == (3, 0)
    assert list(merged["annotator_1"]) == ["near", "far", "id"]
    merged["annotator_2"] = ["near", "near", "id"]
    adjudication = sheets.export_sheet(merged, "adjudicated", disagreements_only=True)
    assert list(adjudication["text"]) == ["bu kodu düzelt"]


def test_mixed_type_group_stays_in_one_split():
    frame = pd.DataFrame({
        "ood_type": ["near", "far", "near", "far", "far", "near", "far", "near"],
        "group_id": ["mix", "mix", "mix", "f1", "f1", "n1", "f2", "n2"],
        "text": [f"t{i}" for i in range(8)],
    })
    for seed in range(20):
        split = assign_splits(frame, per_type=3, seed=seed)
        placed = frame.assign(split=split)
        placed = placed[placed["split"] != "reserve"]
        assert placed.groupby("group_id")["split"].nunique().max() == 1


def test_near_duplicates_across_splits_are_reported():
    frame = pd.DataFrame({
        "text": ["uçak modunu aç lütfen", "uçak modunu aç", "bu kodu düzelt"],
        "split": ["validation", "test", "test"],
    })
    assert near_duplicates_across_splits(frame, threshold=0.7) == [["uçak modunu aç lütfen", "uçak modunu aç"]]


def test_second_pass_agreement_resolves_labels():
    assert resolve_label({"annotator_1": "near", "second_pass_agrees": "yes"}) == ("near", "agreed_second_pass")
    assert resolve_label({"annotator_1": "near", "second_pass_agrees": "no"}) == ("", "disagreement")
    assert resolve_label({"annotator_1": "near", "second_pass_agrees": "no", "adjudicated": "far"}) == ("far", "adjudicated")
    assert resolve_label({"annotator_1": "far"}) == ("far", "single")
