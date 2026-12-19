import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "ood"))
from detect_ood import apply_threshold, choose_threshold, ood_scores  # noqa: E402
import pytest  # noqa: E402
from evaluate_ood import check_coverage, compute_metrics, evaluate, load_id_subset  # noqa: E402
from evaluate_ood import main as evaluate_main  # noqa: E402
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


def _id_preds(ids):
    return pd.DataFrame({"sample_id": ids, "predicted_label": ["a"] * len(ids), "accepted": ["1"] * len(ids)})


OOD_DATA = pd.DataFrame({"sample_id": ["o1", "o2"], "ood_type": ["near", "far"]})
OOD_PREDS = pd.DataFrame({"sample_id": ["o1", "o2"], "predicted_label": ["UNKNOWN", "a"]})


def test_missing_id_rows_are_rejected():
    # The case from issue #4: one of two expected ID rows used to report 100% coverage.
    with pytest.raises(ValueError, match="missing=1"):
        evaluate(_id_preds(["i1"]), OOD_PREDS, ["i1", "i2"], OOD_DATA)


def test_extra_and_duplicate_id_rows_are_rejected():
    with pytest.raises(ValueError, match="extra=1"):
        evaluate(_id_preds(["i1", "i2", "i9"]), OOD_PREDS, ["i1", "i2"], OOD_DATA)
    with pytest.raises(ValueError, match="duplicates=1"):
        check_coverage(_id_preds(["i1", "i1", "i2"]), ["i1", "i2"], "ID")


def test_full_run_reports_scope_and_coverage():
    result = evaluate(_id_preds(["i1", "i2"]), OOD_PREDS, ["i1", "i2"], OOD_DATA)
    assert result["scope"] == {"id": "full", "n_expected_id": 2, "ood": "full"}
    assert result["overall"]["coverage"] == 1.0
    assert result["near"]["ood_false_acceptance_rate"] == 0.0 and result["far"]["ood_false_acceptance_rate"] == 1.0


def test_subset_must_be_explicit_and_inside_the_split(tmp_path):
    subset_file = tmp_path / "subset.csv"
    subset_file.write_text("sample_id\ni1\n", encoding="utf-8")
    assert load_id_subset(subset_file, ["i1", "i2"]) == ["i1"]
    result = evaluate(_id_preds(["i1"]), OOD_PREDS, ["i1"], OOD_DATA, id_scope="subset")
    assert result["scope"]["id"] == "subset" and result["scope"]["n_expected_id"] == 1
    subset_file.write_text("sample_id\ni1\ni7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not in the split"):
        load_id_subset(subset_file, ["i1", "i2"])


def test_cli_subset_run_on_real_splits(tmp_path):
    root = Path(__file__).resolve().parents[2]
    id_ids = pd.read_csv(root / "data" / "processed" / "validation.csv", dtype=str)["sample_id"].head(2).tolist()
    ood_ids = pd.read_csv(root / "data" / "ood" / "validation.csv", dtype=str)["sample_id"].tolist()
    _id_preds(id_ids).to_csv(tmp_path / "id.csv", index=False)
    pd.DataFrame({"sample_id": ood_ids, "predicted_label": "UNKNOWN"}).to_csv(tmp_path / "ood.csv", index=False)
    pd.DataFrame({"sample_id": id_ids}).to_csv(tmp_path / "subset.csv", index=False)
    common = ["--name", "t", "--split", "validation", "--no-gold", "--results-dir", str(tmp_path),
              "--id-preds", str(tmp_path / "id.csv"), "--ood-preds", str(tmp_path / "ood.csv")]
    with pytest.raises(ValueError, match="ID coverage mismatch"):
        evaluate_main(common)  # two rows without --id-subset is not a full run
    assert evaluate_main(common + ["--id-subset", str(tmp_path / "subset.csv")]) == 0
