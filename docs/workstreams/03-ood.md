# Member 3 — Out-of-distribution detection

Branch: feature/ood-detection. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [x] Write annotation policy using all 60 supported intent labels. ID is a supported request; OOD is unsupported. Typos alone do not make an ID request OOD. Keep ambiguous and multi-intent utterances separate.
- [x] Build approximately 400 OOD examples with model-assisted annotation, human review and adjudication: 200 validation and 200 test, each balanced near/far. Near = similar assistant language but unsupported operation; far = unrelated domain. Store sample_id,text,ood_type,source,group_id.
- [x] Complete the model-assisted first pass with human review, the AI-assisted blind second pass, and human adjudication of disagreements. Keep provenance and group paraphrases to prevent cross-split group leakage.
- [x] Implement MSP rejection (confidence = max softmax, ood_score = 1-confidence). Select threshold on validation only according to an agreed acceptance target. Begin with synthetic scores or pilot predictions while models are pending.
- [x] Calculate ID false rejection, OOD false acceptance, coverage, accepted accuracy, AUROC/AUPR (OOD positive) and near/far breakdown. Energy score and temperature scaling are additional targets, not required for initial MSP.
- [x] Integrate arbitrary-text predictions from Members 1/2 and UNKNOWN decisions from Member 4. No AUROC for LLM without continuous scores; never count API failures as valid rejections. Freeze dataset/thresholds before test.

## Proposed files
data/ood/validation.csv, data/ood/test.csv, src/ood/prepare_ood.py, src/ood/detect_ood.py, src/ood/evaluate_ood.py. Also provide annotation policy and review records. Keep separate from existing strict ID evaluator.

## Handoff and acceptance
Share OOD schema and annotation policy early with all members; request reusable inference and scores from model owners. Provide Member 4 frozen thresholds, OOD metric definitions, final decisions and near/far results. Done when both splits and annotation evidence exist, leakage checks pass, MSP and evaluator work, and per-model decision tables and error examples are reproducible. All members contribute to annotation review.

## Status (2026-12-19)
- The team approved the v0.3 [annotation review procedure](../ood/annotation_policy.md#review-process) on 2026-12-19. [Team decision](https://github.com/hasan-akgun/turkish-intent-classification/issues/5#issuecomment-7873177019)
- Candidate pool: `data/ood/raw_pool.csv`, 457 rows in 153 paraphrase groups (229 proposed near, 228 proposed far).
  Most candidates were drafted with an LLM assistant and are marked `llm_assisted`.
- `annotator_1` (Member 3) is filled with model-assisted labels: an LLM assistant proposed a label for every row and
  Member 3 reviewed them (219 near, 226 far, 12 ambiguous). Report this as model-assisted, not as an independent
  blind human label. A separate AI-assisted blind pass agreed on 442 of 457 rows. Hasan Akgun reviewed
  and approved the 15 disagreement decisions, now recorded in `adjudicated`. The [annotation log](../ood/annotation_policy.md#pool-status)
  records the provenance. The team accepted that pass as the second review (recorded as `second_pass_agrees`);
  `annotator_2` stays empty because its per-row labels are not stored. Splits are built: `data/ood/validation.csv`
  (98 near + 98 far) and `data/ood/test.csv` (99 near + 99 far, frozen), see `results/ood/data_report.json`.
- Code: `prepare_ood.py`, `detect_ood.py` (MSP and energy), `evaluate_ood.py` and `annotation_sheets.py` with tests in
  `tests/ood/`.
- Coverage (issue #4): `evaluate_ood.py` now requires the ID predictions to cover exactly the expected sample IDs,
  the whole split by default, and rejects missing, extra and duplicate IDs. An intentional subset run (for example a
  300-row LLM subset) passes `--id-subset <csv with sample_id>`, and every result records its scope under `scope`.
  `detect_ood.py` selects thresholds only on the complete ID and OOD validation files. Re-running the evaluator on the
  published Member 1 runs gives identical metrics; all published OOD results cover 2,033 ID and 196 OOD rows.
- Member 1's `baselines_seed42.zip` was checked: the archive and checkpoint SHA-256 values match
  `results/baselines/checkpoint_manifest.json`, and `predict_baselines.py` reproduced all 2,033 validation labels of
  TF-IDF, TextCNN and BiLSTM. Member 2's v2 bundle was run locally on a trial OOD file with `--include-logits`.

## Validation thresholds (2026-12-19)
One threshold per model and score, selected on `data/processed/validation.csv` (2,033 ID) plus
`data/ood/validation.csv` (98 near + 98 far) with `--id-accept-target 0.95` (proposed, pending the team freeze).
Files: `results/ood/<run>_<method>_threshold.json` and `results/ood/<run>_<method>_validation.json`. Test was not
scored. Member 2's checkpoints were scored with `predict_transformer.py --include-logits` on Member 3's machine.

| Model (run) | Score | Threshold | OOD false acceptance (near / far) | AUROC | Accepted accuracy |
|---|---|---:|---:|---:|---:|
| BERTurk (`berturk_sweep_lr3e5_bs16_seed42`) | energy | ood_score ≤ -6.1820 | 37.8% (43.9% / 31.6%) | 0.917 | 89.2% |
| TF-IDF (`tfidf_charwb35_c5_seed42`) | MSP | confidence ≥ 0.1947 | 40.8% (45.9% / 35.7%) | 0.934 | 85.8% |
| DistilBERTurk (`distilberturk_sweep_lr3e5_bs16_seed42`) | energy | ood_score ≤ -3.7310 | 43.9% (34.7% / 53.1%) | 0.917 | 87.5% |
| BERTurk | MSP | confidence ≥ 0.5809 | 51.0% (54.1% / 48.0%) | 0.897 | 89.3% |
| DistilBERTurk | MSP | confidence ≥ 0.4303 | 56.1% (50.0% / 62.2%) | 0.900 | 87.4% |
| TextCNN (`textcnn_lr002_seed42`) | MSP | confidence ≥ 0.3408 | 69.9% (73.5% / 66.3%) | 0.837 | 78.5% |
| BiLSTM (`bilstm_lr002_seed42`) | MSP | confidence ≥ 0.3367 | 83.2% (72.4% / 93.9%) | 0.803 | 79.4% |

Coverage is 95.0% for every row by construction. Energy needs logits, so it is only available for the two
Transformer checkpoints. Rows are sorted by OOD false acceptance; TF-IDF has the highest AUROC but BERTurk with energy
lets the fewest OOD requests through at the agreed ID acceptance target.

## Freeze selection (Member 3, proposed 2026-12-19)
For the team freeze (issue #9), Member 3 proposes the following, recorded in `results/ood/freeze_selection.json`:

- **OOD splits:** `data/ood/validation.csv` (98 near + 98 far) and `data/ood/test.csv` (99 near + 99 far), built at
  `e22513d` with the approved review process; SHA-256 values are in the selection file. Test has not been scored.
- **ID acceptance target:** 95% of ID validation, one threshold per checkpoint, selected on validation only.
- **Score per checkpoint:** the score with the lowest validation OOD false acceptance at that target. Energy for
  BERTurk (ood_score ≤ -6.1820) and DistilBERTurk (ood_score ≤ -3.7310); MSP for TF-IDF (confidence ≥ 0.1947),
  TextCNN (confidence ≥ 0.3408) and BiLSTM (confidence ≥ 0.3367). Rejected predictions become `UNKNOWN`.
- The Member 1 thresholds belong to the checkpoints listed above. If Member 1 confirms other checkpoints, their
  thresholds are selected again on validation before the freeze.

## Notes for the team
1. **Annotation review complete.** The team approved the AI-assisted blind second pass and human adjudication of
   the 15 disagreements. See the [approved procedure and review log](../ood/annotation_policy.md#review-process).
2. **ID acceptance target.** Proposed: accept 95% of ID validation (`--id-accept-target 0.95`), one threshold per
   model selected on validation only. Please object in the PR or the group before the freeze.
3. **Decision needed on code and maths requests.** Train labels some help requests as `general_quirky`
   (`kodlama hatalarını ayıklama konusunda yardımcı olmanı istiyorum`). Proposal: concrete code, writing and maths
   task requests count as far OOD; annotators may mark borderline ones `ambiguous`.
4. **Member 4, invalid LLM answers.** `evaluate_ood.py` never counts `status` invalid or error as a rejection or an
   acceptance. They stay in the denominator and are reported as `id_failure_rate` and `ood_failure_rate`, matching
   `docs/EXPERIMENT_PROTOCOL.md`. UNKNOWN from the LLM is a rejection; no AUROC is computed for LLM decisions. The
   reviewed `data/ood/validation.csv` is available. The review of the prompt v1 label descriptions,
   with suggested v2 wording and an UNKNOWN instruction, is in
   `docs/ood/label_description_review.md`.
5. **Member 1.** The bundle works in the OOD pipeline. Note: the `label_to_id.json` SHA-256 in
   `checkpoint_manifest.json` matches the file with Windows (CRLF) line endings; on macOS or Linux checkouts the hash
   check reports a mismatch although the content is identical.
6. **Member 2.** Thanks for adding the ID validation logits; the v2 bundle works with `detect_ood.py` for both MSP and
   energy.

## Final OOD test (2026-12-19)
Run on `data/ood/test.csv` (99 near + 99 far) with the validation-selected thresholds (re-selection on validation reproduced `freeze_selection.json`). Results: `results/ood/<run>_<method>_test_final.json`; all five models plus the LLM in `results/final_test/final_comparison.md`. BERTurk with energy has the lowest OOD false acceptance (34.3%; near 27.3%, far 41.4%, AUROC 0.918); TF-IDF and DistilBERTurk are both at 43.9%.
