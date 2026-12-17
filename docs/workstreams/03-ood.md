# Member 3 — Out-of-distribution detection

Branch: feature/ood-detection. Read AGENTS.md and ../EXPERIMENT_PROTOCOL.md first.

## Tasks
- [ ] Write annotation policy using all 60 supported intent labels. ID is a supported request; OOD is unsupported. Typos alone do not make an ID request OOD. Keep ambiguous and multi-intent utterances separate.
- [ ] Build approximately 400 human-reviewed OOD examples: 200 validation and 200 test, each balanced near/far. Near = similar assistant language but unsupported operation; far = unrelated domain. Store sample_id,text,ood_type,source,group_id.
- [ ] Have two team members independently review each example; third adjudicates disagreements. Keep provenance and group paraphrases; prevent cross-split group leakage. Document synthetic source and human verification if used.
- [ ] Implement MSP rejection (confidence = max softmax, ood_score = 1-confidence). Select threshold on validation only according to an agreed acceptance target. Begin with synthetic scores or pilot predictions while models are pending.
- [ ] Calculate ID false rejection, OOD false acceptance, coverage, accepted accuracy, AUROC/AUPR (OOD positive) and near/far breakdown. Energy score and temperature scaling are additional targets, not required for initial MSP.
- [ ] Integrate arbitrary-text predictions from Members 1/2 and UNKNOWN decisions from Member 4. No AUROC for LLM without continuous scores; never count API failures as valid rejections. Freeze dataset/thresholds before test.

## Proposed files
data/ood/validation.csv, data/ood/test.csv, src/ood/prepare_ood.py, src/ood/detect_ood.py, src/ood/evaluate_ood.py. Also provide annotation policy and review records. Keep separate from existing strict ID evaluator.

## Handoff and acceptance
Share OOD schema and annotation policy early with all members; request reusable inference and scores from model owners. Provide Member 4 frozen thresholds, OOD metric definitions, final decisions and near/far results. Done when both splits and annotation evidence exist, leakage checks pass, MSP and evaluator work, and per-model decision tables and error examples are reproducible. All members contribute to annotation review.
