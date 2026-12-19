# OOD annotation policy (v0.3)

Workstream: Member 3, feature/ood-detection. The team [approved the annotation review procedure](https://github.com/hasan-akgun/turkish-intent-classification/issues/5#issuecomment-7873177019) on 2026-12-19.

## Definitions
- **ID (supported):** the request clearly belongs to one of the 60 labels in `configs/label_to_id.json`.
- **OOD (unsupported):** no supported label fits; the expected decision is `UNKNOWN`.
  - **near:** assistant-style request that resembles supported intents but asks for an unsupported operation
    (e.g. `uçak modunu aç`, `ahmet'e beş yüz lira gönder`).
  - **far:** request from an unrelated domain (e.g. `bu python kodundaki hatayı bul`).

## Rules
1. `configs/label_to_id.json` is the only reference for what is supported.
2. Typos alone never make a supported request OOD (`hava durmu nasıl` is ID).
3. Ambiguous and multi-intent utterances (`alarm kur ve müzik aç`, `şunu yapsana`) are labelled
   `ambiguous` and kept out of both splits (written to `data/ood/excluded.csv`).
4. Several MASSIVE labels are broad; anything they plausibly cover is ID, not OOD:
   - `qa_factoid` and `qa_definition`: general knowledge and "what does X mean" questions.
   - `general_quirky`: chit-chat and odd requests; in train it also covers e.g. `günümü özetle`
     and `benim ekran parlaklığım az mı çalışıyor`.
   - `calendar_set`: reminders, including `faturalarımı ödemem gerektiğini hatırlat`.
   - `iot_*`: light brightness/colour (`parlaklığı yüzde elliye ayarla` is `iot_hue_lightchange`) and smart
     plugs; train even labels `kablosuz interneti kapat` as `iot_wemo_off`, so wifi requests are not safe OOD.
   - `iot_wemo_on`/`iot_wemo_off` also cover appliances switched on or off: train has `çamaşır makinesini başlat`,
     `fırını çalıştır`, `akıllı şarjı aç` and `klimayı kapat`.
   - Phone calls are not safe OOD: train labels `sarah'ı ara` as `calendar_set` and `benim için arar mısın` as
     `general_quirky`.
   - Restaurant booking is ID: train labels `sushico'ya iki kişilik rezervasyon yapın` as `recommendation_locations`.
   - `general_quirky` also contains a few requests for help the assistant cannot give, such as
     `kodlama hatalarını ayıklama konusunda yardımcı olmanı istiyorum` and `matematik problemleri çözmek istiyorum`.
     Concrete task requests (`bu python kodundaki hatayı bul`) are proposed as far OOD; see the open questions.
   - `transport_query`: directions (`bana en yakın mcdonalds için yol tarifi ver`); starting turn-by-turn
     navigation is a borderline near case and needs careful review.
   Prefer OOD examples that ask for an unsupported **action**, not a question. Borderline cases go to
   `ambiguous` rather than OOD.
5. Utterances should be realistic spoken requests in Turkish, typically 3 to 15 words. Avoid templated
   repetition.
6. Paraphrases of the same request share a `group_id`; a group never crosses validation/test
   (enforced by `src/ood/prepare_ood.py`).
7. `source`: `manual_<member>`, `llm_assisted` (LLM draft edited by a human, model and date recorded in
   the pool notes) or `adapted_<dataset>` (e.g. translated from CLINC150). Synthetic examples follow the
   same review and adjudication procedure as the other candidates.

## Review process
1. Record each candidate's Turkish text, proposed type, source and paraphrase group in `data/ood/raw_pool.csv`.
2. Member 3 reviews a model-assisted first pass and records the labels in `annotator_1`. The labels are
   `near`, `far`, `id` or `ambiguous`.
3. An AI assistant labels a shuffled copy without access to the first labels or model predictions. Match the
   passes by row ID and verify the text. Record agreement in `second_pass_agrees` when the second pass is
   retained as agreement flags. In this pool, `annotator_2` is blank because individual second-pass labels
   are kept outside the repository.
4. A human adjudicator decides each disagreement. Store the final decision in `adjudicated`. Exclude rows
   whose final label is `id` or `ambiguous`.
5. Build the splits with `prepare_ood.py --require-review`. The command requires agreement or adjudication
   for each candidate and writes the review and split checks to `results/ood/data_report.json`. Describe the
   dataset as model-assisted annotation with human review and adjudication.

## Target sizes
| Split | near | far | total |
|---|---|---|---|
| validation | 100 | 100 | 200 |
| test | 100 | 100 | 200 |

Collect about 20% extra (around 480 candidates) because some rows will be excluded. Once `test.csv`
exists it is frozen; thresholds and models are selected on validation only.

## Candidate topics
- near: device settings (airplane mode, screen lock, bluetooth pairing, language, battery saver), money transfers
  and bill payment (the action, not a reminder), banking and investment orders, subscriptions and accounts,
  installing, updating or removing apps, photo and file backup, camera and screenshots, printing and casting,
  starting turn-by-turn navigation, translation, thermostats and car remote control, online shopping and returns.
- far: writing or debugging code, summarising documents, essay or poem writing, citation formatting,
  spreadsheet analysis, image editing, personal legal or medical review.
Each topic must be checked against train utterances before use (search `data/processed/train.csv`).

## Pool status
`data/ood/raw_pool.csv` (2026-12-18): 457 candidates in 153 paraphrase groups, 229 proposed near and 228 proposed
far. 18 rows are `manual_member3` (from the template, without the phone-call group); 439 rows are `llm_assisted`
drafts made with an LLM assistant on 2026-12-18 (model: to be filled in by Member 3). Review and adjudication
follow the procedure above. Each candidate was checked by word overlap against
`data/processed/train.csv`; groups whose topic appears in train with an ID label (washing machine, oven, smart
charging, TV control) were dropped. A dry run of `prepare_ood.py` on the unreviewed pool fills 99 to 100 rows
per split and type with 60 rows in reserve.

Annotation log:
- 2026-12-19, `annotator_1` (Member 3): model-assisted labels. An LLM assistant proposed a label for all 457 rows
  (219 near, 226 far, 12 ambiguous; 82 flagged low confidence); Member 3 reviewed them and accepted them unchanged.
  This is not an independent blind human label and must be reported as model-assisted.
- 2026-12-19, AI-assisted blind pass: an AI assistant labeled the shuffled `annotator_2.xlsx` workbook
  without access to Member 3's labels or model predictions. It returned 217 near, 222 far, 1 ID, and 17
  ambiguous labels. A separate comparison of all 457 rows against the pool at commit `738f2b5` verified
  matching row IDs and text and found 442 agreements and 15 disagreements.
- 2026-12-19, adjudication: Hasan Akgun reviewed and approved the 15 disagreement decisions. These are
  recorded in `adjudicated` (7 near, 6 far, 1 ID, and 1 ambiguous). The other 442 rows have no adjudicated
  label.
- 2026-12-19, team decision ([issue #5](https://github.com/hasan-akgun/turkish-intent-classification/issues/5#issuecomment-7873177019)): All four members confirmed the AI-assisted blind pass
  as the second review and accepted Member 2's
  15 decisions as the adjudication. The pass's per-row labels are not stored in the repository, so the pool records
  only `second_pass_agrees` (yes for the 442 agreeing rows, no for the 15 adjudicated rows) and `annotator_2`
  stays empty. Agreement with `annotator_1`: 442/457 = 96.7%; Cohen's kappa from the reported label counts
  (annotator_1: 219 near, 226 far, 12 ambiguous; second pass: 217 near, 222 far, 1 ID, 17 ambiguous) is 0.938.
  Both reviews are model-assisted; report the splits as model-assisted with human review and adjudication.
- 2026-12-19, splits built with `prepare_ood.py --require-review`: validation 98 near + 98 far, test 99 near +
  99 far, 54 rows in reserve, 9 excluded (8 ambiguous, 1 ID), no group leakage and no near-duplicate pairs across
  splits. `data/ood/test.csv` is frozen from now on.

Blind review: `src/ood/annotation_sheets.py export` gives the reviewer a shuffled sheet with `row_id` and
`text`. When both label columns are populated, `export --annotator adjudicated --disagreements-only` can
produce the disagreement sheet. For this pool, the comparison was performed against the separate blind
workbook and the repository retains agreement flags and human adjudications.

## Scoring the frozen transformer checkpoints
Member 2's handoff (`results/transformers/HANDOFF.md` on `feature/transformer-models`) lets Member 3 score the
OOD texts with `src/models/predict_transformer.py`; `--include-logits` adds the `logit_<intent>` columns
that `detect_ood.py --method energy` reads. For each checkpoint:
1. Score `data/ood/validation.csv` with `predict_transformer.py --include-logits`.
2. Run `detect_ood.py --id-val <packaged ID validation predictions> --ood-val <OOD validation predictions>`
   with the agreed `--id-accept-target`; this writes `results/ood/<name>_threshold.json`.
3. After the team freeze, score `data/ood/test.csv` and the ID test predictions, apply the frozen threshold with
   `--apply`, and run `evaluate_ood.py`.

## Open questions for the team
- Whether concrete code, writing and maths task requests count as far OOD, given the `general_quirky`
  examples above.
- Validation ID acceptance target for the threshold (draft default: accept 95% of ID validation).
- Model owners' prediction files for OOD texts: confirm `confidence`, optional `logit_<intent>` columns in
  `label_to_id.json` order, and the file names.
- UNKNOWN spelling and invalid/error `status` handling with Member 4.
