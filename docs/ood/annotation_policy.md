# OOD annotation policy (draft v0.1)

Workstream: Member 3, feature/ood-detection. Status: draft, needs team review.

## Definitions
- **ID (supported):** the request clearly belongs to one of the 60 labels in `configs/label_to_id.json`.
- **OOD (unsupported):** no supported label fits; the expected decision is `UNKNOWN`.
  - **near:** assistant-style request that resembles supported intents but asks for an unsupported operation
    (e.g. `uçak modunu aç`, `annemi görüntülü ara`).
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
   - `transport_query`: directions (`bana en yakın mcdonalds için yol tarifi ver`); starting turn-by-turn
     navigation is a borderline near case and needs careful review.
   Prefer OOD examples that ask for an unsupported **action**, not a question. Borderline cases go to
   `ambiguous` rather than OOD.
5. Utterances should be realistic spoken requests in Turkish, typically 3 to 15 words. Avoid templated
   repetition.
6. Paraphrases of the same request share a `group_id`; a group never crosses validation/test
   (enforced by `src/ood/prepare_ood.py`).
7. `source`: `manual_<member>`, `llm_assisted` (LLM draft edited by a human, model and date recorded in
   the pool notes) or `adapted_<dataset>` (e.g. translated from CLINC150). Synthetic examples still need
   two human reviews.

## Review process
1. Candidates go to `data/ood/raw_pool.csv`:
   `text, ood_type, source, group_id, annotator_1, annotator_2, adjudicated`.
2. Two members label each row independently as `near`, `far`, `id` or `ambiguous`.
3. A third member resolves disagreements in `adjudicated`.
4. Rows whose final label is `id` or `ambiguous` are excluded.
5. `prepare_ood.py --require-review` refuses to build splits while any row lacks two reviews or an
   adjudication, and reports raw agreement and Cohen's kappa in `results/ood/data_report.json`.
   The pool file itself is the review record.

## Target sizes
| Split | near | far | total |
|---|---|---|---|
| validation | 100 | 100 | 200 |
| test | 100 | 100 | 200 |

Collect about 20% extra (around 480 candidates) because some rows will be excluded. Once `test.csv`
exists it is frozen; thresholds and models are selected on validation only.

## Candidate topics
- near: device settings (airplane mode, screen lock, bluetooth pairing), phone and video calls, money transfers
  and bill payment (the action, not a reminder), hotel or restaurant booking, installing or updating apps,
  photo and file backup, starting turn-by-turn navigation, translation.
- far: writing or debugging code, summarising documents, essay or poem writing, citation formatting,
  spreadsheet analysis, image editing, personal legal or medical review.
Each topic must be checked against train utterances before use (search `data/processed/train.csv`).

## Open questions for the team
- Validation ID acceptance target for the threshold (draft default: accept 95% of ID validation).
- Model owners' prediction files for OOD texts: confirm `confidence`, optional `logit_<intent>` columns in
  `label_to_id.json` order, and the file names.
- UNKNOWN spelling and invalid/error `status` handling with Member 4.
