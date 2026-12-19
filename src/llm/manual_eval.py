"""Manual (chat-based) LLM evaluation: build a blind test package, then score the pasted responses.

package: writes outputs/manual_package/<name>/ (+ .zip) with the system prompt, an utterance CSV WITHOUT gold
         labels, run instructions and a PROGRESS.md memory file. Gold labels stay in the repo.
score:   reads the model's JSON-line answers, joins them with gold labels and writes the same artifacts as
         evaluate_llm.py (outputs/llm/<run>/...). Missing, invalid or conflicting answers are kept and count
         as incorrect. Latency, tokens and cost are not measurable in a chat and are recorded as null.

  python -m src.llm.manual_eval package --split validation --n 300 --mode zero-shot --name val300_zeroshot
  python -m src.llm.manual_eval score --split validation --n 300 --mode zero-shot --responses answers.txt \
      --run-name llm_manual_val300 --model-version "<exact model name shown in the chat UI>" --run-date 2026-12-19
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from src.llm.evaluate_llm import compute_metrics, git_commit
from src.llm.prompts import ALL_LABELS, PROMPT_VERSION, UNKNOWN_LABEL, build_system_prompt, prompt_manifest, select_few_shot

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
PACKAGE_DIR = ROOT / "outputs" / "manual_package"
OUTPUT_DIR = ROOT / "outputs" / "llm"
BATCH_PROMPT_VERSION = f"{PROMPT_VERSION}-batch"

BATCH_RULES = """Input format: I will paste several utterances at a time as lines `sample_id<TAB>text` (or CSV rows `sample_id,text`).
Output format: for EVERY input line return exactly one JSON object on its own line and nothing else:
{"sample_id": "<the given id>", "intent": "<intent name>"}
Do not skip, merge, reorder or add lines. Do not add commentary, code fences or explanations. Classify each utterance independently."""


def load_subset(split, n, seed, input_csv=None):
    if input_csv:  # unlabeled OOD rows (sample_id,text[,...]); all rows, no sampling
        frame = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
        return frame.assign(label=frame["label"] if "label" in frame else "")
    frame = pd.read_csv(DATA_DIR / f"{split}.csv", dtype=str, keep_default_na=False)
    return frame.sample(n=min(n, len(frame)), random_state=seed).reset_index(drop=True)  # same sampling as evaluate_llm.py


def batch_system_prompt(mode, seed, allow_unknown=False):
    few_shot = select_few_shot(1, seed) if mode == "few-shot" else None
    single = build_system_prompt(allow_unknown, few_shot)
    single = single.replace('Respond with only a JSON object on one line: {"intent": "<intent name>"}. No other text.', "")
    return single.strip() + "\n\n" + BATCH_RULES, few_shot


def package(args):
    subset = load_subset(args.split, args.n, args.seed, args.input_csv)
    system, few_shot = batch_system_prompt(args.mode, args.seed, args.allow_unknown)
    if few_shot and args.split == "validation" and set(item["sample_id"] for item in few_shot) & set(subset["sample_id"]):
        raise SystemExit("few-shot examples must come from train only")
    out = PACKAGE_DIR / args.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "PROJECT_INSTRUCTIONS.md").write_text(system + "\n", encoding="utf-8")
    subset[["sample_id", "text"]].to_csv(out / "input_utterances.csv", index=False, encoding="utf-8")
    subset[["sample_id", "text"]].head(args.pilot).to_csv(out / "pilot_utterances.csv", index=False, encoding="utf-8")
    (out / "PROGRESS.md").write_text(f"""# Test progress (memory file)

Update this file after every group of utterances. If the chat is lost, continue from here.

- Package: {args.name} | split: {args.split} | examples: {len(subset)} | mode: {args.mode} | prompt: {BATCH_PROMPT_VERSION} | seed: {args.seed}
- Model used (exact name shown in the UI): ______
- Interface / plan: ______
- Date started: ______
- Web search / memory / tools OFF? ______

## Groups done
| group | first sample_id | last sample_id | rows | answer file saved | notes |
|---|---|---|---|---|---|
|  |  |  |  |  |  |

## Problems (refusals, skipped lines, format errors)
- 
""", encoding="utf-8")
    (out / "README.md").write_text(f"""# Blind intent-classification test package ({args.name})

Purpose: classify {len(subset)} Turkish utterances (Amazon MASSIVE tr-TR {args.split}) with a frontier model in a chat,
so the result can be compared with the small models. The gold labels are NOT in this package and must not be given to the chat.

## Setup
1. Create a NEW Claude project (or fresh chat). Turn off web search, memory and tools if possible, and do not attach other files.
2. Paste PROJECT_INSTRUCTIONS.md as the project instructions (or as the first message of a fresh chat).
3. Note the exact model name and date in PROGRESS.md.

## Run
1. Pilot: paste pilot_utterances.csv rows ({args.pilot}). Check that the reply is one JSON line per input and nothing else.
2. Then paste the rows of input_utterances.csv in groups (about 25-50 rows). Use a NEW chat for every few groups if the chat gets long; always reuse the same instructions.
3. Copy each reply unchanged into one text file (answers.txt), in any order. Do NOT fix, remove or re-ask answers: bad or missing lines are scored as wrong by design. If a whole group fails (refusal, truncated), re-run the whole group once and keep both attempts in the notes in PROGRESS.md.
4. Send answers.txt and PROGRESS.md back for scoring.

Do not tell the model the labels, expected accuracy or that this is a benchmark. Do not edit the instructions between groups.
""", encoding="utf-8")
    zip_path = shutil.make_archive(str(out), "zip", out)
    print(f"Package: {out}\nZip: {zip_path}\nExamples: {len(subset)} (pilot {args.pilot})")


def parse_answers(text):
    answers = {}
    for blob in re.findall(r"\{[^{}]*\}", text):
        try:
            item = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("sample_id"), str):
            answers.setdefault(item["sample_id"], []).append((blob, item.get("intent")))
    return answers


def score(args):
    subset = load_subset(args.split, args.n, args.seed, args.input_csv)
    text = "\n".join(Path(path).read_text(encoding="utf-8") for path in args.responses)
    answers = parse_answers(text)
    expected = set(subset["sample_id"])
    valid_labels = ALL_LABELS + [UNKNOWN_LABEL] if args.allow_unknown else ALL_LABELS
    records = []
    for row in subset.itertuples():
        found = answers.get(row.sample_id, [])
        labels = {intent for _, intent in found}
        if not found:
            label, status, raw, error = None, "error", None, "missing answer"
        elif len(labels) > 1:
            label, status, raw, error = None, "invalid", " | ".join(blob for blob, _ in found), "conflicting duplicate answers"
        else:
            label = found[0][1] if isinstance(found[0][1], str) else None
            status = "ok" if label in valid_labels else "invalid"
            raw, error = found[0][0], None if status == "ok" else "label not in the allowed intents"
        records.append({"sample_id": row.sample_id, "label": row.label, "predicted_label": label, "status": status, "raw_response": raw,
                        "input_tokens": None, "output_tokens": None, "latency_ms": None, "attempts": None, "error": error,
                        "model_version": args.model_version})
    frame = pd.DataFrame(records)
    out = OUTPUT_DIR / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"{args.split}_predictions_all.csv", index=False, encoding="utf-8")
    with open(out / f"{args.split}_responses.jsonl", "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    valid = frame[(frame["status"] == "ok") & frame["predicted_label"].isin(ALL_LABELS)]  # closed-set labels only; UNKNOWN stays in predictions_all.csv
    valid[["sample_id", "predicted_label"]].to_csv(out / f"{args.split}_predictions_valid_only.csv", index=False, encoding="utf-8")
    labeled = (subset["label"] != "").all()
    metrics = compute_metrics(frame, args.allow_unknown) if labeled else {"note": "no gold labels (OOD rows); score with src/ood/evaluate_ood.py"}
    system, few_shot = batch_system_prompt(args.mode, args.seed, args.allow_unknown)
    total = len(subset) if args.input_csv else len(pd.read_csv(DATA_DIR / f"{args.split}.csv"))
    summary = {"run_name": args.run_name, "split": args.split, "provider": "manual-chat", "model_version": args.model_version,
               "run_date": args.run_date, "mode": args.mode, "allow_unknown": args.allow_unknown, "prompt_version": BATCH_PROMPT_VERSION, "seed": args.seed,
               "subset": f"{len(frame)}/{total} examples ({'full ' + args.split + ' split' if len(frame) == total else 'seeded sample'})", "metrics": metrics,
               "unexpected_sample_ids_in_answers": sorted(set(answers) - expected),
               "tokens": None, "latency_ms_incl_network_and_retries": None,
               "pricing": {"estimated_cost_usd": None, "note": "subscription chat; tokens, latency and cost not measurable"},
               "git_commit": git_commit(), "responses_files": [str(p) for p in args.responses],
               "prompt": {**prompt_manifest(args.allow_unknown, few_shot), "system_prompt": system}}
    (out / f"{args.split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("package", "score"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=["validation", "test"], default="validation")
        p.add_argument("--n", type=int, default=300)
        p.add_argument("--mode", choices=["zero-shot", "few-shot"], default="zero-shot")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--allow-unknown", action="store_true", help="UNKNOWN-enabled prompt (OOD-style)")
        p.add_argument("--input-csv", help="unlabeled utterance CSV (e.g. data/ood/validation.csv) instead of a processed split")
    sub.choices["package"].add_argument("--name", required=True)
    sub.choices["package"].add_argument("--pilot", type=int, default=30)
    sub.choices["score"].add_argument("--responses", nargs="+", required=True)
    sub.choices["score"].add_argument("--run-name", required=True)
    sub.choices["score"].add_argument("--model-version", required=True)
    sub.choices["score"].add_argument("--run-date", required=True)
    args = parser.parse_args()
    if args.split == "test":
        print("WARNING: use the test split only after the team freezes prompts and settings.")
    package(args) if args.command == "package" else score(args)


if __name__ == "__main__":
    main()
