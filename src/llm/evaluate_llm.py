"""Evaluate an LLM on MASSIVE tr-TR intent classification.

Every attempted example is kept (status ok / invalid / error). Invalid or failed
responses are never dropped or coerced to a label; they count as incorrect in the
full-split metrics. Paid providers need --max-samples and --approved-budget-usd.

Smoke test without any API:  python -m src.llm.evaluate_llm --provider mock --split validation --max-samples 50 --run-name llm_mock_smoke
"""
import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.llm.prompts import (ALL_LABELS, PROMPT_VERSION, UNKNOWN_LABEL, build_system_prompt,
                             build_user_message, prompt_manifest, select_few_shot)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs" / "llm"
INVALID_PLACEHOLDER = "__INVALID__"


def parse_response(raw, allow_unknown):
    """Return (parsed_label, status). status is 'ok' or 'invalid'."""
    if raw is None:
        return None, "invalid"
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    candidate = text[start:end + 1] if start != -1 and end > start else text
    try:
        value = json.loads(candidate)
        label = value.get("intent") if isinstance(value, dict) else None
    except json.JSONDecodeError:
        label = None
    if not isinstance(label, str):
        return None, "invalid"
    label = label.strip()
    if label in ALL_LABELS or (allow_unknown and label == UNKNOWN_LABEL):
        return label, "ok"
    return label, "invalid"


class MockProvider:
    """Offline stand-in: returns the gold label ~80% of the time, garbage otherwise. Tests plumbing only."""
    model_id = "mock"

    def __init__(self, gold_by_text, seed=0):
        self.gold, self.rng = gold_by_text, random.Random(seed)

    def complete(self, system, user):
        text = user.removeprefix("Utterance: ")
        roll = self.rng.random()
        if roll < 0.8:
            raw = json.dumps({"intent": self.gold[text]})
        elif roll < 0.9:
            raw = json.dumps({"intent": self.rng.choice(ALL_LABELS)})
        else:
            raw = "not json"
        return {"raw": raw, "input_tokens": len(system.split()) + len(user.split()), "output_tokens": 8}


class AnthropicProvider:
    def __init__(self, model_id, max_tokens=32):
        import anthropic  # imported lazily; install separately, key from env only
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("Set ANTHROPIC_API_KEY in the environment.")
        self.client, self.model_id, self.max_tokens = anthropic.Anthropic(max_retries=0), model_id, max_tokens

    def complete(self, system, user):
        response = self.client.messages.create(
            model=self.model_id, max_tokens=self.max_tokens, temperature=0, system=system,
            messages=[{"role": "user", "content": user}])
        return {"raw": "".join(block.text for block in response.content if block.type == "text"),
                "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}


def call_with_retries(provider, system, user, max_retries, backoff):
    """Returns (result_or_None, attempts, error_or_None, total_latency_ms incl. retries)."""
    started = time.perf_counter()
    error = None
    for attempt in range(1, max_retries + 2):
        try:
            return provider.complete(system, user), attempt, None, (time.perf_counter() - started) * 1000
        except Exception as exc:  # record, retry, never drop
            error = f"{type(exc).__name__}: {exc}"
            if attempt <= max_retries:
                time.sleep(backoff * attempt)
    return None, max_retries + 1, error, (time.perf_counter() - started) * 1000


def compute_metrics(frame, allow_unknown):
    """Full-split metrics; invalid/error/UNKNOWN rows count as incorrect (placeholder label, false negative for the true class)."""
    y_true = frame["label"].tolist()
    y_pred = [p if (s == "ok" and p in ALL_LABELS) else INVALID_PLACEHOLDER for p, s in zip(frame["predicted_label"], frame["status"])]
    attempted = len(frame)
    ok = int((frame["status"] == "ok").sum())
    metrics = {
        "attempted": attempted, "ok": ok, "invalid": int((frame["status"] == "invalid").sum()),
        "error": int((frame["status"] == "error").sum()), "unknown_decisions": int((frame["predicted_label"] == UNKNOWN_LABEL).sum()),
        "coverage": ok / attempted if attempted else None,
        "accuracy_failures_incorrect": accuracy_score(y_true, y_pred),
        "macro_f1_60_failures_incorrect": f1_score(y_true, y_pred, labels=ALL_LABELS, average="macro", zero_division=0),
    }
    valid = frame[frame["predicted_label"].isin(ALL_LABELS) & (frame["status"] == "ok")]
    metrics["valid_only_accuracy"] = accuracy_score(valid["label"], valid["predicted_label"]) if len(valid) else None
    metrics["valid_only_note"] = f"computed on {len(valid)}/{attempted} examples; not a full-split score"
    return metrics


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["mock", "anthropic"], required=True)
    parser.add_argument("--model", help="exact model ID (required for paid providers)")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--mode", choices=["zero-shot", "few-shot"], default="zero-shot")
    parser.add_argument("--allow-unknown", action="store_true", help="UNKNOWN-enabled prompt (OOD-style); default is ID-only")
    parser.add_argument("--shots-per-label", type=int, default=1)
    parser.add_argument("--max-samples", type=int, help="first N rows after a seeded shuffle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--approved-budget-usd", type=float, help="team-approved budget; required for paid providers")
    parser.add_argument("--price-input-per-mtok", type=float, help="USD per 1M input tokens (record date in --price-date)")
    parser.add_argument("--price-output-per-mtok", type=float)
    parser.add_argument("--price-date")
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    paid = args.provider != "mock"
    if paid:
        if not args.model or args.approved_budget_usd is None:
            raise SystemExit("Paid providers require --model and --approved-budget-usd (no paid calls without approved budget).")
        if args.max_samples is None:
            raise SystemExit("Paid providers require --max-samples; run a small pilot first.")
    if args.split == "test":
        print("WARNING: test split must only be used after the team freezes prompts and settings.")

    frame = pd.read_csv(DATA_DIR / f"{args.split}.csv", dtype=str, keep_default_na=False)
    if args.max_samples:
        frame = frame.sample(n=min(args.max_samples, len(frame)), random_state=args.seed).reset_index(drop=True)
    few_shot = select_few_shot(args.shots_per_label, args.seed) if args.mode == "few-shot" else None
    system = build_system_prompt(args.allow_unknown, few_shot)

    provider = AnthropicProvider(args.model) if args.provider == "anthropic" else MockProvider(dict(zip(frame["text"], frame["label"])))
    out_dir = OUTPUT_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    records, spent = [], 0.0
    with open(out_dir / f"{args.split}_responses.jsonl", "w", encoding="utf-8") as log:
        for row in frame.itertuples():
            result, attempts, error, latency = call_with_retries(provider, system, build_user_message(row.text), args.max_retries, backoff=2.0)
            if result is None:
                label, status = None, "error"
            else:
                label, status = parse_response(result["raw"], args.allow_unknown)
            in_tok, out_tok = (result["input_tokens"], result["output_tokens"]) if result else (None, None)
            if paid and result and args.price_input_per_mtok is not None:
                spent += (in_tok * args.price_input_per_mtok + out_tok * (args.price_output_per_mtok or 0)) / 1e6
            record = {"sample_id": row.sample_id, "label": row.label, "predicted_label": label, "status": status,
                      "raw_response": result["raw"] if result else None, "input_tokens": in_tok, "output_tokens": out_tok,
                      "latency_ms": round(latency, 2), "attempts": attempts, "error": error, "model_version": provider.model_id}
            records.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            if paid and spent > args.approved_budget_usd:
                print(f"Budget exceeded (${spent:.4f} > ${args.approved_budget_usd}); stopping. Remaining examples NOT attempted.")
                break

    result_frame = pd.DataFrame(records)
    result_frame.to_csv(out_dir / f"{args.split}_predictions_all.csv", index=False, encoding="utf-8")
    metrics = compute_metrics(result_frame, args.allow_unknown)
    latencies = result_frame["latency_ms"]
    summary = {
        "run_name": args.run_name, "split": args.split, "provider": args.provider, "model_version": provider.model_id,
        "mode": args.mode, "allow_unknown": args.allow_unknown, "prompt_version": PROMPT_VERSION, "seed": args.seed,
        "subset": f"{len(result_frame)}/{len(pd.read_csv(DATA_DIR / f'{args.split}.csv'))} examples (seeded sample)" if args.max_samples else "full split",
        "metrics": metrics,
        "tokens": {"input": int(result_frame["input_tokens"].sum()), "output": int(result_frame["output_tokens"].sum())},
        "latency_ms_incl_network_and_retries": {"p50": float(latencies.quantile(0.5)), "p95": float(latencies.quantile(0.95))},
        "pricing": {"input_per_mtok_usd": args.price_input_per_mtok, "output_per_mtok_usd": args.price_output_per_mtok,
                    "price_date": args.price_date, "estimated_cost_usd": spent if paid else None},
        "git_commit": git_commit(), "command": f"{args.provider} " + " ".join(f"{k}={v}" for k, v in vars(args).items() if v is not None),
        "prompt": prompt_manifest(args.allow_unknown, few_shot),
    }
    with open(out_dir / f"{args.split}_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    # Closed-set file for the shared strict evaluator: valid ID labels only, so it is NOT a full-split file unless coverage is 100%.
    valid = result_frame[(result_frame["status"] == "ok") & result_frame["predicted_label"].isin(ALL_LABELS)]
    valid[["sample_id", "predicted_label"]].to_csv(out_dir / f"{args.split}_predictions_valid_only.csv", index=False, encoding="utf-8")

    print(f"Run: {args.run_name} ({provider.model_id}) on {summary['subset']}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
