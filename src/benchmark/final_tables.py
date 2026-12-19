"""Build the final test comparison (ID quality, OOD decisions, CPU latency, LLM tokens) from saved results."""
import json
import pandas as pd

LOCAL = {  # model -> (ID test metrics dir, OOD test result, validation comparison row prefix)
    "tfidf": ("tfidf", "tfidf_msp", "tfidf_charwb35_c5_seed42"),
    "textcnn": ("textcnn", "textcnn_msp", "textcnn_lr002_seed42"),
    "bilstm": ("bilstm", "bilstm_msp", "bilstm_lr002_seed42"),
    "distilberturk": ("distilberturk", "distilberturk_energy", "distilberturk_sweep_lr3e5_bs16_seed42_freeze_reload"),
    "berturk": ("berturk", "berturk_energy", "berturk_sweep_lr3e5_bs16_seed42_freeze_reload"),
}
val = pd.read_csv("results/llm_benchmark/comparison_validation.csv").set_index("model")
rows = []
for m, (idn, ood, vrow) in LOCAL.items():
    t = json.load(open(f"outputs/metrics/final_{idn}/test_metrics.json"))
    o = json.load(open(f"results/ood/{ood}_test_final.json"))["overall"]
    v = val.loc[vrow]
    rows.append(dict(model=m, id_test_accuracy=t["accuracy"], id_test_macro_f1_60=t["macro_f1_60"], ood_score="energy" if "energy" in ood else "msp",
                     id_false_rejection=o["id_false_rejection_rate"], ood_false_acceptance=o["ood_false_acceptance_rate"], auroc=o["auroc"], aupr_ood=o["aupr_ood"],
                     cpu_b1_p50_ms=v.p50_ms, cpu_b1_p95_ms=v.p95_ms, params=v.params, checkpoint_mb=v.checkpoint_mb, tokens="n/a", cost_usd="n/a (local)"))
s = json.load(open("results/llm_benchmark/runs/llm_codex_testfull_v2_zeroshot/test_summary.json"))
u = json.load(open("results/llm_benchmark/runs/llm_codex_testfull_v2_unknown/test_summary.json"))
d = json.load(open("results/ood/llm_codex_v2_unknown_test.json"))["overall"]
tok = sum(json.load(open(f"results/llm_benchmark/runs/{r}/test_summary.json"))["tokens"]["total_reported_by_codex_exec"]
          for r in ("llm_codex_testfull_v2_zeroshot", "llm_codex_testfull_v2_unknown", "llm_codex_oodtest_v2_unknown"))
rows.append(dict(model="codex gpt-6.3-astra (zero-shot, prompt v2)", id_test_accuracy=s["metrics"]["accuracy_failures_incorrect"],
                 id_test_macro_f1_60=s["metrics"]["macro_f1_60_failures_incorrect"], ood_score="UNKNOWN decision (no score)",
                 id_false_rejection=d["id_false_rejection_rate"], ood_false_acceptance=d["ood_false_acceptance_rate"], auroc="n/a", aupr_ood="n/a",
                 cpu_b1_p50_ms="unavailable", cpu_b1_p95_ms="unavailable", params="unavailable", checkpoint_mb="unavailable", tokens=tok, cost_usd="unavailable (subscription)"))
df = pd.DataFrame(rows)
df.to_csv("results/final_test/final_comparison.csv", index=False)
open("results/final_test/final_comparison.md", "w", encoding="utf-8").write(df.to_markdown(index=False, floatfmt=".4f"))
print(df.to_markdown(index=False, floatfmt=".4f"))
