| model | mode | id_test_rows | id_test_accuracy | id_test_macro_f1_60 | ood_score | id_coverage | id_failure_rate | id_false_rejection | ood_test_rows | ood_false_acceptance | ood_near_false_acceptance | ood_far_false_acceptance | auroc | aupr_ood | cpu_b1_p50_ms | cpu_b1_p95_ms | params | checkpoint_mb | tokens | cost_usd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tfidf | Closed-set quality + frozen rejection | 2974 | 0.8262 | 0.7889 | msp | 0.9455 | 0.0000 | 0.0545 | 198 | 0.4394 | 0.4646 | 0.4141 | 0.9211 | 0.4276 | 0.5511 | 0.6231 | unavailable | 21.8400 | n/a | n/a (local) |
| textcnn | Closed-set quality + frozen rejection | 2974 | 0.7545 | 0.7175 | msp | 0.9519 | 0.0000 | 0.0481 | 198 | 0.6869 | 0.6263 | 0.7475 | 0.8397 | 0.2160 | 0.3958 | 0.4453 | 329340 | 1.4000 | n/a | n/a (local) |
| bilstm | Closed-set quality + frozen rejection | 2974 | 0.7512 | 0.7119 | msp | 0.9496 | 0.0000 | 0.0504 | 198 | 0.7879 | 0.7677 | 0.8081 | 0.7925 | 0.1785 | 0.4396 | 0.5430 | 330428 | 1.4100 | n/a | n/a (local) |
| distilberturk | Closed-set quality + frozen rejection | 2974 | 0.8531 | 0.7702 | energy | 0.9455 | 0.0000 | 0.0545 | 198 | 0.4394 | 0.3535 | 0.5253 | 0.9011 | 0.3810 | 17.6526 | 20.9523 | 68134716 | 273.3100 | n/a | n/a (local) |
| berturk | Closed-set quality + frozen rejection | 2974 | 0.8662 | 0.8242 | energy | 0.9506 | 0.0000 | 0.0494 | 198 | 0.3434 | 0.2727 | 0.4141 | 0.9184 | 0.4770 | 32.4815 | 39.8559 | 110663484 | 443.4400 | n/a | n/a (local) |
| Codex gpt-6.3-astra (zero-shot, prompt v2) | ID-only | 2974 | 0.8954 | 0.8676 | n/a | 1.0000 | 0.0000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | unavailable | unavailable | unavailable | unavailable | 898938 | unavailable (subscription) |
| Codex gpt-6.3-astra (zero-shot, prompt v2) | UNKNOWN-enabled | 2974 | 0.8134 | 0.8300 | UNKNOWN decision | 0.9055 | 0.0753 | 0.0192 | 198 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a | unavailable | unavailable | unavailable | unavailable | 624513 | unavailable (subscription) |

Local ID quality is measured before rejection. ID decision coverage and false rejection use the frozen rejection rule. CPU timings use the common validation workload.

For Codex, ID accuracy and Macro-F1 count failures and any ID UNKNOWN decisions as wrong. Coverage is the share of ID rows with an accepted label. The UNKNOWN-enabled token total includes the separate OOD package.
