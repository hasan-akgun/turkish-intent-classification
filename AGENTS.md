# Agent instructions

## Start here
This repository is a shared NLP and Deep Learning course project. Read [project context](docs/PROJECT.md), [experiment and integration contract](docs/EXPERIMENT_PROTOCOL.md), and the workstream matching the current branch before changing code. All documentation, code identifiers, and experiment metadata should be in English; Turkish dataset utterances must remain Turkish.

| Branch | Owner | Workstream |
|---|---|---|
| feature/classical-neural-baselines | Member 1 | [Classical and neural baselines](docs/workstreams/01-baselines.md) |
| feature/transformer-models | Member 2 (Hasan Akgun) | [Transformer models](docs/workstreams/02-transformers.md) |
| feature/ood-detection | Member 3 | [OOD detection](docs/workstreams/03-ood.md) |
| feature/llm-benchmark | Member 4 | [LLM and benchmark](docs/workstreams/04-llm-benchmark.md) |

## Working rules
- Inspect the current branch, git status, existing implementation and relevant documentation first. Never assume a planned file exists. Preserve unrelated changes; work only within the assigned scope.
- Keep official MASSIVE splits and configs/label_to_id.json unchanged. Fit on train, select configurations and thresholds on validation, and use test only after the team freezes configurations.
- Use the shared ID evaluator for valid closed-set predictions. Follow the separate OOD and invalid-response policies in the protocol.
- Prefer small, reproducible Python modules and CLI entry points over duplicating pipelines. Match existing conventions; avoid unnecessary abstractions, dependencies and broad refactors.
- Coordinate changes to shared interfaces, label mappings, dependencies and evaluator with all affected owners before implementation.
- Never commit credentials, large checkpoints, downloaded datasets, or generated outputs. Never fabricate results or claim experiments ran when they did not.
- Run a small smoke test before expensive experiments; report exactly what was tested and any blockers. Do not initiate paid API calls or large training jobs without an agreed resource budget.
- Commit narrowly scoped changes on the assigned branch; use a pull request to main. Do not merge, delete branches, force-push, or change another member's work without explicit authorization.
- In each handoff, report changed files, commands, actual results, artifacts, remaining tasks and dependencies. Keep the workstream checklist current.
