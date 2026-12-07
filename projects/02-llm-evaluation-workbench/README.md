# Project 02 — LLM Evaluation Workbench

A reproducible evaluation harness for comparing language-model configurations against a versioned JSONL dataset. It records each case, model response, latency, token estimates, cost estimates, and task metrics, then emits a machine-readable report.

The core runner is provider-agnostic. A deterministic local provider makes the full workflow testable offline; an OpenAI-compatible HTTP adapter can connect to a configured endpoint.

## Why this is an engineering project

A model demo proves that one prompt worked once. An evaluation workbench makes quality measurable across a fixed set of cases and detects regressions when prompts, models, or settings change.

## Features

- Versionable JSONL evaluation datasets.
- Provider interface with offline deterministic and OpenAI-compatible adapters.
- Exact-match and token F1 metrics for reference-based tasks.
- Per-case latency and aggregate p50/p95 latency.
- Optional estimated input/output token cost.
- JSON reports with configuration and run metadata.
- Baseline comparison for score and latency regressions.
- Offline unit tests; network integration is opt-in.

## Quick start

Python 3.10+:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

Run the included offline example:

```bash
python -m eval_workbench run \
  --dataset data/sample.jsonl \
  --provider echo \
  --output reports/sample-run.json
```

Run tests:

```bash
pytest
```

## OpenAI-compatible endpoint

Set `LLM_BASE_URL`, `LLM_MODEL`, and optionally `LLM_API_KEY`. The adapter uses the chat-completions-compatible `/chat/completions` route.

```bash
# PowerShell
$env:LLM_BASE_URL="https://your-provider.example/v1"
$env:LLM_MODEL="your-model"
$env:LLM_API_KEY="your-key"
python -m eval_workbench run --dataset data/sample.jsonl --provider openai-compatible --output reports/live.json
```

Never put API keys in source files or commit them to Git.

## Dataset format

One JSON object per line:

```json
{"id":"capital-001","input":"What is the capital of France?","reference":"Paris"}
```

Each case requires a unique `id`, an `input`, and a `reference`. Optional `metadata` can hold task tags.

## Report interpretation

- `exact_match`: normalized exact match rate.
- `token_f1`: average token-level F1 against references.
- `latency_ms_p50/p95`: observed response latency percentiles.
- `estimated_cost_usd`: estimate based on configured per-1K-token prices; zero unless prices are supplied.

Token counts are approximate unless a provider returns authoritative usage. Similarity metrics are not a substitute for human review on open-ended tasks.

## Limitations

This starter focuses on single-turn reference-based tasks. It does not claim to evaluate reasoning quality comprehensively. Add task-specific graders, human review, safety tests, multilingual datasets, and repeated trials before using results for high-stakes model selection.
