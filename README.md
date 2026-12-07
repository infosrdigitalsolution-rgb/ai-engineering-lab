# AI Engineering Lab

A serious applied AI engineering portfolio focused on systems that can be run, tested, measured, and inspected—not a collection of shallow demos.

## Engineering benchmark

See [Engineering Benchmark](./ENGINEERING_BENCHMARK.md) for a review of public US and China AI repositories and the quality gate adopted for this portfolio.

## Projects

| # | Project | Focus | Status |
|---|---|---|---|
| 01 | [Evidence-Based Knowledge Search](./projects/01-evidence-knowledge-search) | Semantic retrieval, embeddings, FastAPI, SQLite | Prototype; needs evaluation and hardening |
| 02 | [LLM Evaluation Workbench](./projects/02-llm-evaluation-workbench) | Dataset-driven model evaluation, metrics, latency, cost | Implemented; CI checks configured |
| 03 | Bounded Research Agent Platform | Tool orchestration, citations, guardrails, tracing | Planned |
| 04 | Local Model Serving & Performance Lab | Quantization, latency, throughput, memory measurement | Planned |

## Definition of done

A project is complete only after its tests pass, evaluation results are measured and documented, setup is reproducible, and limitations are explicit. A commit or a polished README alone does not count as completion.

## Principles

- Original implementation; learn from public architecture and engineering patterns.
- Measure quality, latency, throughput, and cost instead of guessing.
- Keep secrets out of Git.
- Separate fast offline tests from slower model/network integration tests.
- Prefer a few deep systems over hundreds of empty or repetitive repositories.
