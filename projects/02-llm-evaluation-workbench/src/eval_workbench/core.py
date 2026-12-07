from __future__ import annotations

import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class EvalCase:
    id: str
    input: str
    reference: str
    metadata: dict[str, str] | None = None


@dataclass
class ModelResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(Protocol):
    name: str
    def generate(self, prompt: str) -> ModelResponse: ...


class EchoProvider:
    """Deterministic offline provider used for tests and smoke runs."""
    name = "echo"

    def generate(self, prompt: str) -> ModelResponse:
        return ModelResponse(text=prompt.strip())


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 30.0):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, prompt: str) -> ModelResponse:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"model request failed: {exc}") from exc
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("provider returned an unexpected response shape") from exc
        usage = payload.get("usage") or {}
        return ModelResponse(
            text=str(text),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                case = EvalCase(
                    id=str(raw["id"]),
                    input=str(raw["input"]),
                    reference=str(raw["reference"]),
                    metadata=raw.get("metadata"),
                )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"invalid dataset row at line {line_number}: {exc}") from exc
            if not case.id or not case.input.strip():
                raise ValueError(f"empty id or input at line {line_number}")
            if case.id in seen:
                raise ValueError(f"duplicate case id: {case.id}")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError("dataset contains no evaluation cases")
    return cases


def normalize(text: str) -> str:
    return " ".join(text.casefold().strip().split())


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize(prediction).split()
    expected = normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    remaining = expected.copy()
    overlap = 0
    for token in predicted:
        if token in remaining:
            overlap += 1
            remaining.remove(token)
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def run_evaluation(
    cases: list[EvalCase],
    provider: Provider,
    input_price_per_1k: float = 0.0,
    output_price_per_1k: float = 0.0,
) -> dict:
    if input_price_per_1k < 0 or output_price_per_1k < 0:
        raise ValueError("token prices cannot be negative")
    results = []
    latencies: list[float] = []
    exact: list[float] = []
    f1_scores: list[float] = []
    estimated_cost = 0.0

    for case in cases:
        started = time.perf_counter()
        response = provider.generate(case.input)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)
        exact_score = float(normalize(response.text) == normalize(case.reference))
        f1_score = token_f1(response.text, case.reference)
        exact.append(exact_score)
        f1_scores.append(f1_score)
        in_tokens = response.input_tokens if response.input_tokens is not None else len(case.input.split())
        out_tokens = response.output_tokens if response.output_tokens is not None else len(response.text.split())
        estimated_cost += (in_tokens / 1000) * input_price_per_1k
        estimated_cost += (out_tokens / 1000) * output_price_per_1k
        results.append({
            "id": case.id,
            "input": case.input,
            "reference": case.reference,
            "prediction": response.text,
            "exact_match": exact_score,
            "token_f1": round(f1_score, 6),
            "latency_ms": round(latency_ms, 3),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
        })

    return {
        "schema_version": "1.0",
        "provider": provider.name,
        "case_count": len(cases),
        "metrics": {
            "exact_match": statistics.mean(exact),
            "token_f1": statistics.mean(f1_scores),
            "latency_ms_p50": percentile(latencies, 0.50),
            "latency_ms_p95": percentile(latencies, 0.95),
            "estimated_cost_usd": round(estimated_cost, 8),
        },
        "cases": results,
    }


def compare_reports(current: dict, baseline: dict, max_score_drop: float = 0.02) -> dict:
    current_score = float(current["metrics"]["token_f1"])
    baseline_score = float(baseline["metrics"]["token_f1"])
    drop = baseline_score - current_score
    return {
        "passed": drop <= max_score_drop,
        "baseline_token_f1": baseline_score,
        "current_token_f1": current_score,
        "score_drop": drop,
        "max_allowed_drop": max_score_drop,
    }


def write_report(report: dict, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
