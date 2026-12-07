from __future__ import annotations

import argparse
import os
import sys

from eval_workbench.core import (
    EchoProvider, OpenAICompatibleProvider, load_dataset, run_evaluation, write_report
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-workbench")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run a dataset evaluation")
    run.add_argument("--dataset", required=True)
    run.add_argument("--provider", choices=["echo", "openai-compatible"], default="echo")
    run.add_argument("--output", required=True)
    run.add_argument("--input-price-per-1k", type=float, default=0.0)
    run.add_argument("--output-price-per-1k", type=float, default=0.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        cases = load_dataset(args.dataset)
        if args.provider == "echo":
            provider = EchoProvider()
        else:
            base_url = os.getenv("LLM_BASE_URL", "")
            model = os.getenv("LLM_MODEL", "")
            if not base_url or not model:
                raise ValueError("set LLM_BASE_URL and LLM_MODEL for openai-compatible provider")
            provider = OpenAICompatibleProvider(base_url, model, os.getenv("LLM_API_KEY", ""))
        report = run_evaluation(
            cases, provider, args.input_price_per_1k, args.output_price_per_1k
        )
        report["model"] = os.getenv("LLM_MODEL", args.provider)
        write_report(report, args.output)
        print(f"Evaluated {report['case_count']} cases; token F1={report['metrics']['token_f1']:.3f}")
        print(f"Report: {args.output}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
