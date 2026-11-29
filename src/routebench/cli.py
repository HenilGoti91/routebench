"""RouteBench command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routebench.analysis import (
    generate_result_plots,
    load_benchmark_results,
    summarize_results,
)
from routebench.benchmark import run_benchmark
from routebench.data.audit import audit_amazon_directory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="routebench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit-data", help="Audit an Amazon dataset input"
    )
    audit_parser.add_argument("--input", required=True, type=Path)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Run benchmark experiments"
    )
    benchmark_parser.add_argument("--config", required=True, type=Path)
    analysis_parser = subparsers.add_parser(
        "analyze-results", help="Summarize saved benchmark results"
    )
    analysis_parser.add_argument("--input", required=True, type=Path)
    analysis_parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "audit-data":
        report = audit_amazon_directory(args.input)
        output = Path("data/processed/amazon_audit.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Audit report written to {output}")
    if args.command == "benchmark":
        report = run_benchmark(args.config)
        output = Path("results") / "benchmark.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"Benchmark results written to {output}")
    if args.command == "analyze-results":
        frame = load_benchmark_results(args.input)
        summary = summarize_results(frame)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = args.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        plots = generate_result_plots(frame, args.output_dir)
        print(json.dumps(summary, indent=2))
        print(f"Analysis written to {summary_path}")
        for plot in plots:
            print(f"Plot written to {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
