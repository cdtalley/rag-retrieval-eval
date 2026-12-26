"""CLI entry points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark_scifact import run_scifact_benchmark
from .demo import run_demo
from .evaluate import Pipeline, evaluate_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-retrieval-eval",
        description=("Measured retrieval quality: synthetic lab-ops corpus and BEIR SciFact"),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="Evaluate synthetic corpus and write docs/")
    demo.add_argument("--dense", choices=("auto", "fastembed", "hash"), default="auto")
    demo.add_argument("--out", type=Path, default=None)

    ev = sub.add_parser("eval", help="Print synthetic aggregate metrics as JSON")
    ev.add_argument("--dense", choices=("auto", "fastembed", "hash"), default="auto")

    sci = sub.add_parser(
        "scifact",
        help="Run BEIR SciFact public benchmark (downloads + caches the zip)",
    )
    sci.add_argument("--dense", choices=("auto", "fastembed", "hash"), default="auto")
    sci.add_argument("--out", type=Path, default=None, help="Output dir (default: docs/)")
    sci.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache dir for BEIR SciFact zip (default: ~/.cache/rag-retrieval-eval/beir)",
    )
    sci.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Use an already-extracted scifact/ directory (skip download)",
    )
    sci.add_argument("--split", choices=("test", "train"), default="test")

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        results = run_demo(dense_prefer=args.dense, out_dir=args.out)
        for name, m in results["aggregate"].items():
            print(
                f"{name}: recall@5={m['recall@5']:.4f} mrr={m['mrr']:.4f} "
                f"ndcg@10={m['ndcg@10']:.4f}"
            )
        print(f"dense: {results['dense']['note']}", file=sys.stderr)
        return 0

    if args.cmd == "eval":
        pipe = Pipeline.build(dense_prefer=args.dense)
        results = evaluate_pipeline(pipe)
        print(
            json.dumps(
                {
                    "dense": results["dense"],
                    "aggregate": results["aggregate"],
                    "by_kind": results["by_kind"],
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "scifact":
        results = run_scifact_benchmark(
            dense_prefer=args.dense,
            out_dir=args.out,
            cache_dir=args.cache_dir,
            data_dir=args.data_dir,
            split=args.split,
        )
        print(
            f"BEIR SciFact ({results['split']}): "
            f"{results['corpus']['n_documents']} docs, "
            f"{results['corpus']['n_queries']} queries",
            file=sys.stderr,
        )
        print(f"dense: {results['dense']['note']}", file=sys.stderr)
        for name in ("bm25", "dense", "hybrid"):
            m = results["aggregate"][name]
            lat = results["latency_ms"][name]["mean_ms"]
            print(
                f"{name:7s}  recall@5={m['recall@5']:.4f}  recall@10={m['recall@10']:.4f}  "
                f"mrr@10={m['mrr@10']:.4f}  ndcg@10={m['ndcg@10']:.4f}  "
                f"latency_ms={lat:.2f}"
            )
        out = args.out or Path("docs")
        print(f"wrote {out}/scifact_results.json and {out}/scifact_report.md", file=sys.stderr)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
