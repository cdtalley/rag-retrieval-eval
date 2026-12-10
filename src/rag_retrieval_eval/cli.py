"""CLI entry points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .demo import run_demo
from .evaluate import Pipeline, evaluate_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-retrieval-eval",
        description="Measured retrieval quality on a synthetic lab-ops corpus",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="Evaluate and write docs/")
    demo.add_argument("--dense", choices=("auto", "fastembed", "hash"), default="auto")
    demo.add_argument("--out", type=Path, default=None)

    ev = sub.add_parser("eval", help="Print aggregate metrics as JSON")
    ev.add_argument("--dense", choices=("auto", "fastembed", "hash"), default="auto")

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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
