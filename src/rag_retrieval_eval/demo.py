"""End-to-end demo: evaluate and write docs/results.json + docs/report.md + interactive JSON."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluate import Pipeline, evaluate_pipeline

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    return f"{line}\n{sep}\n{body}\n"


def write_report(results: dict, path: Path) -> None:
    agg = results["aggregate"]
    headers = [
        "Approach",
        "Recall@5",
        "Recall@10",
        "MRR",
        "nDCG@5",
        "nDCG@10",
    ]
    rows = []
    for name in ("bm25", "dense", "hybrid"):
        m = agg[name]
        rows.append(
            [
                name,
                f"{m['recall@5']:.4f}",
                f"{m['recall@10']:.4f}",
                f"{m['mrr']:.4f}",
                f"{m['ndcg@5']:.4f}",
                f"{m['ndcg@10']:.4f}",
            ]
        )

    kind_sections = []
    for kind, block in results["by_kind"].items():
        krows = []
        for name in ("bm25", "dense", "hybrid"):
            m = block[name]
            krows.append(
                [
                    name,
                    f"{m['recall@5']:.4f}",
                    f"{m['mrr']:.4f}",
                    f"{m['ndcg@10']:.4f}",
                ]
            )
        kind_sections.append(
            f"### {kind} queries\n\n" + _md_table(["Approach", "Recall@5", "MRR", "nDCG@10"], krows)
        )

    failures = [q for q in results["queries"] if q["failure_case"]]

    n_docs = results["corpus"]["n_documents"]
    n_chunks = results["corpus"]["n_chunks"]
    lines = [
        "# Retrieval evaluation report",
        "",
        f"Generated: {results['generated_at']}",
        "",
        f"Corpus: **{results['corpus']['label']}** - {n_docs} documents, "
        f"{n_chunks} chunks. All content is synthetic.",
        "",
        f"Dense backend: `{results['dense']['backend']}` / `{results['dense']['model_id']}`",
        results["dense"]["note"],
        "",
        "Queries scored (excluding intentional failure cases): "
        f"{results['n_queries_scored']}. Failure cases: {results['n_failure_cases']}.",
        "",
        "## Aggregate metrics",
        "",
        _md_table(headers, rows),
        f"Best by MRR: **{results['best_by_mrr']}**. "
        f"Best by nDCG@10: **{results['best_by_ndcg@10']}**.",
        "",
        "## Where approaches lose",
        "",
    ]
    for loss in results["where_approaches_lose"]:
        lines.append(
            f"- `{loss['approach']}` MRR {loss['mrr']:.4f} vs best "
            f"{loss['best_mrr']:.4f} (gap {loss['gap']:.4f})"
        )
    if not results["where_approaches_lose"]:
        lines.append("- All approaches tied on MRR.")
    lines.append("")
    lines.extend(kind_sections)
    lines.extend(
        [
            "",
            "## Intentional retrieval failures",
            "",
            "These questions are not answered by the corpus. Grounding must refuse.",
            "",
        ]
    )
    for fail_q in failures:
        hybrid = fail_q["approaches"]["hybrid"]
        ids = ", ".join(h["chunk_id"] for h in hybrid["hits"][:3]) or "(none)"
        lines.extend(
            [
                f"Query `{fail_q['id']}`: {fail_q['text']}",
                "",
                f"Hybrid top-3 chunk ids: {ids}",
                "",
                f"Grounded answer (hybrid): grounded={hybrid['grounded_answer']['grounded']}",
                f"> {hybrid['grounded_answer']['answer']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Limits",
            "",
            "- Labels are author-written on a synthetic corpus; they are not a client gold set.",
            "- Extractive grounding is overlap-based, not an LLM generator.",
            "- Metrics describe this corpus and these queries only.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def interactive_payload(results: dict) -> dict:
    """Slimmer JSON for the site picker: queries + hits + metrics per approach."""
    queries = []
    for q in results["queries"]:
        approaches = {}
        for name, payload in q["approaches"].items():
            approaches[name] = {
                "metrics": payload["metrics"],
                "hits": [
                    {
                        "chunk_id": h["chunk_id"],
                        "title": h["title"],
                        "score": h["score"],
                        "rank": h["rank"],
                        "text": h["text"][:320] + ("…" if len(h["text"]) > 320 else ""),
                        "relevant": h["chunk_id"] in q["relevant"],
                    }
                    for h in payload["hits"][:5]
                ],
                "grounded_answer": payload["grounded_answer"],
            }
        queries.append(
            {
                "id": q["id"],
                "text": q["text"],
                "kind": q["kind"],
                "failure_case": q["failure_case"],
                "notes": q["notes"],
                "relevant": q["relevant"],
                "approaches": approaches,
            }
        )
    return {
        "aggregate": results["aggregate"],
        "by_kind": results["by_kind"],
        "dense": results["dense"],
        "corpus": results["corpus"],
        "best_by_mrr": results["best_by_mrr"],
        "best_by_ndcg@10": results["best_by_ndcg@10"],
        "queries": queries,
    }


def run_demo(*, dense_prefer: str = "auto", out_dir: Path | None = None) -> dict:
    out = out_dir or DOCS
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline.build(dense_prefer=dense_prefer)
    results = evaluate_pipeline(pipe, k=10)
    results["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results["package"] = "rag-retrieval-eval"

    (out / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "interactive.json").write_text(
        json.dumps(interactive_payload(results), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(results, out / "report.md")
    return results


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Run measured RAG retrieval demo")
    p.add_argument(
        "--dense",
        choices=("auto", "fastembed", "hash"),
        default="auto",
        help="Dense backend preference",
    )
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    results = run_demo(dense_prefer=args.dense, out_dir=args.out)
    agg = results["aggregate"]
    print(f"dense backend: {results['dense']['backend']} ({results['dense']['model_id']})")
    print(results["dense"]["note"])
    for name in ("bm25", "dense", "hybrid"):
        m = agg[name]
        print(
            f"{name:7s}  recall@5={m['recall@5']:.4f}  mrr={m['mrr']:.4f}  "
            f"ndcg@10={m['ndcg@10']:.4f}"
        )
    print(f"wrote {DOCS if args.out is None else args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
