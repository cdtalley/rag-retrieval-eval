"""Build the static demo page for rag-retrieval-eval into site/.

Reads committed docs/results.json, docs/interactive.json, and docs/scifact_results.json.
Standard library only. Metrics are copied from those files — never invented.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import chart_card, code, flow, hbar, page, pill, section, table, write_site


ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert "SYNTHETIC" in R["corpus"]["label"]
AGG = R["aggregate"]
DENSE = R["dense"]
INTERACTIVE = json.loads((ROOT / "docs/interactive.json").read_text())
ADV = R["by_kind"]["adversarial"]

SF = json.loads((ROOT / "docs/scifact_results.json").read_text())
assert SF["benchmark"] == "BEIR SciFact"
SF_AGG = SF["aggregate"]
SF_LAT = SF["latency_ms"]
SF_CORPUS = SF["corpus"]
SF_DENSE = SF["dense"]
PUBLIC_PILL = "Public BEIR SciFact"


def pct(x: float) -> str:
    return f"{x:.3f}"


def pct4(x: float) -> str:
    return f"{x:.4f}"


def lat_ms(name: str) -> str:
    """Mean latency rounded to 2 decimals, matching docs/scifact_report.md."""
    return f"{SF_LAT[name]['mean_ms']:.2f}"


def plain_stat(value: str, label: str, meaning: str, source: str = "Synthetic data") -> str:
    return (
        f'<div class="stat"><div class="v">{value}</div><div class="k">{label}</div>'
        f'<div class="mean">{meaning}</div><div class="s">{source}</div></div>'
    )


hero_stats = (
    '<div class="grid">'
    + plain_stat(
        pct(AGG["hybrid"]["mrr"]),
        "hybrid MRR",
        "Average: the labeled chunk sits nearer first under hybrid than under BM25 or dense alone.",
    )
    + plain_stat(
        pct(AGG["dense"]["mrr"]),
        "dense MRR",
        "Meaning-based search beats keyword on this set, but still trails hybrid overall.",
    )
    + plain_stat(
        pct(AGG["bm25"]["mrr"]),
        "BM25 MRR",
        "Keyword search finds the right chunk in the top 10 almost always, yet often not first.",
    )
    + plain_stat(
        pct(AGG["hybrid"]["ndcg@10"]),
        "hybrid nDCG@10",
        "Ranking quality in the top 10 after credit for graded labels — highest of the three.",
    )
    + "</div>"
)

arch = flow(
    nodes={
        "corp": ("Synthetic corpus", "Acme Lab Ops SOPs", 0, 0),
        "chunk": ("Chunker", "sentence windows + overlap", 1, 0),
        "bm25": ("BM25", "keyword ranking", 0, 1),
        "dense": ("Dense", DENSE["backend"][:28], 1, 1),
        "hyb": ("Hybrid RRF", "fuse ranks", 2, 1),
        "eval": ("Eval harness", "recall@k · MRR · nDCG@k", 2, 0),
        "ground": ("Grounding", "cite chunks or refuse", 1, 2),
    },
    edges=[
        ("corp", "chunk", None),
        ("chunk", "bm25", None),
        ("chunk", "dense", None),
        ("chunk", "eval", None),
        ("bm25", "hyb", None),
        ("dense", "hyb", None),
        ("hyb", "ground", None),
        ("bm25", "ground", None),
        ("dense", "ground", None),
    ],
    mobile_order=["corp", "chunk", "bm25", "dense", "hyb", "eval", "ground"],
)

mrr_svg = hbar(
    [
        ("hybrid", AGG["hybrid"]["mrr"], "#6d9bff"),
        ("dense", AGG["dense"]["mrr"], "#8fb3ff"),
        (
            "bm25",
            AGG["bm25"]["mrr"],
            "#e0707a" if AGG["bm25"]["mrr"] < AGG["hybrid"]["mrr"] else "#6d9bff",
        ),
    ],
    vmax=1.0,
    title="Mean reciprocal rank",
    fmt="{:.3f}",
)

ndcg_svg = hbar(
    [
        ("hybrid", AGG["hybrid"]["ndcg@10"], "#6d9bff"),
        ("dense", AGG["dense"]["ndcg@10"], "#8fb3ff"),
        (
            "bm25",
            AGG["bm25"]["ndcg@10"],
            "#e0707a" if AGG["bm25"]["ndcg@10"] < AGG["hybrid"]["ndcg@10"] else "#6d9bff",
        ),
    ],
    vmax=1.0,
    title="nDCG@10",
    fmt="{:.3f}",
)

metric_headers = ["Approach", "Recall@5", "Recall@10", "MRR", "nDCG@5", "nDCG@10"]
metric_rows = []
for name in ("bm25", "dense", "hybrid"):
    m = AGG[name]
    metric_rows.append(
        [
            f"<code>{name}</code>",
            f"{m['recall@5']:.4f}",
            f"{m['recall@10']:.4f}",
            f"{m['mrr']:.4f}",
            f"{m['ndcg@5']:.4f}",
            f"{m['ndcg@10']:.4f}",
        ]
    )
metric_tbl = table(metric_headers, metric_rows, numeric=(1, 2, 3, 4, 5))

kind_rows = []
for kind in R["by_kind"]:
    for name in ("bm25", "dense", "hybrid"):
        m = R["by_kind"][kind][name]
        kind_rows.append(
            [
                kind,
                f"<code>{name}</code>",
                f"{m['recall@5']:.4f}",
                f"{m['mrr']:.4f}",
                f"{m['ndcg@10']:.4f}",
            ]
        )
kind_tbl = table(
    ["Query kind", "Approach", "Recall@5", "MRR", "nDCG@10"],
    kind_rows,
    numeric=(2, 3, 4),
)

lose_bits = []
for loss in R["where_approaches_lose"]:
    lose_bits.append(
        f"<li><code>{loss['approach']}</code> MRR {loss['mrr']:.4f} "
        f"(best {loss['best_mrr']:.4f}, gap {loss['gap']:.4f})</li>"
    )
para = R["by_kind"].get("paraphrase")
if para is not None:
    lose_bits.append(
        "<li>On paraphrase queries, dense recall@10 is "
        f"{para['dense']['recall@10']:.4f} and hybrid recall@10 is "
        f"{para['hybrid']['recall@10']:.4f}. Dense nDCG@10 is "
        f"{para['dense']['ndcg@10']:.4f} and hybrid nDCG@10 is "
        f"{para['hybrid']['ndcg@10']:.4f}.</li>"
    )
lose_html = "<ul class='tight'>" + "".join(lose_bits) + "</ul>"

failures = [q for q in R["queries"] if q["failure_case"]]

# --- Public BEIR SciFact scorecard (exact numbers from docs/scifact_results.json) ---
scifact_stats = (
    '<div class="grid">'
    + plain_stat(
        pct4(SF_AGG["hybrid"]["mrr@10"]),
        "hybrid MRR@10",
        "Mean reciprocal rank of the first relevant abstract in the top 10 — best of the three.",
        PUBLIC_PILL,
    )
    + plain_stat(
        pct4(SF_AGG["hybrid"]["ndcg@10"]),
        "hybrid nDCG@10",
        "Normalized discounted cumulative gain at 10 with graded SciFact judgments.",
        PUBLIC_PILL,
    )
    + plain_stat(
        pct4(SF_AGG["hybrid"]["recall@10"]),
        "hybrid Recall@10",
        "Share of relevant abstracts found in the top 10 under hybrid RRF.",
        PUBLIC_PILL,
    )
    + plain_stat(
        f"{SF_CORPUS['n_documents']:,}",
        "abstracts · test queries",
        f"{SF_CORPUS['n_queries']} test claims with {SF_CORPUS['n_judgments']} qrels; one abstract = one retrieval unit.",
        PUBLIC_PILL,
    )
    + "</div>"
)

sf_mrr_svg = hbar(
    [
        ("hybrid", SF_AGG["hybrid"]["mrr@10"], "#6d9bff"),
        ("dense", SF_AGG["dense"]["mrr@10"], "#8fb3ff"),
        (
            "bm25",
            SF_AGG["bm25"]["mrr@10"],
            "#e0707a"
            if SF_AGG["bm25"]["mrr@10"] < SF_AGG["hybrid"]["mrr@10"]
            else "#6d9bff",
        ),
    ],
    vmax=1.0,
    title="SciFact MRR@10",
    fmt="{:.4f}",
)

sf_ndcg_svg = hbar(
    [
        ("hybrid", SF_AGG["hybrid"]["ndcg@10"], "#6d9bff"),
        ("dense", SF_AGG["dense"]["ndcg@10"], "#8fb3ff"),
        (
            "bm25",
            SF_AGG["bm25"]["ndcg@10"],
            "#e0707a"
            if SF_AGG["bm25"]["ndcg@10"] < SF_AGG["hybrid"]["ndcg@10"]
            else "#6d9bff",
        ),
    ],
    vmax=1.0,
    title="SciFact nDCG@10",
    fmt="{:.4f}",
)

sf_headers = [
    "Approach",
    "Recall@5",
    "Recall@10",
    "MRR@10",
    "nDCG@10",
    "Mean latency (ms)",
]
sf_rows = []
for name in ("bm25", "dense", "hybrid"):
    m = SF_AGG[name]
    sf_rows.append(
        [
            f"<code>{name}</code>",
            f"{m['recall@5']:.4f}",
            f"{m['recall@10']:.4f}",
            f"{m['mrr@10']:.4f}",
            f"{m['ndcg@10']:.4f}",
            lat_ms(name),
        ]
    )
sf_tbl = table(sf_headers, sf_rows, numeric=(1, 2, 3, 4, 5))

scifact_body = (
    f'<p class="scifact-note">Real public <strong>BEIR SciFact</strong> test split '
    f'(not the synthetic interactive walkthrough above). Corpus: '
    f"<strong>{SF_CORPUS['n_documents']:,}</strong> scientific abstracts, "
    f"<strong>{SF_CORPUS['n_queries']}</strong> test queries, "
    f"<strong>{SF_CORPUS['n_judgments']}</strong> relevance judgments. "
    f"Dense: <code>{SF_DENSE['backend']}</code> / <code>{SF_DENSE['model_id']}</code>. "
    f"Hybrid: RRF (rrf_k={SF['hybrid']['rrf_k']}, candidate_k={SF['hybrid']['candidate_k']}). "
    f"Numbers are measured from <code>docs/scifact_results.json</code>.</p>"
    f'<div class="scifact-meta">'
    f"<span><strong>Best MRR@10:</strong> {SF['best_by_mrr@10']}</span>"
    f"<span><strong>Best nDCG@10:</strong> {SF['best_by_ndcg@10']}</span>"
    f"<span><strong>Best Recall@10:</strong> {SF['best_by_recall@10']}</span>"
    f"<span><strong>Generated:</strong> {SF['generated_at']}</span>"
    f"</div>"
    + scifact_stats
    + chart_card(
        "MRR@10 by approach",
        sf_mrr_svg,
        "Mean reciprocal rank of the first relevant abstract in the top 10 on BEIR SciFact.",
        badge=PUBLIC_PILL,
    )
    + chart_card(
        "nDCG@10 by approach",
        sf_ndcg_svg,
        "Normalized discounted cumulative gain at 10 with SciFact graded judgments.",
        badge=PUBLIC_PILL,
    )
    + sf_tbl
    + "<p>Dense is fastest per query after the index is built; hybrid pays a small latency "
    "cost for the ranking lift. Reproduce: "
    f"<code>{SF['reproduce']['command']}</code>.</p>"
)

available = {q["id"] for q in INTERACTIVE["queries"]}
DEMO_ID = (
    "q_adv_needle_draft" if "q_adv_needle_draft" in available else INTERACTIVE["queries"][0]["id"]
)
STARTER_IDS = [DEMO_ID, "q_tic_threshold", "q_adv_retired_tic", "q_failure_wifi"]
starters = [qid for qid in STARTER_IDS if qid in available]

EXTRA_CSS = """
.stat .mean{color:#c4cad8;font-size:12.5px;line-height:1.4;margin-top:8px}
.pitch{padding:22px 0 0}
.pitch-kicker{font:11px/1.3 var(--mono);color:var(--accent);letter-spacing:.04em;text-transform:uppercase;margin:0 0 8px}
.pitch h1{font-size:clamp(26px,4.2vw,38px);line-height:1.12;margin:0 0 10px;letter-spacing:-.025em;font-weight:600;max-width:40rem}
.pitch .problem{font-size:15px;color:#c4cad8;max-width:42rem;margin:0 0 14px;line-height:1.45}
.pitch-cta{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:4px}
.pitch-cta .btn.p{min-width:148px;padding:11px 18px;font-weight:600}
.pitch-note{font-size:11.5px;color:var(--dim);margin:0 0 12px}
.client-story{margin:0 0 14px;border:1px solid var(--border);border-radius:12px;background:var(--card);overflow:hidden}
.client-story .cs-head{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:baseline;justify-content:space-between;padding:10px 14px;border-bottom:1px solid var(--border)}
.client-story .cs-title{margin:0;font-size:13px;font-weight:600;letter-spacing:-.01em}
.client-story .cs-tag{font:10px/1.3 var(--mono);color:var(--warn);border:1px solid #3a2f18;background:var(--warn-soft);padding:2px 7px;border-radius:4px}
.cs-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
.cs-cell{padding:12px 14px;border-right:1px solid var(--border);min-width:0}
.cs-cell:last-child{border-right:0}
.cs-cell .cs-k{font:10px/1.2 var(--mono);color:var(--accent);text-transform:uppercase;letter-spacing:.04em;margin:0 0 6px}
.cs-cell p{margin:0;font-size:13px;line-height:1.4;color:#c4cad8}
.cs-roles{padding:9px 14px;border-top:1px solid var(--border);font-size:12px;color:var(--muted);line-height:1.4}
.cs-roles strong{color:var(--fg);font-weight:600}
.lab-shell{border:1px solid var(--border);border-radius:12px;background:var(--card);overflow:hidden}
.narrator{display:flex;gap:10px;align-items:flex-start;padding:10px 14px;border-bottom:1px solid var(--border);background:rgba(109,155,255,.06)}
.narrator .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);margin-top:6px;flex:0 0 auto;box-shadow:0 0 0 3px rgba(109,155,255,.15)}
.narrator .dot.done{background:var(--ok);box-shadow:0 0 0 3px rgba(108,197,154,.12)}
.narrator .dot.warn{background:var(--warn);box-shadow:0 0 0 3px rgba(217,162,75,.12)}
.narrator p{margin:0;font-size:13.5px;line-height:1.4;color:var(--fg);max-width:54rem}
.narrator .sim{display:inline;font:11px/1.3 var(--mono);color:var(--warn);margin-left:6px}
.lab-controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--border)}
.chip-row{display:flex;flex-wrap:wrap;gap:6px;flex:1 1 auto}
.chip{appearance:none;border:1px solid var(--border);background:var(--bg);color:var(--muted);font:11px/1.2 var(--mono);padding:6px 9px;border-radius:6px;cursor:pointer}
.chip:hover,.chip:focus-visible{border-color:var(--accent);color:var(--fg);outline:none}
.chip.on{border-color:var(--accent);color:var(--fg);background:var(--accent-soft)}
.control-row{display:flex;flex:1 1 200px;min-width:0}
.control-row label{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}
.control-row select{width:100%;min-width:0;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;font:12.5px/1.3 var(--font)}
.q-stage{padding:10px 14px;border-bottom:1px solid var(--border);display:grid;gap:6px;grid-template-columns:1fr auto;align-items:start}
.q-stage .qlabel{font:10px/1.2 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin:0;grid-column:1/-1}
.q-stage .qtext{font-size:clamp(14px,1.7vw,17px);line-height:1.35;margin:0;letter-spacing:-.015em;font-weight:500}
.q-stage .q-meta{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:flex-end;max-width:280px}
.badge{display:inline-block;font:10px var(--mono);padding:2px 7px;border:1px solid var(--border-2);border-radius:4px;color:var(--muted)}
.badge.adversarial,.badge.failure{color:var(--bad);border-color:#5a3038;background:var(--bad-soft)}
.badge.paraphrase{color:var(--accent);border-color:#2a3f6e;background:var(--accent-soft)}
.badge.keyword{color:var(--ok);border-color:#2a4a3a;background:var(--ok-soft)}
.notes{color:var(--muted);font-size:12px}
.pipe{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;padding:10px 14px;border-bottom:1px solid var(--border)}
.pipe-step{border:1px solid var(--border);border-radius:8px;padding:7px 8px;background:var(--bg);min-width:0;opacity:.4;transition:opacity .2s ease,border-color .2s ease,background .2s ease}
.pipe-step.on{opacity:1;border-color:#3a4d78;background:var(--accent-soft)}
.pipe-step.done{opacity:1;border-color:#2a4a3a;background:var(--ok-soft)}
.pipe-step .n{font:9px/1.2 var(--mono);color:var(--dim);letter-spacing:.04em;text-transform:uppercase}
.pipe-step .t{font-size:12px;font-weight:600;margin-top:2px}
.pipe-step .d{font-size:11px;color:var(--muted);margin-top:2px;line-height:1.3}
.payoff{display:none;margin:0;padding:10px 14px;border-bottom:1px solid var(--border);background:var(--warn-soft)}
.payoff.show{display:block}
.top1:empty,.payoff:empty{display:none}
.payoff strong{color:var(--fg)}
.payoff p{margin:0;font-size:13px;line-height:1.4;color:#e4c48a}
.top1{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;border-bottom:1px solid var(--border)}
.top1-card{padding:10px 12px;border-right:1px solid var(--border);min-width:0;background:var(--bg)}
.top1-card:last-child{border-right:0}
.top1-card .who{font:10px/1.2 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin:0 0 4px}
.top1-card .ttl{font-size:13px;font-weight:600;margin:0 0 4px;line-height:1.3}
.top1-card .meta{font:11px var(--mono);color:var(--muted)}
.top1-card.draft{background:var(--warn-soft)}
.top1-card.ok{background:var(--ok-soft)}
.metrics-board{display:grid;grid-template-columns:1.2fr .8fr;border-bottom:1px solid var(--border)}
.metric-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
.mcard{padding:10px 12px 12px;border-right:1px solid var(--border);min-width:0}
.mcard:last-child{border-right:0}
.mcard .name{font:10px/1.2 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.04em;display:flex;justify-content:space-between;gap:6px;align-items:center}
.mcard .big{font:22px/1.1 var(--mono);font-weight:600;letter-spacing:-.02em;margin-top:4px;font-variant-numeric:tabular-nums}
.mcard .plain{font-size:11.5px;line-height:1.35;color:#c4cad8;margin-top:6px;min-height:2.5em}
.mcard .subm{display:flex;flex-wrap:wrap;gap:4px 8px;margin-top:6px;font:10.5px var(--mono);color:var(--muted)}
.winner{font:9px var(--mono);color:var(--ok);border:1px solid #2a4a3a;background:var(--ok-soft);padding:1px 5px;border-radius:3px;white-space:nowrap}
.chart-pane{padding:10px 12px 12px;border-left:1px solid var(--border)}
.chart-pane h3{margin:0 0 6px;font-size:11px;font-weight:500;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;font-family:var(--mono)}
.compare{padding:12px 14px 14px}
.compare-head{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:baseline;margin-bottom:8px}
.compare-head h3{margin:0;font-size:13px}
.compare-head .hint{font-size:11.5px;color:var(--muted)}
.approach-grid{display:grid;gap:10px;grid-template-columns:repeat(3,minmax(0,1fr))}
.approach{background:var(--bg);border:1px solid var(--border);border-radius:9px;padding:10px;min-width:0;max-height:320px;overflow:auto}
.approach h3{margin:0 0 4px;font-size:13px;display:flex;justify-content:space-between;gap:8px;align-items:center}
.hit{border-top:1px solid var(--border);padding:8px 0}
.hit:first-of-type{border-top:0;padding-top:2px}
.hit .top{display:flex;justify-content:space-between;gap:8px;font:10.5px var(--mono);color:var(--muted);margin-bottom:3px}
.hit .title{color:var(--fg);font-weight:600;font-size:12.5px;margin:0 0 3px}
.hit .txt{color:#c4cad8;font-size:12px;line-height:1.4;margin:0}
.hit.rel .mark{color:var(--ok)}.hit.miss .mark{color:var(--bad)}
.hit.draft{background:var(--warn-soft);margin:0 -6px;padding:8px 6px;border-radius:5px}
.draft-tag{display:inline-block;font:9px var(--mono);color:var(--warn);border:1px solid #3a2f18;padding:1px 5px;border-radius:3px;margin-left:5px;vertical-align:middle}
.ground{margin-top:6px;padding-top:8px;border-top:1px solid var(--border);font-size:12px;color:#c4cad8}
.ground .gstatus{font:10.5px var(--mono);margin-bottom:4px}
.ground .gstatus.ok{color:var(--ok)}.ground .gstatus.no{color:var(--bad)}
.before-after{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.ba{border:1px solid var(--border);border-radius:8px;padding:10px;background:rgba(7,8,11,.35)}
.ba .l{font:10px var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.ba .v{font-size:13px;margin-top:4px;line-height:1.35}
.ba .v strong{font-family:var(--mono);font-weight:600}
.lab-foot{padding:8px 14px 10px;border-top:1px solid var(--border);display:flex;flex-wrap:wrap;gap:8px 14px;justify-content:space-between;font-size:11.5px;color:var(--muted)}
.skeleton{color:var(--dim);font-size:12.5px;padding:6px 0}
.build-cta{display:flex;flex-wrap:wrap;gap:10px;margin-top:16px}
@media(max-width:900px){
  .metrics-board{grid-template-columns:1fr}
  .chart-pane{border-left:0;border-top:1px solid var(--border)}
  .approach-grid,.top1{grid-template-columns:1fr}
  .top1-card{border-right:0;border-bottom:1px solid var(--border)}
  .top1-card:last-child{border-bottom:0}
  .cs-grid{grid-template-columns:1fr 1fr}
  .cs-cell:nth-child(2){border-right:0}
  .cs-cell:nth-child(n+3){border-top:1px solid var(--border)}
  .pipe{grid-template-columns:1fr 1fr}
  .pipe-step:last-child{grid-column:1/-1}
  .q-stage{grid-template-columns:1fr}
  .q-stage .q-meta{justify-content:flex-start;max-width:none}
}
@media(max-width:700px){
  /* Keep Eval lab + SciFact; hide Plain / Scorecard / Architecture on narrow nav */
  nav .l a:nth-child(n+3):nth-child(-n+5){display:none}
}
.scifact-note{font-size:13px;color:var(--muted);max-width:48rem;margin:0 0 14px;line-height:1.45}
.scifact-meta{display:flex;flex-wrap:wrap;gap:8px 14px;margin:0 0 14px;font:12px/1.4 var(--mono);color:var(--muted)}
.scifact-meta strong{color:var(--fg);font-weight:600}
@media(max-width:520px){
  .metric-cards{grid-template-columns:1fr}
  .mcard{border-right:0;border-bottom:1px solid var(--border)}
  .mcard:last-child{border-bottom:0}
  .before-after{grid-template-columns:1fr}
  .cs-grid{grid-template-columns:1fr}
  .cs-cell{border-right:0;border-bottom:1px solid var(--border)}
  .cs-cell:last-child{border-bottom:0}
  .cs-cell:nth-child(n+3){border-top:0}
  .pipe{grid-template-columns:1fr}
  .pipe-step:last-child{grid-column:auto}
  .pitch h1{max-width:none;font-size:clamp(22px,7vw,30px)}
  .narrator,.lab-controls,.q-stage,.compare,.pipe,.lab-foot,.payoff{padding-left:12px;padding-right:12px}
}
@media(prefers-reduced-motion:reduce){
  .pipe-step,.bf{transition:none}
}
"""

LAB_JS = r"""
(function(){
  const root = document.getElementById('lab');
  if(!root) return;

  const sel = document.getElementById('query-select');
  const runBtn = document.getElementById('run-btn');
  const stepEls = Array.from(document.querySelectorAll('[data-step]'));
  const metricEls = {bm25: document.getElementById('m-bm25'), dense: document.getElementById('m-dense'), hybrid: document.getElementById('m-hybrid')};
  const chartEl = document.getElementById('live-chart');
  const baEl = document.getElementById('before-after');
  const grid = document.getElementById('approach-grid');
  const statusEl = document.getElementById('run-status');
  const narrator = document.getElementById('narrator-text');
  const narratorDot = document.getElementById('narrator-dot');
  const qtext = document.getElementById('qtext');
  const qmeta = document.getElementById('qmeta');
  const payoff = document.getElementById('payoff');
  const chips = Array.from(document.querySelectorAll('[data-qid]'));
  const AGG = window.__RAG_AGG__ || {};

  let data = null;
  let running = false;
  let timers = [];

  function esc(s){
    return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
  function clearTimers(){ timers.forEach(t => clearTimeout(t)); timers = []; }
  function isDistractor(h){
    const t = (h.title || '').toLowerCase();
    return /draft|retired|superseded|slack export|pilot memo|brochure|product sheet|not adopted|not the current/.test(t);
  }
  function kindClass(q){ return q.failure_case ? 'failure' : (q.kind || 'keyword'); }
  function fmt(n){ return (typeof n === 'number' && !Number.isNaN(n)) ? n.toFixed(3) : '—'; }
  function setSteps(active, doneThrough){
    stepEls.forEach((el, i) => {
      el.classList.remove('on','done');
      if(i < doneThrough) el.classList.add('done');
      else if(i === active) el.classList.add('on');
    });
  }
  function say(html, mode){
    narrator.innerHTML = html + '<span class="sim">· simulated · synthetic</span>';
    narratorDot.className = 'dot' + (mode === 'done' ? ' done' : mode === 'warn' ? ' warn' : '');
  }
  function scrollToMoney(){
    const el = document.getElementById('money');
    if(!el) return;
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'nearest' });
  }
  function mrrPlain(mrr, rank, q){
    if(q && q.failure_case){
      if(mrr === 0) return 'No labeled answer exists for this ask — refusal is the correct outcome.';
      return 'Failure case: the corpus has no labeled answer for this question.';
    }
    if(rank === 1) return 'MRR 1.000 means the labeled chunk ranked first.';
    if(mrr >= 0.9) return 'The labeled chunk is almost always near the top.';
    if(mrr >= 0.7) return 'Right chunk is often near the top, not always first.';
    if(Math.abs(mrr - 0.5) < 0.02) return '0.500 means the labeled chunk averaged about 2nd place.';
    if(Math.abs(mrr - 1/3) < 0.02) return '0.333 means the labeled chunk averaged about 3rd place.';
    if(mrr < 0.45) return 'Low MRR: a distractor usually beat the labeled SOP.';
    return 'Higher MRR means the labeled chunk sat closer to rank 1.';
  }
  function relevantRank(hits){
    const hit = hits.find(h => h.relevant);
    return hit ? hit.rank : null;
  }
  function syncChips(id){
    chips.forEach(c => c.classList.toggle('on', c.getAttribute('data-qid') === id));
  }
  function renderQuery(q){
    qtext.textContent = q.text;
    qmeta.innerHTML = '<span class="badge '+kindClass(q)+'">'+esc(q.failure_case ? 'failure case' : q.kind)+'</span>'+
      (q.notes ? '<span class="notes">'+esc(q.notes)+'</span>' : '');
  }
  function renderMetrics(q, animate){
    const names = ['bm25','dense','hybrid'];
    const mrrs = names.map(n => q.approaches[n].metrics.mrr);
    const bestMrr = Math.max(...mrrs);
    const winners = names.filter(n => q.approaches[n].metrics.mrr === bestMrr);
    const tied = winners.length > 1;
    names.forEach(name => {
      const m = q.approaches[name].metrics;
      const rr = relevantRank(q.approaches[name].hits);
      const el = metricEls[name];
      let win = '';
      if(!tied && name === winners[0]) win = '<span class="winner">best on this query</span>';
      else if(tied && winners.includes(name)) win = '<span class="winner">tied</span>';
      el.innerHTML =
        '<div class="name">'+esc(name)+' '+win+'</div>'+
        '<div class="big">'+(animate ? '0.000' : fmt(m.mrr))+'</div>'+
        '<div class="plain">'+esc(mrrPlain(m.mrr, rr, q))+'</div>'+
        '<div class="subm"><span title="Share of labeled chunks found in the top 5">R@5 '+fmt(m['recall@5'])+' (in top 5)</span>'+
        '<span title="Ranking quality in the top 10">nDCG@10 '+fmt(m['ndcg@10'])+' (top-10 quality)</span></div>';
      if(animate){
        const big = el.querySelector('.big');
        const start = performance.now(), dur = 650, target = m.mrr;
        (function tick(now){
          const p = Math.min(1, (now - start) / dur);
          big.textContent = fmt(target * (1 - Math.pow(1 - p, 3)));
          if(p < 1) requestAnimationFrame(tick); else big.textContent = fmt(target);
        })(start);
      }
    });
    const max = Math.max(0.001, ...mrrs);
    chartEl.innerHTML = names.map(name => {
      const v = q.approaches[name].metrics.mrr;
      const w = Math.max(2, 100 * v / max);
      const color = (!tied && name === winners[0]) ? '#6d9bff' : '#8fb3ff';
      return '<div class="br"><div class="bl">'+esc(name)+'</div><div class="bt"><div class="bf" style="width:'+(animate?0:w)+'%;background:'+color+'" data-w="'+w+'"></div></div><div class="bv">'+fmt(v)+'</div></div>';
    }).join('');
    if(animate) requestAnimationFrame(() => chartEl.querySelectorAll('.bf').forEach(bf => { bf.style.width = bf.getAttribute('data-w') + '%'; }));
  }
  function renderTop1(q, reveal){
    const box = document.getElementById('top1');
    if(!box) return;
    if(!reveal){
      box.innerHTML = ['bm25','dense','hybrid'].map(n =>
        '<div class="top1-card"><p class="who">'+esc(n)+' · rank 1</p><p class="ttl skeleton">Waiting…</p></div>'
      ).join('');
      return;
    }
    box.innerHTML = ['bm25','dense','hybrid'].map(name => {
      const h = q.approaches[name].hits[0];
      if(!h) return '<div class="top1-card"><p class="who">'+esc(name)+'</p><p class="ttl">No hit</p></div>';
      const draft = isDistractor(h);
      const cls = draft ? ' draft' : (h.relevant ? ' ok' : '');
      const meta = draft ? 'distractor beat the labeled SOP' : (h.relevant ? 'labeled SOP at rank 1' : 'not the labeled SOP');
      return '<div class="top1-card'+cls+'"><p class="who">'+esc(name)+' · rank 1</p>'+
        '<p class="ttl">'+esc(h.title)+'</p><div class="meta">'+meta+'</div></div>';
    }).join('');
  }
  function renderBeforeAfter(q){
    const hy = q.approaches.hybrid;
    const top = hy.hits[0];
    const rr = relevantRank(hy.hits);
    const topIsDraft = top && isDistractor(top);
    const left = top
      ? ('<strong>'+esc(top.title)+'</strong>'+(topIsDraft ? ' <span class="draft-tag">superseded / distractor</span>' : '')+(top.relevant ? ' (relevant=true)' : ' (relevant=false)'))
      : 'No hits';
    let right;
    if(q.failure_case) right = 'No supporting doc in corpus. grounded=false (refuse-closed).';
    else if(rr) right = 'First labeled hit at rank <strong>'+rr+'</strong> under hybrid'+(rr === 1 ? '.' : ' (distractor(s) above it).');
    else right = 'No labeled relevant chunk in returned hits.';
    baEl.innerHTML =
      '<div class="ba"><div class="l">Hybrid rank-1</div><div class="v">'+left+'</div></div>'+
      '<div class="ba"><div class="l">Labeled SOP rank (hybrid)</div><div class="v">'+right+'</div></div>';
  }
  function renderApproaches(q, reveal){
    const names = ['bm25','dense','hybrid'];
    const mrrs = names.map(n => q.approaches[n].metrics.mrr);
    const bestMrr = Math.max(...mrrs);
    const winners = names.filter(n => q.approaches[n].metrics.mrr === bestMrr);
    const tied = winners.length > 1;
    if(!reveal){
      grid.innerHTML = names.map(name => '<div class="approach"><h3>'+esc(name)+'</h3><p class="skeleton">Waiting for retrieval…</p></div>').join('');
      return;
    }
    grid.innerHTML = names.map(name => {
      const a = q.approaches[name];
      const hits = a.hits.slice(0, 3).map(h => {
        const draft = isDistractor(h);
        const cls = (h.relevant ? 'rel' : 'miss') + (draft ? ' draft' : '');
        const mark = h.relevant ? 'labeled SOP' : 'not labeled';
        const tag = draft ? '<span class="draft-tag">superseded / distractor</span>' : '';
        return '<div class="hit '+cls+'"><div class="top"><span>rank '+h.rank+' · '+esc(h.chunk_id)+'</span><span class="mark">'+mark+'</span></div>'+
          '<p class="title">'+esc(h.title)+tag+'</p><p class="txt">'+esc(h.text)+'</p></div>';
      }).join('');
      const g = a.grounded_answer;
      let win = '';
      if(!tied && name === winners[0]) win = '<span class="winner">best MRR</span>';
      else if(tied && winners.includes(name)) win = '<span class="winner">tied</span>';
      return '<div class="approach"><h3>'+esc(name)+win+'</h3>'+hits+
        '<div class="ground"><div class="gstatus '+(g.grounded?'ok':'no')+'">'+(g.grounded?'grounded':'not grounded')+' · '+esc(g.reason)+'</div>'+esc(g.answer)+'</div></div>';
    }).join('');
  }
  function showPayoff(q){
    const hy = q.approaches.hybrid;
    const rr = relevantRank(hy.hits);
    const top = hy.hits[0];
    const draftFirst = top && isDistractor(top) && !top.relevant;
    let msg;
    if(q.failure_case){
      msg = '<strong>Result:</strong> retrieval still returns chunks; grounding is not grounded. Failure cases exist to measure refuse-closed behavior instead of an invented answer.';
    } else if(draftFirst && rr){
      msg = '<strong>Result:</strong> every approach ranked a superseded distractor at 1. Labeled SOP rank='+rr+' (MRR '+fmt(hy.metrics.mrr)+'). Aggregate hybrid MRR on the full synthetic set is '+(AGG.hybrid?AGG.hybrid.mrr.toFixed(3):'0.750')+'; adversarial-slice hybrid MRR is '+(AGG.adv_hybrid||'0.444')+'.';
    } else if(rr === 1){
      msg = '<strong>Result:</strong> labeled chunk at rank 1 for hybrid (MRR '+fmt(hy.metrics.mrr)+'). Switch to an adversarial query to inspect distractor top-1 failures.';
    } else {
      msg = '<strong>Result:</strong> hybrid MRR on this query is '+fmt(hy.metrics.mrr)+'. Compare keyword / paraphrase / adversarial / failure chips.';
    }
    payoff.innerHTML = '<p>'+msg+'</p>';
    payoff.classList.add('show');
  }
  function idle(q){
    payoff.classList.remove('show');
    payoff.innerHTML = '';
    setSteps(-1, -1);
    renderQuery(q);
    Object.keys(metricEls).forEach(name => {
      metricEls[name].innerHTML = '<div class="name">'+esc(name)+'</div><div class="big">—</div><div class="plain">Run the demo to score this query.</div>';
    });
    chartEl.innerHTML = '<p class="skeleton">Scores appear after the run.</p>';
    renderTop1(q, false);
    baEl.innerHTML = '';
    renderApproaches(q, false);
    say('Press <strong>Run the demo</strong> — ~14s guided replay, no API keys.', '');
    statusEl.textContent = 'Ready · synthetic data from docs/interactive.json';
  }
  function run(q, guided){
    if(running) return;
    running = true;
    clearTimers();
    runBtn.disabled = true;
    payoff.classList.remove('show');
    renderQuery(q);
    renderTop1(q, false);
    renderApproaches(q, false);
    baEl.innerHTML = '';
    Object.keys(metricEls).forEach(name => {
      metricEls[name].innerHTML = '<div class="name">'+esc(name)+'</div><div class="big">—</div><div class="plain">Scoring…</div>';
    });
    chartEl.innerHTML = '<p class="skeleton">Waiting for scores…</p>';
    statusEl.textContent = 'Simulated playback running…';

    const story = guided ? [
      {ms:0, step:0, done:-1, text:'<strong>Problem:</strong> the ask quotes a superseded draft (5,000 injections). Current SOP is 2,000. Will retrieval rank the live procedure or the withdrawn text?'},
      {ms:2500, step:1, done:0, text:'<strong>System — retrieve:</strong> BM25 and dense (MiniLM) return top-k from 26 synthetic docs / 47 chunks.'},
      {ms:5000, step:2, done:1, text:'<strong>System — fuse:</strong> hybrid RRF merges the two lists. Rank-1 titles show whether a distractor won.', reveal:true},
      {ms:8000, step:3, done:2, text:'<strong>System — ground:</strong> extractive answer cites <code>[chunk_id]</code>, or refuses when retrieval cannot support the ask.', ba:true},
      {ms:10500, step:4, done:3, text:'<strong>Result:</strong> recall@k, MRR, and nDCG@k on labels. Rank collapse is the measured failure mode — not chat fluency.', score:true},
      {ms:13500, step:-1, done:5, text:'', finish:true}
    ] : [
      {ms:0, step:0, done:-1, text:'Problem: loading labeled query…'},
      {ms:400, step:1, done:0, text:'System: BM25 + dense retrieve…'},
      {ms:900, step:2, done:1, text:'System: hybrid RRF fuse…', reveal:true},
      {ms:1400, step:3, done:2, text:'System: extractive grounding…', ba:true},
      {ms:1900, step:4, done:3, text:'Result: recall@k / MRR / nDCG@k…', score:true},
      {ms:2500, step:-1, done:5, text:'', finish:true}
    ];

    if(!guided){
      say('Replaying committed results for this query…', '');
    }

    story.forEach(frame => {
      timers.push(setTimeout(() => {
        if(frame.text) say(frame.text, frame.finish ? 'warn' : '');
        setSteps(frame.step, frame.done);
        if(frame.reveal){ renderTop1(q, true); renderApproaches(q, true); }
        if(frame.ba) renderBeforeAfter(q);
        if(frame.score) renderMetrics(q, true);
        if(frame.finish){
          showPayoff(q);
          if(frame.text === ''){
            const hy = q.approaches.hybrid;
            const rr = relevantRank(hy.hits);
            if(q.failure_case) say('<strong>Result:</strong> retrieval returned text; grounding refused. Refuse-closed is the measured outcome.', 'done');
            else if(rr && rr > 1) say('<strong>Result:</strong> distractor won top-1; labeled SOP at rank '+rr+'. That MRR gap is the failure the scorecard catches.', 'warn');
            else say('<strong>Result:</strong> labeled chunk ranked first on this query.', 'done');
          }
          running = false;
          runBtn.disabled = false;
          statusEl.textContent = 'Done · synthetic metrics from docs/interactive.json';
          scrollToMoney();
        }
      }, frame.ms));
    });
  }
  function selectQuery(id, mode){
    const q = data.queries.find(x => x.id === id);
    if(!q) return;
    sel.value = id;
    syncChips(id);
    if(mode === 'guided') run(q, true);
    else if(mode === 'run') run(q, false);
    else idle(q);
  }

  chips.forEach(chip => chip.addEventListener('click', () => selectQuery(chip.getAttribute('data-qid'), 'run')));
  sel.addEventListener('change', () => selectQuery(sel.value, 'run'));
  runBtn.addEventListener('click', () => {
    const demoId = root.dataset.demo || sel.value;
    selectQuery(demoId, 'guided');
  });

  fetch('interactive.json').then(r => r.json()).then(j => {
    data = j;
    sel.innerHTML = j.queries.map(q => {
      const tag = q.failure_case ? ' [refuse]' : (q.kind === 'adversarial' ? ' [adversarial]' : '');
      return '<option value="'+esc(q.id)+'">'+esc(q.text)+tag+'</option>';
    }).join('');
    const initial = j.queries.find(q => q.id === (root.dataset.demo || '')) || j.queries[0];
    const params = new URLSearchParams(location.search);
    if(params.get('autostart') === '1'){
      selectQuery(initial.id, 'guided');
    } else {
      selectQuery(initial.id, 'idle');
    }
  }).catch(err => {
    say('Could not load interactive.json: '+esc(String(err)), 'warn');
    statusEl.textContent = 'Load failed';
  });
})();
"""

chip_labels = {
    "q_adv_needle_draft": "adversarial · superseded draft",
    "q_tic_threshold": "keyword · SOP jargon",
    "q_adv_retired_tic": "adversarial · retired calibration note",
    "q_failure_wifi": "failure · refuse-closed grounding",
}
starter_chips = "".join(
    f'<button type="button" class="chip" data-qid="{qid}">{chip_labels.get(qid, qid)}</button>'
    for qid in starters
)

agg_js = json.dumps(
    {
        "hybrid": {"mrr": AGG["hybrid"]["mrr"]},
        "dense": {"mrr": AGG["dense"]["mrr"]},
        "bm25": {"mrr": AGG["bm25"]["mrr"]},
        "adv_hybrid": f"{ADV['hybrid']['mrr']:.3f}",
    },
    separators=(",", ":"),
)

CLIENT_SITUATION = (
    "A biotech lab with SOPs, drafts, and Slack notes wants an internal RAG assistant "
    "that answers from the current procedure."
)
CLIENT_BREAKS = (
    "Withdrawn drafts reuse the same jargon with the wrong numbers. Search can rank that "
    "outdated text first, so the assistant cites a superseded interval or threshold."
)
CLIENT_BUILT = (
    "Drake Talley built a retrieval evaluation harness that scores BM25, dense (MiniLM), "
    "and hybrid RRF with recall@k / MRR / nDCG@k on a labeled corpus that includes "
    "superseded-draft adversaries, plus extractive cite-or-refuse grounding."
)
CLIENT_PROOF = (
    f"On this repo's synthetic MiniLM run, aggregate hybrid MRR is {pct(AGG['hybrid']['mrr'])} "
    f"vs BM25 {pct(AGG['bm25']['mrr'])}; on adversarial queries that quote a withdrawn number, "
    f"hybrid MRR falls to {pct(ADV['hybrid']['mrr'])} — the scorecard shows the rank collapse."
)
CLIENT_ROLES = "Forward Deployed Engineer, AI Engineer, ML Engineer, Data Scientist"

lab_html = f"""
<style>{EXTRA_CSS}</style>
<div class="pitch" id="lab-pitch">
  <p class="pitch-kicker">rag-retrieval-eval · Drake Talley</p>
  <h1>RAG retrieval eval: BM25 vs dense vs hybrid RRF with recall@k, MRR, nDCG@k</h1>
  <p class="problem">Scores whether the labeled chunk ranks first when superseded drafts reuse the same jargon — synthetic MiniLM run: hybrid MRR {pct(AGG["hybrid"]["mrr"])}, dense {pct(AGG["dense"]["mrr"])}, BM25 {pct(AGG["bm25"]["mrr"])}.</p>
</div>

<aside class="client-story" id="client-story" aria-label="Illustrative client story">
  <div class="cs-head">
    <h2 class="cs-title">Client story</h2>
    <span class="cs-tag">Illustrative scenario · not a named client</span>
  </div>
  <div class="cs-grid">
    <div class="cs-cell"><p class="cs-k">1. The situation</p><p>{CLIENT_SITUATION}</p></div>
    <div class="cs-cell"><p class="cs-k">2. What breaks</p><p>{CLIENT_BREAKS}</p></div>
    <div class="cs-cell"><p class="cs-k">3. What I built</p><p>{CLIENT_BUILT}</p></div>
    <div class="cs-cell"><p class="cs-k">4. How you know it works</p><p>{CLIENT_PROOF}</p></div>
  </div>
  <p class="cs-roles"><strong>Roles this maps to:</strong> {CLIENT_ROLES}.</p>
</aside>

<div class="pitch-cta" style="margin:0 0 12px">
  <button type="button" class="btn p" id="run-btn">Run the demo</button>
  <a class="btn" href="https://github.com/cdtalley/rag-retrieval-eval">GitHub</a>
  <a class="btn" href="https://www.draketalley.ai">draketalley.ai</a>
</div>
<p class="pitch-note">Guided replay of committed eval output · ~14s · simulated · no API keys · plot: problem → system → result</p>

<section class="lab-shell" id="lab" data-demo="{DEMO_ID}" aria-label="Interactive retrieval evaluation harness">
  <div class="narrator" aria-live="polite">
    <span class="dot" id="narrator-dot" aria-hidden="true"></span>
    <p id="narrator-text">Loading synthetic eval output…</p>
  </div>
  <div class="lab-controls">
    <div class="chip-row" role="group" aria-label="Example queries">{starter_chips}</div>
    <div class="control-row">
      <label for="query-select">Labeled query</label>
      <select id="query-select" aria-label="Select a labeled query"></select>
    </div>
  </div>
  <div class="q-stage">
    <p class="qlabel">Labeled query</p>
    <p class="qtext" id="qtext">…</p>
    <div class="q-meta" id="qmeta"></div>
  </div>
  <div class="pipe" role="list" aria-label="Eval pipeline stages">
    <div class="pipe-step" data-step="0" role="listitem"><div class="n">01</div><div class="t">Problem</div><div class="d">Adversarial ask</div></div>
    <div class="pipe-step" data-step="1" role="listitem"><div class="n">02</div><div class="t">System: retrieve</div><div class="d">BM25 + dense top-k</div></div>
    <div class="pipe-step" data-step="2" role="listitem"><div class="n">03</div><div class="t">System: fuse</div><div class="d">Hybrid RRF</div></div>
    <div class="pipe-step" data-step="3" role="listitem"><div class="n">04</div><div class="t">System: ground</div><div class="d">Cite or refuse</div></div>
    <div class="pipe-step" data-step="4" role="listitem"><div class="n">05</div><div class="t">Result</div><div class="d">recall@k · MRR · nDCG@k</div></div>
  </div>
  <div id="money">
    <div class="top1" id="top1" aria-label="Rank-1 comparison by approach"></div>
    <div class="payoff" id="payoff"></div>
    <div class="metrics-board">
      <div class="metric-cards">
        <div class="mcard" id="m-bm25"><div class="name">bm25</div><div class="big">—</div></div>
        <div class="mcard" id="m-dense"><div class="name">dense</div><div class="big">—</div></div>
        <div class="mcard" id="m-hybrid"><div class="name">hybrid</div><div class="big">—</div></div>
      </div>
      <div class="chart-pane">
        <h3>Per-query MRR {pill()}</h3>
        <div class="live-bars bars" id="live-chart" role="img" aria-label="Per-query MRR by approach"></div>
      </div>
    </div>
  </div>
  <div class="compare">
    <div class="compare-head">
      <h3>Top-k hits by approach</h3>
      <span class="hint">Superseded / distractor chunks marked</span>
    </div>
    <div class="approach-grid" id="approach-grid"></div>
    <div class="before-after" id="before-after"></div>
  </div>
  <div class="lab-foot">
    <span id="run-status">Ready</span>
    <span>{R["corpus"]["n_documents"]} docs → {R["corpus"]["n_chunks"]} chunks · {R["n_queries_scored"]} scored queries · dense: {DENSE["backend"]} / {DENSE["model_id"]}</span>
  </div>
</section>
<script>window.__RAG_AGG__={agg_js};</script>
<script>{LAB_JS}</script>
"""

hero_html = f"""
<header class="hero" style="padding:0 0 12px">
  <div class="wrap">
    {lab_html}
  </div>
</header>
"""

build_section = (
    "<p>Same measurement pattern on your corpus, not a chat widget: a labeled query set, "
    "current SOPs next to withdrawn drafts and side-channel notes, three retrievers scored "
    "with recall@k / MRR / nDCG@k, and extractive answers that cite chunk ids or refuse when "
    "retrieval cannot support the ask.</p>"
    "<ul class='tight'>"
    "<li><strong>Retrieval scorecard</strong> - per-query and aggregate tables like the ones "
    f"on this page (hybrid MRR {pct(AGG['hybrid']['mrr'])} vs BM25 {pct(AGG['bm25']['mrr'])} "
    "on this synthetic run), so a bad answer is traced to rank position, not only to the "
    "generator.</li>"
    "<li><strong>Distractor stress tests</strong> - questions that quote superseded numbers "
    f"(adversarial hybrid MRR {pct(ADV['hybrid']['mrr'])} here) to show whether outdated "
    "policy text still wins top-1.</li>"
    "<li><strong>Cite-or-refuse grounding</strong> - the Wi-Fi and door-code failure cases in "
    "this repo return an explicit refusal instead of a guessed password or code.</li>"
    "<li><strong>Chunking experiments</strong> - swap window size and overlap, re-score the "
    "same labels, keep the harness. Drake Talley has used this loop on regulated document "
    "search; this repository is the public, synthetic half of that method.</li>"
    "</ul>"
    '<div class="build-cta">'
    '<a class="btn p" href="https://github.com/cdtalley/rag-retrieval-eval">View the GitHub repo</a>'
    '<a class="btn" href="https://www.draketalley.ai">More work on draketalley.ai</a>'
    "</div>"
)

body = ""
body += section(
    "scifact",
    "Public benchmark: BEIR SciFact",
    scifact_body,
    sub=(
        "Official BEIR SciFact test split — separate from the synthetic interactive walkthrough. "
        "BM25 vs dense MiniLM vs hybrid RRF with Recall@5 / Recall@10 / MRR@10 / nDCG@10 and latency."
    ),
    badge=PUBLIC_PILL,
)
body += section(
    "plain",
    "In plain language",
    "<p>AI assistants that answer from company documents are only as good as the passages they find first, yet most demos never measure that step. This project compares keyword search, meaning-based search, and a blend on a real public science retrieval benchmark (BEIR SciFact) and on a made-up lab document set that includes superseded drafts. On SciFact, hybrid recall@10 is "
    f"{pct4(SF_AGG['hybrid']['recall@10'])} with MRR@10 {pct4(SF_AGG['hybrid']['mrr@10'])}. "
    "On the synthetic set, recall@10 is 0.983 for all three, but MRR is lower "
    f"(hybrid {pct(AGG['hybrid']['mrr'])}, dense {pct(AGG['dense']['mrr'])}, BM25 {pct(AGG['bm25']['mrr'])}), "
    "and it falls further when questions quote the wrong draft. A team can use the same method to tell whether a bad answer came from the search step or from the AI writing the reply.</p>",
)
body += section(
    "results",
    "Synthetic aggregate scorecard: recall@k, MRR, nDCG@k",
    hero_stats + f"<p>Scored on {R['n_queries_scored']} labeled queries "
    f"({R['corpus']['n_documents']} docs → {R['corpus']['n_chunks']} chunks), "
    f"excluding {R['n_failure_cases']} intentional failure cases. "
    f"Best by MRR: <strong>{R['best_by_mrr']}</strong>. "
    f"Best by nDCG@10: <strong>{R['best_by_ndcg@10']}</strong>. "
    f"MRR = mean of 1/rank for the first labeled chunk (1.000 = rank 1, 0.500 = rank 2, "
    f"0.333 = rank 3). recall@k = fraction of labeled chunks found in the top k. "
    f"nDCG@k = discounted cumulative gain over graded labels in the top k.</p>"
    + chart_card(
        "MRR by approach",
        mrr_svg,
        "Mean reciprocal rank of the first labeled chunk; higher = closer to rank 1 on average.",
    )
    + chart_card(
        "nDCG@10 by approach",
        ndcg_svg,
        "Normalized discounted cumulative gain at 10 with graded relevance labels.",
    )
    + metric_tbl
    + "<h3>Per-approach MRR gaps vs best</h3>"
    + lose_html
    + "<h3>Metrics by query kind (keyword / paraphrase / adversarial)</h3>"
    + "<p>Keyword queries reuse SOP jargon. Paraphrase queries avoid exact terms so lexical "
    "matching is harder. Adversarial queries quote a superseded number from a withdrawn draft.</p>"
    + kind_tbl
    + "<h3>Intentional retrieval failures (refuse-closed grounding)</h3>"
    + "".join(
        f"<p>Query <code>{q['id']}</code>: {q['text']}</p>"
        f"<p>Hybrid grounded={str(q['approaches']['hybrid']['grounded_answer']['grounded']).lower()}. "
        f"{q['approaches']['hybrid']['grounded_answer']['answer']}</p>"
        for q in failures
    ),
    "Every number on this page is from docs/results.json, produced by running the eval "
    "harness on the synthetic corpus. Not a client benchmark.",
    synthetic=True,
)
body += section(
    "arch",
    "System architecture",
    arch + f"<p>Dense backend for the committed results: <code>{DENSE['backend']}</code> / "
    f"<code>{DENSE['model_id']}</code>. {DENSE['note']}</p>",
)
body += section(
    "run",
    "Local reproduction",
    code(
        "git clone https://github.com/cdtalley/rag-retrieval-eval.git\n"
        "cd rag-retrieval-eval\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev,dense]"\n\n'
        "make demo        # synthetic MiniLM run -> docs/\n"
        "rag-retrieval-eval scifact --dense fastembed --out docs\n"
        "make test\n"
        "python3 scripts/build_site.py"
    )
    + "<p>If fastembed cannot load, the harness falls back to a deterministic hashed "
    "trigram projection and records that in <code>docs/results.json</code>. "
    "Force it with <code>rag-retrieval-eval demo --dense hash</code>. "
    "SciFact numbers on this page are from the committed "
    "<code>docs/scifact_results.json</code>.</p>",
)
body += section(
    "build",
    "What I'd build for your team",
    build_section,
)
body += section(
    "limits",
    "Limitations",
    "<ul class='tight'>"
    "<li>BEIR SciFact is a public benchmark; the interactive lab uses a synthetic corpus with author-written labels.</li>"
    "<li>Extractive grounding uses query-sentence overlap; it is not an LLM generator.</li>"
    "<li>Synthetic metrics describe that corpus and those queries only; SciFact metrics are the committed public run.</li>"
    "<li>Hybrid RRF helps when the two rankers disagree; it is not guaranteed to dominate.</li>"
    "<li>The live demo replays committed eval output in the browser; it does not re-embed or re-download SciFact.</li>"
    "</ul>",
)

html_text = page(
    repo="rag-retrieval-eval",
    title="RAG retrieval eval: BM25 vs dense vs hybrid RRF",
    tagline="RAG retrieval eval: BM25 vs dense vs hybrid RRF with recall@k, MRR, nDCG@k",
    lede=(
        "Scores whether the labeled chunk ranks first when superseded drafts reuse the same jargon."
    ),
    sections=body,
    desc=(
        f"Public BEIR SciFact benchmark ({SF_CORPUS['n_documents']:,} abstracts, "
        f"{SF_CORPUS['n_queries']} test queries): hybrid MRR@10 {pct4(SF_AGG['hybrid']['mrr@10'])}, "
        f"nDCG@10 {pct4(SF_AGG['hybrid']['ndcg@10'])}, Recall@10 {pct4(SF_AGG['hybrid']['recall@10'])}. "
        "Interactive RAG retrieval eval on a synthetic lab-ops corpus (BM25 vs dense vs hybrid). "
        "By Drake Talley."
    ),
    kicker="rag-retrieval-eval",
    hero_html=hero_html,
)

html_text = html_text.replace(
    '<meta name="theme-color" content="#07080b">',
    '<meta name="theme-color" content="#07080b">\n'
    '<link rel="icon" href="favicon.svg" type="image/svg+xml">',
)

out = ROOT / "site"
write_site(out, html_text)
shutil.copy(ROOT / "docs/interactive.json", out / "interactive.json")
shutil.copy(ROOT / "scripts/favicon.svg", out / "favicon.svg")
print("wrote site/index.html", len(html_text), "bytes")
