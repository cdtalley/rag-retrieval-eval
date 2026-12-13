"""Build the static demo page for rag-retrieval-eval into site/.

Reads committed docs/results.json and docs/interactive.json. Standard library only.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import chart_card, code, flow, hbar, page, section, stats, table, write_site


ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert "SYNTHETIC" in R["corpus"]["label"]
AGG = R["aggregate"]
DENSE = R["dense"]


def pct(x: float) -> str:
    return f"{x:.3f}"


hero = stats(
    [
        (pct(AGG["hybrid"]["mrr"]), "hybrid MRR"),
        (pct(AGG["dense"]["mrr"]), "dense MRR"),
        (pct(AGG["bm25"]["mrr"]), "BM25 MRR"),
        (pct(AGG["hybrid"]["ndcg@10"]), "hybrid nDCG@10"),
    ]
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

INTERACTIVE_CSS = """
.picker{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:14px 0 18px}
.picker label{color:var(--muted);font-size:13px}
.picker select{flex:1;min-width:220px;max-width:100%;background:var(--card);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:10px 12px;font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.meta-line{color:var(--muted);font-size:13px;margin:0 0 14px}
.badge{display:inline-block;font:11px ui-monospace,Menlo,monospace;padding:2px 8px;border:1px solid #2a3552;border-radius:999px;color:var(--muted);margin-right:6px}
.badge.fail{color:var(--bad);border-color:#5a3038}.badge.para{color:var(--accent)}.badge.key{color:var(--ok)}
.approach-grid{display:grid;gap:14px;grid-template-columns:repeat(3,1fr);margin-top:8px}
@media(max-width:900px){.approach-grid{grid-template-columns:1fr}}
.approach{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;min-width:0}
.approach h3{margin:0 0 8px;font-size:15px}
.mstrip{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 10px}
.mstrip span{font:11px ui-monospace,Menlo,monospace;color:var(--muted);background:#0d1424;padding:3px 7px;border-radius:4px}
.hit{border-top:1px solid var(--border);padding:10px 0}
.hit:first-of-type{border-top:0}
.hit .top{display:flex;justify-content:space-between;gap:8px;font:12px ui-monospace,Menlo,monospace;color:var(--muted);margin-bottom:4px}
.hit .title{color:var(--fg);font-weight:600;font-size:13px;margin:0 0 4px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.hit .txt{color:#c9d2e4;font-size:13px;line-height:1.45;margin:0}
.hit.rel .top .mark{color:var(--ok)}.hit.miss .top .mark{color:var(--bad)}
.ground{margin-top:10px;padding-top:10px;border-top:1px solid var(--border);font-size:13px;color:#c9d2e4}
.ground .gstatus{font:11px ui-monospace,Menlo,monospace;margin-bottom:6px}
.ground .gstatus.ok{color:var(--ok)}.ground .gstatus.no{color:var(--bad)}
"""

INTERACTIVE_JS = r"""
(function(){
  const root = document.getElementById('interactive');
  if(!root) return;
  const sel = document.getElementById('query-select');
  const meta = document.getElementById('query-meta');
  const grid = document.getElementById('approach-grid');
  let data = null;

  function esc(s){
    return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  function render(q){
    const kindClass = q.failure_case ? 'fail' : (q.kind === 'paraphrase' ? 'para' : (q.kind === 'adversarial' ? 'fail' : 'key'));
    meta.innerHTML = '<span class="badge '+kindClass+'">'+esc(q.failure_case ? 'failure case' : q.kind)+'</span>'
      + (q.notes ? esc(q.notes) : '');
    const names = ['bm25','dense','hybrid'];
    grid.innerHTML = names.map(name => {
      const a = q.approaches[name];
      const m = a.metrics;
      const hits = a.hits.map(h => {
        const cls = h.relevant ? 'rel' : 'miss';
        const mark = h.relevant ? 'relevant' : 'not labeled';
        return '<div class="hit '+cls+'"><div class="top"><span>'+esc(h.chunk_id)+' · rank '+h.rank+' · score '+h.score+'</span>'
          +'<span class="mark">'+mark+'</span></div>'
          +'<p class="title">'+esc(h.title)+'</p>'
          +'<p class="txt">'+esc(h.text)+'</p></div>';
      }).join('');
      const g = a.grounded_answer;
      const gcls = g.grounded ? 'ok' : 'no';
      const gstat = g.grounded ? 'grounded' : 'not grounded';
      return '<div class="approach"><h3>'+name+'</h3>'
        +'<div class="mstrip">'
        +'<span>R@5 '+m['recall@5']+'</span>'
        +'<span>MRR '+m['mrr']+'</span>'
        +'<span>nDCG@10 '+m['ndcg@10']+'</span>'
        +'</div>'
        +hits
        +'<div class="ground"><div class="gstatus '+gcls+'">'+gstat+' · '+esc(g.reason)+'</div>'
        +esc(g.answer)+'</div></div>';
    }).join('');
  }

  fetch('interactive.json').then(r => r.json()).then(j => {
    data = j;
    sel.innerHTML = j.queries.map(q => '<option value="'+esc(q.id)+'">'+esc(q.text)+'</option>').join('');
    const initial = j.queries.find(q => q.failure_case) || j.queries[0];
    sel.value = initial.id;
    render(initial);
    sel.addEventListener('change', () => {
      const q = data.queries.find(x => x.id === sel.value);
      if(q) render(q);
    });
  }).catch(err => {
    meta.textContent = 'Could not load interactive.json: ' + err;
  });
})();
"""

interactive_html = f"""
<style>{INTERACTIVE_CSS}</style>
<div id="interactive">
  <div class="picker">
    <label for="query-select">Query</label>
    <select id="query-select" aria-label="Select a labeled query"></select>
  </div>
  <p class="meta-line" id="query-meta">Loading committed interactive.json…</p>
  <div class="approach-grid" id="approach-grid"></div>
</div>
<script>{INTERACTIVE_JS}</script>
"""

body = ""
body += section(
    "plain",
    "In plain language",
    "<p>AI assistants that answer from company documents are only as good as the passages they find first, yet most demos never measure that step. This project builds a made-up set of lab documents, including superseded drafts that reuse the same jargon, and compares keyword search, meaning-based search, and a blend. On this synthetic set the right passage is usually somewhere in the top 10 (recall@10 is 0.983 for all three), but it is often not first: hybrid MRR is 0.750, dense 0.725, and BM25 0.650. On questions that quote the wrong draft, MRR falls to about 0.38 to 0.44. A team can use the same method to tell whether a bad answer came from the search step or from the AI writing the reply.</p>",
)
body += section(
    "what",
    "What it does",
    "<p>RAG demos often show a chatbot. This one measures whether the right chunks come "
    "back. It builds a labeled synthetic lab-ops corpus, chunks it, runs three retrievers "
    "(BM25, dense embeddings, hybrid RRF), and scores recall@k, MRR and nDCG@k. Answers cite "
    "source chunks or refuse when retrieval cannot support them.</p>"
    "<p>Production context: Drake Talley has shipped RAG search on regulated document sets "
    "and tunes chunking against labeled queries. This repo is the public measurement half: "
    "synthetic data only, numbers from a real run of the harness in this repository.</p>",
)
body += section(
    "arch",
    "Architecture",
    arch + f"<p>Dense backend for the committed results: <code>{DENSE['backend']}</code> / "
    f"<code>{DENSE['model_id']}</code>. {DENSE['note']}</p>",
)
body += section(
    "results",
    "Results",
    hero + f"<p>Scored on {R['n_queries_scored']} labeled queries "
    f"({R['corpus']['n_documents']} docs → {R['corpus']['n_chunks']} chunks), "
    f"excluding {R['n_failure_cases']} intentional failure cases. "
    f"Best by MRR: <strong>{R['best_by_mrr']}</strong>. "
    f"Best by nDCG@10: <strong>{R['best_by_ndcg@10']}</strong>.</p>"
    + chart_card("MRR by approach", mrr_svg)
    + chart_card("nDCG@10 by approach", ndcg_svg)
    + metric_tbl
    + "<h3>Where approaches lose</h3>"
    + lose_html
    + "<h3>Keyword, paraphrase, and adversarial</h3>"
    + "<p>Keyword queries reuse SOP jargon. Paraphrase queries avoid the exact terms so "
    "lexical matching has to work harder.</p>"
    + kind_tbl
    + "<h3>Intentional retrieval failures</h3>"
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
    "try",
    "Try a query",
    "<p>Pick a labeled query. The page loads committed retrieval output for BM25, dense and "
    "hybrid: top chunks, scores, per-query metrics and the grounded answer. Nothing is "
    "re-embedded in the browser.</p>" + interactive_html,
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/rag-retrieval-eval.git\n"
        "cd rag-retrieval-eval\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev,dense]"\n\n'
        "make demo        # BM25 + MiniLM (fastembed) + hybrid -> docs/\n"
        "make test\n"
        "python3 scripts/build_site.py"
    )
    + "<p>If fastembed cannot load, the harness falls back to a deterministic hashed "
    "trigram projection and records that in <code>docs/results.json</code>. "
    "Force it with <code>rag-retrieval-eval demo --dense hash</code>.</p>",
)
body += section(
    "limits",
    "Limits",
    "<ul class='tight'>"
    "<li>Synthetic corpus and author-written labels, not a client gold set.</li>"
    "<li>Extractive grounding uses query-sentence overlap; it is not an LLM generator.</li>"
    "<li>Metrics describe this corpus and these queries only.</li>"
    "<li>Hybrid helps when the two rankers disagree; it is not guaranteed to dominate.</li>"
    "</ul>",
)

html_text = page(
    repo="rag-retrieval-eval",
    title="rag-retrieval-eval: measured retrieval for RAG",
    tagline="RAG with measured retrieval: BM25 vs dense vs hybrid, scored honestly.",
    lede=(
        "A synthetic lab-ops corpus, three retrievers, and an evaluation harness that "
        "reports recall@k, MRR and nDCG@k—including where each approach loses. "
        "Answers cite chunks or refuse when retrieval fails."
    ),
    sections=body,
    desc=(
        "Measured RAG retrieval quality on a synthetic corpus: BM25, dense embeddings "
        "and hybrid RRF with recall@k, MRR and nDCG@k. By Drake Talley."
    ),
    kicker="rag-retrieval-eval / live demo",
)

# Favicon + theme extras
html_text = html_text.replace(
    '<meta name="theme-color" content="#05070c">',
    '<meta name="theme-color" content="#05070c">\n'
    '<link rel="icon" href="favicon.svg" type="image/svg+xml">',
)

out = ROOT / "site"
write_site(out, html_text)
shutil.copy(ROOT / "docs/interactive.json", out / "interactive.json")
shutil.copy(ROOT / "scripts/favicon.svg", out / "favicon.svg")
print("wrote site/index.html", len(html_text), "bytes")
