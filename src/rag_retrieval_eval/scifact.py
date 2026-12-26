"""Download and load the public BEIR SciFact retrieval benchmark.

Dataset: https://github.com/beir-cellar/beir
Source zip: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

Standard BEIR SciFact test split used here:
- 5,183 corpus abstracts
- 300 test queries (scientific claims) with qrels
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk

SCIFACT_ZIP_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# BEIR SciFact zip as served by UKP (content-length 2816079).
SCIFACT_ZIP_SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
SCIFACT_ZIP_BYTES = 2_816_079

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rag-retrieval-eval" / "beir"


@dataclass(frozen=True)
class SciFactQuery:
    query_id: str
    text: str


@dataclass(frozen=True)
class SciFactSplit:
    name: str
    corpus: list[Chunk]
    queries: list[SciFactQuery]
    qrels: dict[str, dict[str, int]]
    source_url: str
    cache_dir: Path

    @property
    def n_docs(self) -> int:
        return len(self.corpus)

    @property
    def n_queries(self) -> int:
        return len(self.queries)

    @property
    def n_judgments(self) -> int:
        return sum(len(v) for v in self.qrels.values())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_scifact_zip(
    cache_dir: Path | None = None,
    *,
    url: str = SCIFACT_ZIP_URL,
    force: bool = False,
) -> Path:
    """Download BEIR SciFact zip into cache_dir; return path to the zip."""
    root = cache_dir or DEFAULT_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "scifact.zip"
    if zip_path.exists() and not force and zip_path.stat().st_size == SCIFACT_ZIP_BYTES:
        return zip_path
    if zip_path.exists() and force:
        zip_path.unlink()

    tmp = zip_path.with_suffix(".zip.partial")
    try:
        urllib.request.urlretrieve(url, tmp)
        size = tmp.stat().st_size
        digest = _sha256_file(tmp)
        if size != SCIFACT_ZIP_BYTES or digest != SCIFACT_ZIP_SHA256:
            raise RuntimeError(
                "SciFact zip integrity check failed: "
                f"size={size} (expected {SCIFACT_ZIP_BYTES}), "
                f"sha256={digest} (expected {SCIFACT_ZIP_SHA256})"
            )
        tmp.replace(zip_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return zip_path


def extract_scifact(
    zip_path: Path,
    cache_dir: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Extract zip into cache; return path to the scifact/ directory."""
    root = cache_dir or zip_path.parent
    out = root / "scifact"
    marker = out / "corpus.jsonl"
    if marker.exists() and not force:
        return out
    if out.exists() and force:
        shutil.rmtree(out)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)
    if not marker.exists():
        raise FileNotFoundError(f"Expected {marker} after extracting {zip_path}")
    return out


def _load_corpus(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            chunks.append(
                Chunk(
                    chunk_id=doc_id,
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    index=0,
                )
            )
    return chunks


def _load_queries(path: Path) -> dict[str, SciFactQuery]:
    out: dict[str, SciFactQuery] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            out[qid] = SciFactQuery(query_id=qid, text=str(row["text"]).strip())
    return out


def _load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # BEIR headers: query-id, corpus-id, score
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            if score <= 0:
                continue
            qrels.setdefault(qid, {})[did] = score
    return qrels


def load_scifact(
    *,
    split: str = "test",
    cache_dir: Path | None = None,
    force_download: bool = False,
    data_dir: Path | None = None,
) -> SciFactSplit:
    """Load SciFact corpus + split queries/qrels.

    If data_dir points at an already-extracted scifact/ folder, skip download.
    """
    if split not in {"test", "train"}:
        raise ValueError(f"Unsupported SciFact split={split!r}; use 'test' or 'train'")

    if data_dir is not None:
        root = Path(data_dir)
    else:
        cache = cache_dir or DEFAULT_CACHE_DIR
        zip_path = download_scifact_zip(cache, force=force_download)
        root = extract_scifact(zip_path, cache, force=force_download)

    corpus = _load_corpus(root / "corpus.jsonl")
    all_queries = _load_queries(root / "queries.jsonl")
    qrels = _load_qrels(root / "qrels" / f"{split}.tsv")

    missing = [qid for qid in qrels if qid not in all_queries]
    if missing:
        raise KeyError(f"SciFact qrels reference missing queries: {missing[:5]}")

    # Stable order by numeric query id when possible
    def _sort_key(qid: str) -> tuple:
        return (0, int(qid)) if qid.isdigit() else (1, qid)

    queries = [all_queries[qid] for qid in sorted(qrels.keys(), key=_sort_key)]
    return SciFactSplit(
        name=split,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        source_url=SCIFACT_ZIP_URL,
        cache_dir=root.parent,
    )
