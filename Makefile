.PHONY: install install-dense test lint demo demo-hash scifact site

install:
	pip install -e ".[dev]"

install-dense:
	pip install -e ".[dev,dense]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

demo:
	rag-retrieval-eval demo --dense auto

demo-hash:
	rag-retrieval-eval demo --dense hash

scifact:
	rag-retrieval-eval scifact --dense auto

site:
	python3 scripts/build_site.py
