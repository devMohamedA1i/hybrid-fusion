# rag-hybrid-fusion

Reciprocal Rank Fusion and weighted combiner merging lexical and vector rankings.
Written in Python for RAG pipelines and local search, it runs locally and its test suite is fully testable offline.

## Problem

Hybrid search needs a principled merge: RRF is scale-free, weighted sums respect score magnitude. This module implements both with deterministic tie-breaking.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Fuse ranking files:

```bash
rag-hybrid-fusion bm25.json vector.json --k 60 --top-k 10 --json
```

3. Python API:

```python
from rag_hybrid_fusion import HybridFusion

results = HybridFusion().rrf({"bm25": ["a", "b"], "vec": ["b", "a"]})
```

## Architecture

RRF scores `1 / (k + rank)` summed across sources. Weighted fusion min-max normalizes each source then applies configured weights. Both return doc IDs, fused scores, and per-source evidence.

## Usage

CLI flags: positional ranking JSON files, `--k`, `--top-k`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
