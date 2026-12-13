import json

from rag_hybrid_fusion import HybridFusion
from rag_hybrid_fusion.cli import main


def test_rrf():
    fusion = HybridFusion(rrf_k=60)
    results = fusion.rrf({"bm25": ["a", "b", "c"], "vec": ["b", "a", "d"]})
    assert results[0].doc_id in {"a", "b"}
    assert {r.doc_id for r in results} == {"a", "b", "c", "d"}


def test_weighted():
    fusion = HybridFusion(weights={"bm25": 1.0, "vec": 2.0})
    results = fusion.weighted({"bm25": {"a": 10, "b": 0}, "vec": {"a": 0, "b": 10}})
    assert results[0].doc_id == "b"


def test_cli(tmp_path, capsys):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"bm25": ["a", "b"], "vec": ["b", "a"]}))
    assert main([str(f), "--json"]) == 0
    assert '"id": "a"' in capsys.readouterr().out or '"id": "b"' in capsys.readouterr().out
