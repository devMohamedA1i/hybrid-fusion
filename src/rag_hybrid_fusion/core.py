"""RRF and weighted fusion of lexical and vector rankings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FusedResult:
    doc_id: str
    score: float
    sources: dict

    def to_dict(self):
        return {"id": self.doc_id, "score": round(self.score, 6), "sources": self.sources}


def _normalize(scores):
    if not scores:
        return {}
    values = [float(v) for v in scores.values()]
    low, high = min(values), max(values)
    if high == low:
        return {key: 1.0 for key in scores}
    return {key: (float(value) - low) / (high - low) for key, value in scores.items()}


class HybridFusion:
    def __init__(self, rrf_k=60, weights=None):
        if int(rrf_k) < 1:
            raise ValueError("rrf_k must be positive")
        self.rrf_k = int(rrf_k)
        self.weights = dict(weights or {})

    def rrf(self, rankings, top_k=10):
        scores: dict[str, float] = {}
        sources: dict[str, dict] = {}
        for source_name, ranking in rankings.items():
            for rank, doc_id in enumerate(ranking, 1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
                sources.setdefault(doc_id, {})[source_name] = rank
        fused = [FusedResult(doc_id, score, sources[doc_id]) for doc_id, score in scores.items()]
        fused.sort(key=lambda item: (-item.score, item.doc_id))
        return fused[: int(top_k)]

    def weighted(self, score_maps, top_k=10):
        normalized = {name: _normalize(scores) for name, scores in score_maps.items()}
        docs: set[str] = set()
        for scores in score_maps.values():
            docs.update(scores)
        fused = []
        for doc_id in docs:
            total = 0.0
            sources = {}
            for source_name, scores in normalized.items():
                weight = float(self.weights.get(source_name, 1.0))
                value = scores.get(doc_id, 0.0)
                total += weight * value
                if doc_id in score_maps[source_name]:
                    sources[source_name] = score_maps[source_name][doc_id]
            fused.append(FusedResult(doc_id, total, sources))
        fused.sort(key=lambda item: (-item.score, item.doc_id))
        return fused[: int(top_k)]

    def fuse(self, rankings, score_maps=None, method="rrf", top_k=10):
        if method == "rrf":
            return self.rrf(rankings, top_k=top_k)
        if method == "weighted":
            if score_maps is None:
                raise ValueError("weighted fusion requires score_maps")
            return self.weighted(score_maps, top_k=top_k)
        raise ValueError("method must be rrf or weighted")
