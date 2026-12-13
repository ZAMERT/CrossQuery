"""Candidate scoring and rank fusion independent of evaluation labels."""

from dataclasses import dataclass
from math import isclose, isfinite
from time import perf_counter

import numpy as np


TRANSLATION_FIELDS = {"plain": "mt_plain_natural", "technical": "mt_technical_natural",
                      "retrieval": "mt_retrieval_natural"}


def resolve_dense_query(config):
    strategy = config.get("translation_strategy", "plain")
    if strategy not in TRANSLATION_FIELDS:
        raise ValueError(f"Unknown translation strategy: {strategy}")
    return config.get("dense_query", TRANSLATION_FIELDS[strategy])


@dataclass(frozen=True)
class RerankPlan:
    queries: dict[str, str]
    weights: dict[str, float]
    method: str
    depth: int
    c: float
    score_mode: str | None

    @classmethod
    def from_config(cls, config, top_k):
        fields = config.get("queries")
        if fields is None:
            fields = {"ce": config.get("query")}
        if not isinstance(fields, dict) or not fields or any(
            not isinstance(name, str) or not name or name == "dense" or not isinstance(field, str) or not field
            for name, field in fields.items()
        ):
            raise ValueError("Reranker queries must name one or more query fields; 'dense' is reserved")
        depth = config.get("depth", 100)
        if not isinstance(depth, int) or not 1 <= depth <= top_k:
            raise ValueError("Rerank depth must be between 1 and top_k")
        mode = config.get("score_mode")
        if mode not in (None, "sigmoid", "logits"):
            raise ValueError("Reranker score_mode must be sigmoid or logits")
        fusion = config.get("fusion")
        if fusion is None:
            if len(fields) != 1:
                raise ValueError("Multiple reranker queries require fusion weights")
            return cls(fields, {next(iter(fields)): 1.0}, "ce", depth, 60, mode)
        if not isinstance(fusion, dict):
            raise ValueError("Reranker fusion must be a configuration object")
        method = fusion.get("method")
        if method not in ("minmax", "rrf"):
            raise ValueError("Reranker fusion method must be minmax or rrf")
        weights = fusion.get("weights")
        if not isinstance(weights, dict) or set(weights) - (fields.keys() | {"dense"}) or any(
            not isinstance(w, (int, float)) or not isfinite(w) or w < 0 for w in weights.values()
        ) or not isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Fusion weights must name configured signals, be nonnegative, and sum to 1")
        c = fusion.get("c", 60)
        if not isinstance(c, (int, float)) or not isfinite(c) or c <= 0:
            raise ValueError("RRF c must be finite and positive")
        active = {name: field for name, field in fields.items() if weights.get(name, 0) > 0}
        return cls(active, {name: w for name, w in weights.items() if w > 0}, method, depth, c, mode)

    def fuse(self, hits, scores):
        head = hits[:self.depth]
        if not head:
            return list(hits)
        ids = [did for did, _ in head]
        signals = {"dense": dict(head), **scores}
        if self.method == "ce":
            values = signals[next(iter(self.weights))]
            ordered = sorted(head, key=lambda hit: -values[hit[0]])
        else:
            combined = dict.fromkeys(ids, 0.0)
            for signal, weight in self.weights.items():
                values = signals[signal]
                if self.method == "minmax":
                    low, high = min(values[did] for did in ids), max(values[did] for did in ids)
                    if high > low:
                        for did in ids:
                            combined[did] += weight * ((values[did] - low) / (high - low))
                else:
                    ranking = ids if signal == "dense" else sorted(ids, key=lambda did: -values[did])
                    for rank, did in enumerate(ranking, 1):
                        combined[did] += weight / (self.c + rank)
            if self.method == "rrf":
                ordered = sorted(head, key=lambda hit: (-combined[hit[0]], hit[0]))
            else:
                ordered = sorted(head, key=lambda hit: -combined[hit[0]])
        return ordered + hits[len(head):]


class CrossEncoderReranker:
    def __init__(self, config, plan, device=None):
        self.plan = plan
        self.batch_size = config.get("batch_size", 8)
        self.predict_options = {}
        self.model = None
        if not plan.queries:
            return
        if not config.get("revision"):
            raise ValueError("Pin reranker.revision to an immutable model revision")
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(config.get("model", "BAAI/bge-reranker-v2-m3"), revision=config["revision"],
                                  device=device, max_length=config.get("max_length", 1024), trust_remote_code=False)
        if plan.score_mode is not None:
            from torch.nn import Identity, Sigmoid

            self.predict_options["activation_fn"] = Identity() if plan.score_mode == "logits" else Sigmoid()

    def rank(self, query, hits, documents):
        head = hits[:self.plan.depth]
        scores, timings = {}, {}
        for signal, field in self.plan.queries.items():
            started = perf_counter()
            pairs = [(query[field], documents[did]["contents"]) for did, _ in head]
            values = np.asarray(self.model.predict(pairs, batch_size=self.batch_size, **self.predict_options)).reshape(-1)
            if len(values) != len(head) or not np.isfinite(values).all():
                raise ValueError(f"Invalid reranker scores: {signal}")
            scores[signal] = {did: float(score) for (did, _), score in zip(head, values)}
            timings[f"ce_{signal}_ms"] = (perf_counter() - started) * 1000
        started = perf_counter()
        result = self.plan.fuse(hits, scores)
        timings["rerank_fusion_ms"] = (perf_counter() - started) * 1000
        return result, scores, timings
