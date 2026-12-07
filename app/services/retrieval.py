from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import Float, case, func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import ApiEmbedding, ApiOperation
from app.services.embeddings import embed_query


@dataclass(slots=True)
class RetrievedOperation:
    operation: ApiOperation
    semantic_score: float
    keyword_score: float
    hybrid_score: float
    matched_by: list[str]


_STOPWORDS = {
    "a", "an", "the", "to", "of", "for", "in", "on", "at", "by", "from", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "show", "me", "find", "get", "retrieve", "list", "give", "fetch", "tell",
    "all", "my", "please", "can", "you", "i", "want", "need", "belonging",
    "that", "which", "what", "how", "do", "does", "available",
}


def semantic_search(
    db: Session,
    *,
    query: str,
    system_name: str | None = None,
    http_method: str | None = None,
    limit: int = 10,
) -> list[tuple[ApiOperation, float]]:
    settings = get_settings()
    query_vec = embed_query(query)
    distance = ApiEmbedding.embedding.cosine_distance(query_vec)
    similarity = (1.0 - distance).label("similarity")

    stmt = (
        select(ApiOperation, similarity)
        .join(ApiEmbedding, ApiEmbedding.operation_pk == ApiOperation.id)
        .where(ApiEmbedding.model_name == settings.embedding_model)
    )
    if system_name:
        stmt = stmt.where(ApiOperation.system_name == system_name)
    if http_method:
        stmt = stmt.where(ApiOperation.http_method == http_method.upper())

    rows = db.execute(stmt.order_by(distance.asc()).limit(limit)).all()
    return [(op, max(0.0, float(score))) for op, score in rows]


def keyword_search(
    db: Session,
    *,
    query: str,
    system_name: str | None = None,
    http_method: str | None = None,
    limit: int = 10,
) -> list[tuple[ApiOperation, float]]:
    tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    meaningful = list(dict.fromkeys(t for t in tokens if len(t) > 1 and t not in _STOPWORDS))
    if not meaningful:
        meaningful = list(dict.fromkeys(t for t in tokens if len(t) > 0))
    if not meaningful:
        return []

    or_expr = " | ".join(meaningful)
    ts_query = func.to_tsquery("english", or_expr)
    base_rank = func.ts_rank_cd(ApiOperation.search_vector, ts_query)

    # Reward matching distinct query terms (so "project milestones" prefers "milestone" over "project" alone)
    coverage_bonus = func.cast(0.0, Float)
    for tok in meaningful[:6]:
        tok_q = func.to_tsquery("english", tok)
        coverage_bonus = coverage_bonus + case(
            (ApiOperation.search_vector.op("@@")(tok_q), 0.5),
            else_=0.0,
        )

    score_expr = (base_rank + coverage_bonus).label("rank")

    stmt = (
        select(ApiOperation, score_expr)
        .where(ApiOperation.search_vector.is_not(None))
        .where(ApiOperation.search_vector.op("@@")(ts_query))
    )
    if system_name:
        stmt = stmt.where(ApiOperation.system_name == system_name)
    if http_method:
        stmt = stmt.where(ApiOperation.http_method == http_method.upper())

    rows = db.execute(stmt.order_by(score_expr.desc()).limit(limit)).all()
    if not rows:
        return []
    max_rank = max(float(r) for _, r in rows) or 1.0
    return [(op, float(r) / max_rank) for op, r in rows]


def search_operations(
    db: Session,
    *,
    query: str,
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
    system_name: str | None = None,
    http_method: str | None = None,
    limit: int = 8,
) -> list[RetrievedOperation]:
    """Retrieve candidate operations via semantic vector search, PostgreSQL FTS, or hybrid RRF."""
    if not query.strip():
        return []

    candidate_pool = max(limit * 3, 24)
    sem_hits: list[tuple[ApiOperation, float]] = []
    kw_hits: list[tuple[ApiOperation, float]] = []

    if mode in ("hybrid", "semantic"):
        sem_hits = semantic_search(
            db,
            query=query,
            system_name=system_name,
            http_method=http_method,
            limit=candidate_pool,
        )
    if mode in ("hybrid", "keyword"):
        kw_hits = keyword_search(
            db,
            query=query,
            system_name=system_name,
            http_method=http_method,
            limit=candidate_pool,
        )

    if mode == "semantic":
        return [
            RetrievedOperation(
                operation=op,
                semantic_score=round(score, 4),
                keyword_score=0.0,
                hybrid_score=round(score, 4),
                matched_by=["semantic"],
            )
            for op, score in sem_hits[:limit]
        ]

    if mode == "keyword":
        return [
            RetrievedOperation(
                operation=op,
                semantic_score=0.0,
                keyword_score=round(score, 4),
                hybrid_score=round(score, 4),
                matched_by=["keyword"],
            )
            for op, score in kw_hits[:limit]
        ]

    # Hybrid RRF + cosine/FTS weighted fusion
    rrf_k = 30.0
    by_id: dict[uuid.UUID, dict] = {}

    for rank_idx, (op, score) in enumerate(sem_hits, start=1):
        entry = by_id.setdefault(
            op.id,
            {
                "op": op,
                "semantic": 0.0,
                "keyword": 0.0,
                "rrf": 0.0,
                "matched_by": [],
            },
        )
        entry["semantic"] = score
        entry["rrf"] += 0.65 * (1.0 / (rrf_k + rank_idx))
        entry["matched_by"].append("semantic")

    for rank_idx, (op, score) in enumerate(kw_hits, start=1):
        entry = by_id.setdefault(
            op.id,
            {
                "op": op,
                "semantic": 0.0,
                "keyword": 0.0,
                "rrf": 0.0,
                "matched_by": [],
            },
        )
        entry["keyword"] = score
        entry["rrf"] += 0.35 * (1.0 / (rrf_k + rank_idx))
        entry["matched_by"].append("keyword")

    scored: list[RetrievedOperation] = []
    for entry in by_id.values():
        # Combine normalized RRF signal with raw similarity so scores remain intuitive in [0, 1]
        rrf_norm = min(1.0, entry["rrf"] * (rrf_k + 1.0))
        combined = 0.55 * rrf_norm + 0.30 * entry["semantic"] + 0.15 * entry["keyword"]
        scored.append(
            RetrievedOperation(
                operation=entry["op"],
                semantic_score=round(entry["semantic"], 4),
                keyword_score=round(entry["keyword"], 4),
                hybrid_score=round(combined, 4),
                matched_by=entry["matched_by"],
            )
        )

    scored.sort(key=lambda item: item.hybrid_score, reverse=True)
    return scored[:limit]


_BUSINESS_CONCEPT_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("estimation", "estimate", "estimates", "costing", "quote", "forecast", "eac", "etc"),
        "project cost budget planned duration units expense resource assignment completion baseline",
    ),
    (
        ("budget", "cost", "costs", "expense", "expenses", "spend", "spending", "financial", "money", "price"),
        "total cost planned actual remaining budget expense funding spending",
    ),
    (
        ("delay", "delays", "late", "behind", "schedule", "timeline", "critical", "slip", "deadline"),
        "start finish duration baseline variance float critical date activity",
    ),
    (
        ("who", "team", "people", "staff", "assigned", "assignment", "workload", "owner", "resource"),
        "resource assignment role user obs responsibility",
    ),
    (
        ("progress", "health", "overview", "summary", "how is", "doing", "performance"),
        "percent complete status planned actual remaining variance issue risk milestone",
    ),
    (
        ("problem", "problems", "blocker", "blockers", "issue", "issues", "risk", "risks"),
        "project issue risk threshold variance",
    ),
    (
        ("structure", "hierarchy", "breakdown", "phase", "phases", "deliverable", "deliverables"),
        "wbs milestone parent project",
    ),
    (
        ("big", "biggest", "large", "largest", "small", "smallest", "top", "highest", "longest", "size", "scale", "compare", "comparison", "rank", "ranking"),
        "summary cost budget duration activity count units planned actual completion",
    ),
    (
        ("count", "how many", "total", "number of"),
        "summary activity count project wbs resource",
    ),
)


def expand_business_query(query: str) -> list[str]:
    """Generate additive domain-concept search queries for vague/non-technical user phrasing."""
    lowered = query.lower()
    expansions: list[str] = []
    for triggers, expansion_terms in _BUSINESS_CONCEPT_EXPANSIONS:
        if any(re.search(rf"\b{re.escape(t)}\b", lowered) for t in triggers):
            if expansion_terms not in expansions:
                expansions.append(expansion_terms)
    return expansions[:2]


def search_operations_multi(
    db: Session,
    *,
    queries: list[str],
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
    system_name: str | None = None,
    http_method: str | None = None,
    limit: int = 8,
) -> list[RetrievedOperation]:
    """Run hybrid search over primary + expanded queries and fuse the top unique operations."""
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries:
        return []
    if len(clean_queries) == 1:
        return search_operations(
            db,
            query=clean_queries[0],
            mode=mode,
            system_name=system_name,
            http_method=http_method,
            limit=limit,
        )

    best_by_id: dict[uuid.UUID, RetrievedOperation] = {}
    for q_idx, q in enumerate(clean_queries):
        weight = 1.0 if q_idx == 0 else 0.88
        hits = search_operations(
            db,
            query=q,
            mode=mode,
            system_name=system_name,
            http_method=http_method,
            limit=limit,
        )
        for hit in hits:
            weighted_hybrid = round(hit.hybrid_score * weight, 4)
            existing = best_by_id.get(hit.operation.id)
            if existing is None or weighted_hybrid > existing.hybrid_score:
                best_by_id[hit.operation.id] = RetrievedOperation(
                    operation=hit.operation,
                    semantic_score=hit.semantic_score,
                    keyword_score=hit.keyword_score,
                    hybrid_score=weighted_hybrid,
                    matched_by=list(dict.fromkeys([*hit.matched_by, f"q{q_idx}"])),
                )

    merged = sorted(best_by_id.values(), key=lambda h: h.hybrid_score, reverse=True)
    return merged[:limit]
