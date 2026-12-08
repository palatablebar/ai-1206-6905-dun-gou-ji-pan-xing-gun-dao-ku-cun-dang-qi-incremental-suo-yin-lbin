from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from tbm_cutter_index.cutter_window_match.contracts import (
    CutterQuery,
    MatchCandidate,
    RetrievalCacheState,
    WindowMatchResponse,
)
from tbm_cutter_index.spall_abort_tombstone.service import (
    SpallAbortTombstoneService,
    half_open_overlaps,
)
from tbm_cutter_index.track_ring_inv_idx.contracts import SegmentSnapshot
from tbm_cutter_index.track_ring_inv_idx.service import (
    build_feature_vector,
    compute_track_bucket,
    compute_ucs_bucket,
    tokenize_cutter_terms,
)

DEFAULT_IDF_PRIOR_DOCS = 20.0


def compute_bm25_scores(
    snapshot: SegmentSnapshot,
    query_terms: list[str],
    k1: float = 1.4,
    b: float = 0.72,
    scale_multiplier: float = 1.0,
    candidate_ids: frozenset[str] | None = None,
    idf_prior_docs: float = 0.0,
) -> dict[str, float]:
    """BM25 over the window-eligible corpus with globally smoothed IDF.

    The ranking corpus is ``candidate_ids`` (the window-eligible cutters) when
    given, otherwise the whole segment. Document frequency is shrunk toward the
    segment-global distribution with ``idf_prior_docs`` pseudo-counts:

        df_eff(t) = df_window(t) + m * df_global(t) / N_global
        N_eff     = N_window + m
        idf(t)    = ln(1 + (N_eff - df_eff + 0.5) / (df_eff + 0.5))

    Narrow windows therefore cannot amplify accidental hits (the global prior
    dominates when N_window is small), while cutters that are scarce among the
    currently eligible set still earn a higher IDF than pure global statistics
    would give them once the eligible set grows. ``idf_prior_docs=0`` with
    ``candidate_ids=None`` reproduces the legacy whole-segment formula exactly.
    Document-length normalization always uses the stable segment-global avgdl.
    """
    if candidate_ids is None:
        corpus_ids = sorted(snapshot.docs)
    else:
        corpus_ids = sorted(candidate_ids)
    n_window = len(corpus_ids)
    if n_window == 0 or not query_terms:
        return {cid: 0.0 for cid in corpus_ids}
    avgdl = snapshot.avg_doc_len if snapshot.avg_doc_len > 0.0 else 1.0
    n_global = snapshot.doc_count
    prior = max(0.0, float(idf_prior_docs))
    n_eff = n_window + prior
    candidate_set = set(corpus_ids)
    scores: dict[str, float] = {cid: 0.0 for cid in corpus_ids}
    unique_q = list(dict.fromkeys(query_terms))
    for term in unique_q:
        df_global = snapshot.doc_freqs.get(term, 0)
        if df_global == 0:
            continue
        postings = snapshot.postings.get(term, ())
        if candidate_ids is None:
            term_docs = postings
            df_window = df_global
        else:
            term_docs = tuple(cid for cid in postings if cid in candidate_set)
            df_window = len(term_docs)
        p_global = df_global / n_global if n_global > 0 else 0.0
        df_eff = df_window + prior * p_global
        if df_eff <= 0.0:
            continue
        idf = math.log(1.0 + (n_eff - df_eff + 0.5) / (df_eff + 0.5))
        for cid in term_docs:
            doc = snapshot.docs[cid]
            tf = doc.term_freqs.get(term, 0)
            if tf <= 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc.doc_len / avgdl))
            scores[cid] += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-12))
    if scale_multiplier != 1.0:
        scores = {cid: val * scale_multiplier for cid, val in scores.items()}
    return scores


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def compute_cosine_scores(
    snapshot: SegmentSnapshot,
    query_vec: tuple[float, ...],
    candidate_ids: frozenset[str] | None = None,
) -> dict[str, float]:
    """Cosine similarity restricted to the window-eligible corpus when given."""
    if candidate_ids is None:
        corpus_ids = sorted(snapshot.docs)
    else:
        corpus_ids = sorted(candidate_ids)
    return {
        cid: _cosine_similarity(query_vec, snapshot.docs[cid].feature_vector)
        for cid in corpus_ids
    }


def fuse_rrf_scores(
    bm25_scores: dict[str, float],
    cosine_scores: dict[str, float],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> dict[str, tuple[float, int, int]]:
    """Computes scale-invariant Reciprocal Rank Fusion scores and source ranks."""
    bm25_ordered = sorted(bm25_scores.items(), key=lambda item: (-item[1], item[0]))
    vec_ordered = sorted(cosine_scores.items(), key=lambda item: (-item[1], item[0]))
    bm25_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_ordered)}
    vec_ranks = {cid: idx + 1 for idx, (cid, _) in enumerate(vec_ordered)}

    fused: dict[str, tuple[float, int, int]] = {}
    all_ids = sorted(set(bm25_scores) | set(cosine_scores))
    for cid in all_ids:
        r_b = bm25_ranks.get(cid, len(all_ids) + 1)
        r_v = vec_ranks.get(cid, len(all_ids) + 1)
        score = (bm25_weight / (rrf_k + r_b)) + (vector_weight / (rrf_k + r_v))
        fused[cid] = (score, r_b, r_v)
    return fused


class CutterWindowMatchService:
    """Multi-way RRF retriever with half-open maintenance window & tombstone filtering."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = policy or {}
        bm25_cfg = cfg.get("bm25", {})
        rrf_cfg = cfg.get("rrf", {})
        self.k1 = float(bm25_cfg.get("k1", 1.4))
        self.b = float(bm25_cfg.get("b", 0.72))
        self.idf_prior_docs = float(bm25_cfg.get("idf_prior_docs", DEFAULT_IDF_PRIOR_DOCS))
        self.rrf_k = int(rrf_cfg.get("k", 60))
        self.bm25_weight = float(rrf_cfg.get("bm25_weight", 1.0))
        self.vector_weight = float(rrf_cfg.get("vector_weight", 1.0))
        self.ips_gamma = float(rrf_cfg.get("ips_gamma", 0.08))
        self._cache = RetrievalCacheState()

    @property
    def cache_state(self) -> RetrievalCacheState:
        return self._cache

    def invalidate_cache(self, new_config_hash: str, epoch_id: str, reason: str = "POLICY_OR_EPOCH_SWITCH") -> None:
        self._cache.entries.clear()
        self._cache.epoch_id = epoch_id
        self._cache.config_hash = new_config_hash
        self._cache.invalidation_count += 1
        self._cache.last_reason = f"{reason}:{new_config_hash}"

    def update_policy(self, policy: dict[str, Any], new_config_hash: str, epoch_id: str) -> None:
        bm25_cfg = policy.get("bm25", {})
        rrf_cfg = policy.get("rrf", {})
        self.k1 = float(bm25_cfg.get("k1", self.k1))
        self.b = float(bm25_cfg.get("b", self.b))
        self.idf_prior_docs = float(bm25_cfg.get("idf_prior_docs", self.idf_prior_docs))
        self.rrf_k = int(rrf_cfg.get("k", self.rrf_k))
        self.bm25_weight = float(rrf_cfg.get("bm25_weight", self.bm25_weight))
        self.vector_weight = float(rrf_cfg.get("vector_weight", self.vector_weight))
        self.ips_gamma = float(rrf_cfg.get("ips_gamma", self.ips_gamma))
        self.invalidate_cache(new_config_hash, epoch_id, reason="POLICY_UPDATED")

    def _tombstone_signature(
        self,
        query: CutterQuery,
        snapshot: SegmentSnapshot,
        tombstone_service: SpallAbortTombstoneService,
    ) -> str:
        """Fingerprint of active lockouts that overlap the request window.

        Only tombstones for cutters present in the segment and overlapping
        ``[req_start, req_end)`` can change the ranking, so only they enter the
        cache key: an abort outside the window leaves cached entries valid,
        an overlapping abort (or a retraction) changes the signature and
        forces a fresh, correct computation.
        """
        relevant = sorted(
            (entry.cutter_id, entry.fault_code, entry.lock_start, entry.lock_end)
            for entry in tombstone_service.all_active_entries()
            if entry.cutter_id in snapshot.docs
            and half_open_overlaps(query.req_start, query.req_end, entry.lock_start, entry.lock_end)
        )
        raw = json.dumps(relevant, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _query_cache_key(self, query: CutterQuery, snapshot: SegmentSnapshot, tombstone_sig: str) -> str:
        payload = {
            "epoch_id": snapshot.epoch_id,
            "config_hash": snapshot.config_hash,
            "segment_digest": snapshot.segment_digest,
            "tombstone_sig": tombstone_sig,
            "query": query.to_dict(),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def search(
        self,
        query: CutterQuery,
        snapshot: SegmentSnapshot,
        tombstone_service: SpallAbortTombstoneService,
        active_config_hash: str | None = None,
    ) -> WindowMatchResponse:
        effective_hash = active_config_hash or snapshot.config_hash
        if self._cache.epoch_id != snapshot.epoch_id or self._cache.config_hash != effective_hash:
            self._cache.entries.clear()
            self._cache.epoch_id = snapshot.epoch_id
            self._cache.config_hash = effective_hash

        tombstone_sig = self._tombstone_signature(query, snapshot, tombstone_service)
        ckey = self._query_cache_key(query, snapshot, tombstone_sig)
        if ckey in self._cache.entries and effective_hash == snapshot.config_hash:
            cached = self._cache.entries[ckey]
            return WindowMatchResponse(
                query_id=cached.query_id,
                epoch_id=cached.epoch_id,
                config_hash=cached.config_hash,
                cache_hit=True,
                total_segment_docs=cached.total_segment_docs,
                filtered_out_reasons=dict(cached.filtered_out_reasons),
                candidates=list(cached.candidates),
            )

        # Eligibility gate first: cutters outside the availability window or
        # under a maintenance lockout are removed BEFORE any recall path is
        # ranked, so they never occupy a BM25 / vector / fused rank position.
        filtered_reasons: dict[str, int] = {}
        eligible_ids: set[str] = set()
        for cid, doc in sorted(snapshot.docs.items()):
            w_res = tombstone_service.check_cutter_window(
                cutter_id=cid,
                avail_start=doc.avail_start,
                avail_end=doc.avail_end,
                req_start=query.req_start,
                req_end=query.req_end,
            )
            if not w_res.allowed:
                filtered_reasons[w_res.reason_code] = filtered_reasons.get(w_res.reason_code, 0) + 1
                continue
            eligible_ids.add(cid)
        eligible_corpus = frozenset(eligible_ids)

        q_track_b = compute_track_bucket(query.target_track_radius_mm)
        q_ucs_b = compute_ucs_bucket(query.target_ucs_mpa)
        q_blade_b = f"blade_{int(round(query.target_blade_width_mm))}mm"
        query_terms = tokenize_cutter_terms(
            query.target_cutter_type, q_track_b, q_ucs_b, q_blade_b, query.text
        )
        query_vec = build_feature_vector(
            ucs_mpa=query.target_ucs_mpa,
            quartz_pct=query.target_quartz_pct,
            cai_abrasivity=query.target_cai,
            wear_mm=0.0,
            track_radius_mm=query.target_track_radius_mm,
            blade_width_mm=query.target_blade_width_mm,
        )

        bm25_scores = compute_bm25_scores(
            snapshot,
            query_terms,
            k1=self.k1,
            b=self.b,
            scale_multiplier=query.bm25_scale_multiplier,
            candidate_ids=eligible_corpus,
            idf_prior_docs=self.idf_prior_docs,
        )
        cosine_scores = compute_cosine_scores(snapshot, query_vec, candidate_ids=eligible_corpus)
        rrf_map = fuse_rrf_scores(
            bm25_scores,
            cosine_scores,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            vector_weight=self.vector_weight,
        )

        eligible: list[MatchCandidate] = []
        for cid in sorted(eligible_ids):
            doc = snapshot.docs[cid]
            rrf_val, r_b, r_v = rrf_map[cid]
            ips_w = (
                1.0 + self.ips_gamma * math.log1p(max(0, doc.exposure_pos - 1))
                if query.apply_ips_debias
                else 1.0
            )
            final_score = rrf_val * ips_w
            eligible.append(
                MatchCandidate(
                    cutter_id=cid,
                    cutter_type=doc.cutter_type,
                    bm25_score=round(bm25_scores.get(cid, 0.0), 6),
                    bm25_rank=r_b,
                    cosine_score=round(cosine_scores.get(cid, 0.0), 6),
                    cosine_rank=r_v,
                    rrf_score=round(rrf_val, 8),
                    ips_weight=round(ips_w, 6),
                    final_fusion_score=round(final_score, 8),
                    wear_mm=doc.wear_mm,
                    ucs_mpa=doc.ucs_mpa,
                    quartz_pct=doc.quartz_pct,
                    cai_abrasivity=doc.cai_abrasivity,
                    track_radius_mm=doc.track_radius_mm,
                    blade_width_mm=doc.blade_width_mm,
                    avail_start=doc.avail_start,
                    avail_end=doc.avail_end,
                )
            )

        eligible.sort(key=lambda c: (-c.final_fusion_score, c.cutter_id))
        top_candidates = eligible[: max(0, query.top_k)]
        resp = WindowMatchResponse(
            query_id=query.query_id,
            epoch_id=snapshot.epoch_id,
            config_hash=effective_hash,
            cache_hit=False,
            total_segment_docs=snapshot.doc_count,
            filtered_out_reasons=filtered_reasons,
            candidates=top_candidates,
        )
        self._cache.entries[ckey] = resp
        return resp
