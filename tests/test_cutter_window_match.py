from __future__ import annotations

import math
import unittest

from tbm_cutter_index.cutter_delta_intake import clean_cutter_deltas
from tbm_cutter_index.cutter_window_match import (
    CutterQuery,
    CutterWindowMatchService,
    compute_bm25_scores,
    fuse_rrf_scores,
)
from tbm_cutter_index.spall_abort_tombstone import SpallAbortTombstoneService
from tbm_cutter_index.track_ring_inv_idx import TrackRingIndexService


def _build_fixture():
    raw_events = [
        {
            "cutter_id": "0042-F01",
            "event_seq": 1,
            "depot_code": "DEPOT-03",
            "cutter_type": "face_single",
            "ring_diameter_mm": 483.0,
            "blade_width_mm": 22.0,
            "track_radius_mm": 1700.0,
            "wear_mm": 2.0,
            "ucs_mpa": 210.0,
            "quartz_pct": 0.48,
            "cai_abrasivity": 4.0,
            "avail_start": 1000,
            "avail_end": 5000,
            "exposure_pos": 1,
            "strata_tags": "granite hard rock face disc",
        },
        {
            "cutter_id": "0042-F02",
            "event_seq": 2,
            "depot_code": "DEPOT-03",
            "cutter_type": "face_single",
            "ring_diameter_mm": 483.0,
            "blade_width_mm": 22.0,
            "track_radius_mm": 1800.0,
            "wear_mm": 1.8,
            "ucs_mpa": 215.0,
            "quartz_pct": 0.49,
            "cai_abrasivity": 4.1,
            "avail_start": 1000,
            "avail_end": 5000,
            "exposure_pos": 10,
            "strata_tags": "granite hard rock abrasive quartz",
        },
        {
            "cutter_id": "0042-C03",
            "event_seq": 3,
            "depot_code": "DEPOT-03",
            "cutter_type": "center_twin",
            "ring_diameter_mm": 432.0,
            "blade_width_mm": 19.0,
            "track_radius_mm": 240.0,
            "wear_mm": 5.0,
            "ucs_mpa": 65.0,
            "quartz_pct": 0.18,
            "cai_abrasivity": 1.5,
            "avail_start": 1000,
            "avail_end": 3000,
            "exposure_pos": 2,
            "strata_tags": "mudstone silty soft rock",
        },
    ]
    deltas = clean_cutter_deltas(raw_events).accepted
    idx_svc = TrackRingIndexService()
    snap = idx_svc.build_segment(deltas, epoch_id="epoch-1", config_hash="cfg-1")
    return snap


def _idf_event(cutter_id: str, event_seq: int, strata_tags: str, avail: tuple[int, int]) -> dict:
    return {
        "cutter_id": cutter_id,
        "event_seq": event_seq,
        "depot_code": "DEPOT-03",
        "cutter_type": "face_single",
        "ring_diameter_mm": 483.0,
        "blade_width_mm": 22.0,
        "track_radius_mm": 1700.0,
        "wear_mm": 2.0,
        "ucs_mpa": 200.0,
        "quartz_pct": 0.45,
        "cai_abrasivity": 3.8,
        "avail_start": avail[0],
        "avail_end": avail[1],
        "exposure_pos": 1,
        "strata_tags": strata_tags,
    }


def _build_idf_fixture():
    """10 uniform docs: shift_tok in 8 (1 of them window-eligible), rare_tok in 1 (eligible)."""
    raw_events = [
        _idf_event("W1", 1, "shift_tok alpha", (1000, 2000)),
        _idf_event("W2", 2, "rare_tok alpha", (1000, 2000)),
        _idf_event("W3", 3, "alpha beta", (1000, 2000)),
    ]
    for i in range(7):
        raw_events.append(_idf_event(f"O{i + 4}", 10 + i, "shift_tok gamma", (5000, 9000)))
    deltas = clean_cutter_deltas(raw_events).accepted
    idx_svc = TrackRingIndexService()
    return idx_svc.build_segment(deltas, epoch_id="epoch-idf", config_hash="cfg-idf")


class TestCutterWindowMatch(unittest.TestCase):
    def test_rrf_scale_invariance_and_ips_debias(self) -> None:
        bm25_raw = {"0042-F01": 4.5, "0042-F02": 3.2, "0042-C03": 0.8}
        vec_raw = {"0042-F01": 0.82, "0042-F02": 0.96, "0042-C03": 0.35}
        rrf_base = fuse_rrf_scores(bm25_raw, vec_raw, rrf_k=60)
        bm25_scaled = {k: v * 1000.0 for k, v in bm25_raw.items()}
        rrf_scaled = fuse_rrf_scores(bm25_scaled, vec_raw, rrf_k=60)
        self.assertEqual(rrf_base, rrf_scaled)

        snap = _build_fixture()
        tomb = SpallAbortTombstoneService()
        svc = CutterWindowMatchService({"rrf": {"k": 60, "ips_gamma": 0.4}})
        q_no_ips_1x = CutterQuery(
            query_id="Q1-1X",
            text="granite hard rock",
            target_cutter_type="face_single",
            target_ucs_mpa=212.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=2500,
            top_k=3,
            bm25_scale_multiplier=1.0,
            apply_ips_debias=False,
        )
        q_no_ips_500x = CutterQuery(
            query_id="Q1-500X",
            text="granite hard rock",
            target_cutter_type="face_single",
            target_ucs_mpa=212.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=2500,
            top_k=3,
            bm25_scale_multiplier=500.0,
            apply_ips_debias=False,
        )
        q_ips = CutterQuery(
            query_id="Q1-IPS",
            text="granite hard rock",
            target_cutter_type="face_single",
            target_ucs_mpa=212.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=2500,
            top_k=3,
            bm25_scale_multiplier=1.0,
            apply_ips_debias=True,
        )
        res_1x = svc.search(q_no_ips_1x, snap, tomb)
        res_500x = svc.search(q_no_ips_500x, snap, tomb)
        res_ips = svc.search(q_ips, snap, tomb)
        self.assertEqual(
            [c.cutter_id for c in res_1x.candidates],
            [c.cutter_id for c in res_500x.candidates],
        )
        self.assertEqual(
            [c.rrf_score for c in res_1x.candidates],
            [c.rrf_score for c in res_500x.candidates],
        )
        f02_ips = next(c for c in res_ips.candidates if c.cutter_id == "0042-F02")
        f01_ips = next(c for c in res_ips.candidates if c.cutter_id == "0042-F01")
        self.assertGreater(f02_ips.ips_weight, f01_ips.ips_weight)
        self.assertEqual(res_ips.candidates[0].cutter_id, "0042-F02")

    def test_tombstone_and_availability_window_filtering(self) -> None:
        snap = _build_fixture()
        tomb = SpallAbortTombstoneService()
        tomb.record_abort("0042-F01", "epoch-1", 1, "RING_SPALL", lock_start=2000, lock_end=2500)
        svc = CutterWindowMatchService()
        q = CutterQuery(
            query_id="Q-WIN",
            text="granite",
            target_cutter_type="face_single",
            target_ucs_mpa=210.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=2200,
            req_end=3500,
            top_k=5,
        )
        resp = svc.search(q, snap, tomb)
        ids = [c.cutter_id for c in resp.candidates]
        self.assertEqual(ids, ["0042-F02"])
        self.assertEqual(resp.filtered_out_reasons["TOMBSTONE_MAINTENANCE_LOCKOUT"], 1)
        self.assertEqual(resp.filtered_out_reasons["OUTSIDE_AVAILABILITY_WINDOW"], 1)

    def test_half_open_boundary_adjacent_to_lockout_succeeds(self) -> None:
        snap = _build_fixture()
        tomb = SpallAbortTombstoneService()
        tomb.record_abort("0042-F01", "epoch-1", 1, "RING_SPALL", lock_start=2000, lock_end=2500)
        svc = CutterWindowMatchService()
        q = CutterQuery(
            query_id="Q-ADJ",
            text="granite",
            target_cutter_type="face_single",
            target_ucs_mpa=210.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=2500,
            req_end=2900,
            top_k=5,
        )
        resp = svc.search(q, snap, tomb)
        self.assertIn("0042-F01", [c.cutter_id for c in resp.candidates])

    def test_query_cache_hit_and_invalidation_on_config_hash(self) -> None:
        snap = _build_fixture()
        tomb = SpallAbortTombstoneService()
        svc = CutterWindowMatchService()
        q = CutterQuery(
            query_id="Q-CACHE",
            text="granite",
            target_cutter_type="face_single",
            target_ucs_mpa=210.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=2000,
            top_k=2,
        )
        first = svc.search(q, snap, tomb, active_config_hash="cfg-1")
        second = svc.search(q, snap, tomb, active_config_hash="cfg-1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        svc.invalidate_cache("cfg-2", "epoch-1", reason="POLICY_ROTATION")
        third = svc.search(q, snap, tomb, active_config_hash="cfg-2")
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-2")

    def test_empty_segment_returns_empty_candidates(self) -> None:
        idx_svc = TrackRingIndexService()
        empty_snap = idx_svc.build_segment([], epoch_id="epoch-empty", config_hash="cfg-1")
        tomb = SpallAbortTombstoneService()
        svc = CutterWindowMatchService()
        q = CutterQuery(
            query_id="Q-EMPTY",
            text="granite",
            target_cutter_type="face_single",
            target_ucs_mpa=200.0,
            target_quartz_pct=0.4,
            target_cai=3.5,
            target_track_radius_mm=1500.0,
            target_blade_width_mm=22.0,
            req_start=1000,
            req_end=2000,
        )
        resp = svc.search(q, empty_snap, tomb)
        self.assertEqual(resp.candidates, [])
        self.assertEqual(resp.total_segment_docs, 0)

    def test_deterministic_tie_break_by_cutter_id(self) -> None:
        bm25 = {"0042-B": 1.0, "0042-A": 1.0}
        vec = {"0042-B": 0.5, "0042-A": 0.5}
        fused = fuse_rrf_scores(bm25, vec, rrf_k=60)
        self.assertGreater(fused["0042-A"][0], fused["0042-B"][0])

    def test_ineligible_cutters_occupy_no_recall_rank(self) -> None:
        """Filtered-out cutters must leave no gap in any recall path's ranking."""
        snap_full = _build_fixture()
        tomb = SpallAbortTombstoneService()
        tomb.record_abort("0042-F01", "epoch-1", 1, "RING_SPALL", lock_start=2000, lock_end=2500)
        q = CutterQuery(
            query_id="Q-NO-OCCUPY",
            text="granite hard rock",
            target_cutter_type="face_single",
            target_ucs_mpa=212.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=3500,
            top_k=5,
        )
        svc = CutterWindowMatchService()
        resp_full = svc.search(q, snap_full, tomb)
        self.assertEqual([c.cutter_id for c in resp_full.candidates], ["0042-F02"])
        self.assertEqual(resp_full.filtered_out_reasons["TOMBSTONE_MAINTENANCE_LOCKOUT"], 1)
        self.assertEqual(resp_full.filtered_out_reasons["OUTSIDE_AVAILABILITY_WINDOW"], 1)

        # A segment where the ineligible cutters never existed must yield the
        # exact same recall ranks and fusion score for the survivor.
        f02_only = clean_cutter_deltas(
            [
                {
                    "cutter_id": "0042-F02",
                    "event_seq": 2,
                    "depot_code": "DEPOT-03",
                    "cutter_type": "face_single",
                    "ring_diameter_mm": 483.0,
                    "blade_width_mm": 22.0,
                    "track_radius_mm": 1800.0,
                    "wear_mm": 1.8,
                    "ucs_mpa": 215.0,
                    "quartz_pct": 0.49,
                    "cai_abrasivity": 4.1,
                    "avail_start": 1000,
                    "avail_end": 5000,
                    "exposure_pos": 10,
                    "strata_tags": "granite hard rock abrasive quartz",
                }
            ]
        ).accepted
        snap_reduced = TrackRingIndexService().build_segment(f02_only, epoch_id="epoch-1", config_hash="cfg-1")
        resp_reduced = svc.search(q, snap_reduced, SpallAbortTombstoneService())
        self.assertEqual(len(resp_reduced.candidates), 1)
        kept = resp_full.candidates[0]
        solo = resp_reduced.candidates[0]
        self.assertEqual(kept.cutter_id, solo.cutter_id)
        self.assertEqual(kept.bm25_rank, 1)
        self.assertEqual(kept.cosine_rank, 1)
        self.assertEqual(kept.bm25_rank, solo.bm25_rank)
        self.assertEqual(kept.cosine_rank, solo.cosine_rank)
        self.assertEqual(kept.rrf_score, solo.rrf_score)

    def test_idf_scope_smoothed_between_window_and_global(self) -> None:
        """IDF is computed over the eligible window but shrunk toward segment-global stats."""
        snap = _build_idf_fixture()
        self.assertEqual(snap.doc_count, 10)
        eligible = frozenset({"W1", "W2", "W3"})
        prior = 20.0

        # All docs share doc_len and tf=1 for the probed term, so score == IDF.
        rare_global = compute_bm25_scores(snap, ["rare_tok"])["W2"]
        rare_window = compute_bm25_scores(snap, ["rare_tok"], candidate_ids=eligible, idf_prior_docs=0.0)["W2"]
        rare_smooth = compute_bm25_scores(snap, ["rare_tok"], candidate_ids=eligible, idf_prior_docs=prior)["W2"]

        df_eff_rare = 1 + prior * (1 / 10)
        expected_rare = math.log(1.0 + ((3 + prior) - df_eff_rare + 0.5) / (df_eff_rare + 0.5))
        self.assertAlmostEqual(rare_smooth, expected_rare, places=9)
        # Narrow-window recompute must not dominate: smoothed stays near the global value.
        self.assertLess(rare_window, rare_smooth)
        self.assertLess(rare_smooth, rare_global)
        self.assertLess(rare_global - rare_smooth, rare_smooth - rare_window)

        # A term common fleet-wide but scarce in this shift's window must not be
        # depressed to the global floor, nor amplified to the raw window value.
        shift_global = compute_bm25_scores(snap, ["shift_tok"])["W1"]
        shift_window = compute_bm25_scores(snap, ["shift_tok"], candidate_ids=eligible, idf_prior_docs=0.0)["W1"]
        shift_smooth = compute_bm25_scores(snap, ["shift_tok"], candidate_ids=eligible, idf_prior_docs=prior)["W1"]
        df_eff_shift = 1 + prior * (8 / 10)
        expected_shift = math.log(1.0 + ((3 + prior) - df_eff_shift + 0.5) / (df_eff_shift + 0.5))
        self.assertAlmostEqual(shift_smooth, expected_shift, places=9)
        self.assertGreater(shift_smooth, shift_global)
        self.assertLess(shift_smooth, shift_window)

    def test_service_uses_policy_idf_prior_docs(self) -> None:
        snap = _build_idf_fixture()
        tomb = SpallAbortTombstoneService()
        q = CutterQuery(
            query_id="Q-IDF-KNOB",
            text="rare_tok",
            target_cutter_type="face_single",
            target_ucs_mpa=200.0,
            target_quartz_pct=0.45,
            target_cai=3.8,
            target_track_radius_mm=1700.0,
            target_blade_width_mm=22.0,
            req_start=1200,
            req_end=1800,
            top_k=5,
        )
        svc_pure_window = CutterWindowMatchService({"bm25": {"idf_prior_docs": 0.0}})
        svc_smoothed = CutterWindowMatchService({"bm25": {"idf_prior_docs": 20.0}})
        resp_pure = svc_pure_window.search(q, snap, tomb)
        resp_smooth = svc_smoothed.search(q, snap, tomb)
        self.assertEqual([c.cutter_id for c in resp_pure.candidates], ["W1", "W2", "W3"])
        self.assertEqual([c.cutter_id for c in resp_smooth.candidates], ["W1", "W2", "W3"])
        w2_pure = next(c for c in resp_pure.candidates if c.cutter_id == "W2")
        w2_smooth = next(c for c in resp_smooth.candidates if c.cutter_id == "W2")
        self.assertGreater(w2_smooth.bm25_score, w2_pure.bm25_score)
        self.assertEqual(resp_pure.filtered_out_reasons.get("OUTSIDE_AVAILABILITY_WINDOW"), 7)

    def test_overlapping_abort_recomputes_non_overlapping_abort_hits_cache(self) -> None:
        snap = _build_fixture()
        tomb = SpallAbortTombstoneService()
        svc = CutterWindowMatchService()
        q = CutterQuery(
            query_id="Q-SELECTIVE",
            text="granite hard rock",
            target_cutter_type="face_single",
            target_ucs_mpa=212.0,
            target_quartz_pct=0.48,
            target_cai=4.0,
            target_track_radius_mm=1750.0,
            target_blade_width_mm=22.0,
            req_start=1500,
            req_end=2500,
            top_k=5,
        )
        first = svc.search(q, snap, tomb)
        self.assertFalse(first.cache_hit)
        second = svc.search(q, snap, tomb)
        self.assertTrue(second.cache_hit)
        self.assertEqual(
            [c.cutter_id for c in first.candidates],
            [c.cutter_id for c in second.candidates],
        )

        # Overlapping lockout: same input must recompute and drop the locked cutter.
        tomb.record_abort("0042-F01", "epoch-1", 1, "RING_SPALL", lock_start=2000, lock_end=2600)
        third = svc.search(q, snap, tomb)
        self.assertFalse(third.cache_hit)
        self.assertNotIn("0042-F01", [c.cutter_id for c in third.candidates])
        self.assertEqual(third.candidates[0].cutter_id, "0042-F02")
        self.assertEqual(third.candidates[0].bm25_rank, 1)

        # Non-overlapping lockout: same input must hit the cache, positions identical.
        tomb.record_abort("0042-C03", "epoch-1", 1, "ECCENTRIC_WEAR", lock_start=8000, lock_end=9000)
        fourth = svc.search(q, snap, tomb)
        self.assertTrue(fourth.cache_hit)
        self.assertEqual(
            [c.cutter_id for c in third.candidates],
            [c.cutter_id for c in fourth.candidates],
        )
        self.assertEqual(
            [c.final_fusion_score for c in third.candidates],
            [c.final_fusion_score for c in fourth.candidates],
        )
