from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tbm_cutter_index.coordinator import CutterIndexCoordinator
from tbm_cutter_index.cutter_window_match.contracts import CutterQuery

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs" / "tbm_index_policy.json"
DATA_DIR = PROJECT_ROOT / "sample_data"

REQ_START = 1733628800
REQ_END = 1733680000


def _query(query_id: str = "Q-XP") -> CutterQuery:
    return CutterQuery(
        query_id=query_id,
        text="granite hard rock face cutter",
        target_cutter_type="face_single",
        target_ucs_mpa=210.0,
        target_quartz_pct=0.46,
        target_cai=3.9,
        target_track_radius_mm=1800.0,
        target_blade_width_mm=22.0,
        req_start=REQ_START,
        req_end=REQ_END,
        top_k=8,
    )


class TestCrossProcessSearchCoherence(unittest.TestCase):
    def _publish_epoch(self, db_path: Path) -> CutterIndexCoordinator:
        coord = CutterIndexCoordinator(db_path=db_path, policy_path=POLICY_PATH)
        deltas = json.loads((DATA_DIR / "cutter_wear_deltas.json").read_text(encoding="utf-8"))
        intake = coord.clean_intake(deltas["events"], batch_id="XP-INTAKE")
        coord.stage_from_deltas(intake.accepted, epoch_id="epoch-0001", merge_with_active=False)
        gen = coord.epoch_service.current_pointer().generation
        coord.publish_epoch("epoch-0001", expected_generation=gen, reason="XP_PUBLISH")
        return coord

    def test_overlapping_abort_visible_to_other_process_non_overlapping_keeps_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "shared.sqlite3"
            coord_a = self._publish_epoch(db_path)
            # Second coordinator over the same WAL store simulates another process.
            coord_b = CutterIndexCoordinator(db_path=db_path, policy_path=POLICY_PATH)

            query = _query()
            first_b, _ = coord_b.search_and_score(query)
            self.assertFalse(first_b.cache_hit)
            self.assertIn("0042-F04", [c.cutter_id for c in first_b.candidates])
            second_b, _ = coord_b.search_and_score(query)
            self.assertTrue(second_b.cache_hit)

            # Process A commits an abort whose lockout overlaps the query window.
            coord_a.record_spall_abort(
                cutter_id="0042-F04",
                fault_code="RING_SPALL",
                lock_start=REQ_START + 1000,
                lock_end=REQ_START + 20000,
                severity="HIGH",
                note="cross-process lockout",
            )
            third_b, _ = coord_b.search_and_score(query)
            self.assertFalse(third_b.cache_hit)
            self.assertNotIn("0042-F04", [c.cutter_id for c in third_b.candidates])
            self.assertEqual(
                third_b.filtered_out_reasons.get("TOMBSTONE_MAINTENANCE_LOCKOUT"),
                1,
            )

            # Process A commits another abort that does NOT overlap the window:
            # B's retry of the same input must hit the cache, positions identical.
            coord_a.record_spall_abort(
                cutter_id="0042-F03",
                fault_code="ECCENTRIC_WEAR",
                lock_start=REQ_END + 50000,
                lock_end=REQ_END + 90000,
                severity="MEDIUM",
                note="far-future non-overlapping lockout",
            )
            fourth_b, _ = coord_b.search_and_score(query)
            self.assertTrue(fourth_b.cache_hit)
            self.assertEqual(
                [c.cutter_id for c in third_b.candidates],
                [c.cutter_id for c in fourth_b.candidates],
            )
            self.assertEqual(
                [c.final_fusion_score for c in third_b.candidates],
                [c.final_fusion_score for c in fourth_b.candidates],
            )

    def test_concurrent_abort_commits_all_visible_to_other_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "shared.sqlite3"
            coord_a = self._publish_epoch(db_path)
            coord_b = CutterIndexCoordinator(db_path=db_path, policy_path=POLICY_PATH)

            locked = ["0042-C01", "0042-C02", "0042-F03", "0042-F04", "0042-F05", "0042-F06"]
            coords = [coord_a, coord_b]
            barrier = threading.Barrier(len(locked))
            errors: list[BaseException] = []

            def _commit(idx: int, cutter_id: str) -> None:
                try:
                    barrier.wait(timeout=10)
                    coords[idx % 2].record_spall_abort(
                        cutter_id=cutter_id,
                        fault_code="RING_SPALL",
                        lock_start=REQ_START + 100 + idx,
                        lock_end=REQ_START + 30000 + idx,
                        severity="HIGH",
                        note=f"concurrent abort {idx}",
                    )
                except BaseException as exc:  # noqa: BLE001 - collected for assertion
                    errors.append(exc)

            threads = [threading.Thread(target=_commit, args=(i, cid)) for i, cid in enumerate(locked)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

            self.assertEqual(errors, [])
            persisted = coord_a.store.list_tombstones(active_only=True)
            self.assertEqual({row["cutter_id"] for row in persisted}, set(locked))

            # Every overlapping lockout must be reflected in the other process's
            # very next ranking for the overlapping window.
            resp_b, _ = coord_b.search_and_score(_query("Q-XP-AFTER"))
            self.assertFalse(resp_b.cache_hit)
            hit_ids = [c.cutter_id for c in resp_b.candidates]
            for cid in locked:
                self.assertNotIn(cid, hit_ids)
            self.assertEqual(sorted(hit_ids), ["0042-G07", "0042-G08"])
            self.assertEqual(resp_b.filtered_out_reasons.get("TOMBSTONE_MAINTENANCE_LOCKOUT"), len(locked))

    def test_life_scorer_receives_final_fusion_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fused.sqlite3"
            coord = self._publish_epoch(db_path)
            query = _query("Q-FUSED")
            with mock.patch.object(
                coord.scorer_service,
                "score_batch",
                wraps=coord.scorer_service.score_batch,
            ) as spy:
                match_resp, scored = coord.search_and_score(query)
            self.assertTrue(match_resp.candidates)
            self.assertEqual(len(scored), len(match_resp.candidates))
            score_inputs = spy.call_args.args[0]
            self.assertEqual(len(score_inputs), len(match_resp.candidates))
            for item, cand in zip(score_inputs, match_resp.candidates):
                self.assertEqual(item.cutter_id, cand.cutter_id)
                self.assertEqual(item.rrf_score, cand.final_fusion_score)
            # The fused score must actually differ from the raw RRF score for
            # cutters with exposure-position IPS debias, proving the new input.
            self.assertTrue(
                any(c.final_fusion_score != c.rrf_score for c in match_resp.candidates),
                "expected IPS debias to make final_fusion_score differ from rrf_score",
            )


if __name__ == "__main__":
    unittest.main()
