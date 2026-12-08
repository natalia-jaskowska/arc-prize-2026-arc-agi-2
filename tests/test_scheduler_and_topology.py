"""Tests for TwoPassScheduler, TaskAdmission, PCIe topology pairing, and vLLM serve builder."""

from __future__ import annotations

import unittest

from arc2_solver.config import AdmissionConfig, CompetitionConfig
from arc2_solver.scheduler import TaskAdmission, TwoPassScheduler
from arc2_solver.serving.topology import select_topology_pairs
from arc2_solver.serving.vllm_launch import build_vllm_serve_command


class TestSchedulerAndTopology(unittest.TestCase):
    def test_two_pass_scheduler_no_overlap_and_pass1_priority(self) -> None:
        sched = TwoPassScheduler(["t1", "t2", "t3"], shuffle_seed=201)
        j1 = sched.next_job()
        j2 = sched.next_job()
        j3 = sched.next_job()
        assert j1 and j2 and j3
        self.assertEqual({j1.pass_number, j2.pass_number, j3.pass_number}, {1})
        self.assertIsNone(sched.next_job())  # All 3 tasks active in Pass 1

        sched.mark_complete(j2.job_id)
        j4 = sched.next_job()
        assert j4 is not None
        self.assertEqual(j4.task_id, j2.task_id)
        self.assertEqual(j4.pass_number, 2)

        sched.mark_complete(j4.job_id)
        sched.mark_complete(j1.job_id)
        sched.mark_complete(j3.job_id)
        j5 = sched.next_job()
        j6 = sched.next_job()
        assert j5 and j6
        self.assertEqual({j5.task_id, j6.task_id}, {j1.task_id, j3.task_id})
        self.assertEqual({j5.pass_number, j6.pass_number}, {2})

    def test_task_admission_cutoff(self) -> None:
        cfg = AdmissionConfig(wall_seconds=43_200, stop_new_tasks_before_deadline_seconds=3_600)
        adm = TaskAdmission(started_at=1000.0, config=cfg)
        self.assertTrue(adm.can_admit(now=1000.0 + 39_599.0))
        self.assertFalse(adm.can_admit(now=1000.0 + 39_600.0))

    def test_pcie_topology_pair_selection(self) -> None:
        # GPUs (0,2) and (1,3) share PIX bridges while other pairs cross SYS.
        topo = """
            GPU0 GPU1 GPU2 GPU3
        GPU0  X   SYS  PIX  SYS
        GPU1 SYS   X   SYS  PIX
        GPU2 PIX  SYS   X   SYS
        GPU3 SYS  PIX  SYS   X
        """
        pairs = select_topology_pairs(topo, [0, 1, 2, 3])
        self.assertEqual(pairs, ((0, 2), (1, 3)))

    def test_vllm_serve_command_contains_competition_flags(self) -> None:
        cfg = CompetitionConfig()
        cmd = build_vllm_serve_command("/models/reap50", cfg.serving)
        joined = " ".join(cmd)
        self.assertIn("--tensor-parallel-size 4", joined)
        self.assertIn("--enable-expert-parallel", joined)
        self.assertIn("--moe-backend humming", joined)
        self.assertIn("--kv-cache-dtype int4_qsa_affine_group64", joined)
        self.assertIn("--max-model-len 262144", joined)


if __name__ == "__main__":
    unittest.main()
