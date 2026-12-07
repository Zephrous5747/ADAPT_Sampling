"""Stage 0 tests for Pilot 1B (IG-SE / IG-SE-ALT / IG-SE-FW ADAPT-VQE trajectories)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pilot_stage1a_1b_traj as p1b  # noqa: E402
import pilot_stage1a_igfw_rehome as p1a  # noqa: E402
import reframe_traj_run  # noqa: E402


def test_protocol_limits_task_id_and_paired_seed_match_traj_cas():
    """All 9 BASE_CASE limits, cap/gtol task_id sensitivity, and trial-0 FC_SE seed match traj_cas."""
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))
    for sid in reframe_traj_run.BASE_CASE:
        mg, sc, tc = p1b._limits_for_system(sid, protocol)
        if sid.startswith("H2O_cas"):
            assert (mg, sc, tc) == (40, 1e11, 1e13)
        else:
            assert (mg, sc, tc) == (60, 1e10, 1e12)
    with pytest.raises(ValueError):
        p1b._limits_for_system("NO_SUCH_SYS", protocol)

    seed, base_key = p1b._paired_traj_seed(protocol, "H2O_cas_str", "rho010", 0, base_method="FC_SE")
    assert seed == 17352548067311133264

    # Task ID changes when selection_cap, trajectory_cap, or gtol changes
    t0 = p1b._traj_task_id(base_key, "IG_SE", "arm_coeff", False, 40, 1e11, 1e13, 1e-5)
    t_sc = p1b._traj_task_id(base_key, "IG_SE", "arm_coeff", False, 40, 1e10, 1e13, 1e-5)
    t_tc = p1b._traj_task_id(base_key, "IG_SE", "arm_coeff", False, 40, 1e11, 1e12, 1e-5)
    t_gt = p1b._traj_task_id(base_key, "IG_SE", "arm_coeff", False, 40, 1e11, 1e13, 1e-6)
    assert len({t0, t_sc, t_tc, t_gt}) == 4


def test_step0_parity_with_pilot1a_and_canonical_completion_plus_exact():
    """Step-0 selection matches pilot1a.run_pilot_trial bit-for-bit; canonical completion & compute_exact=True work."""
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))
    seed, base_key = p1b._paired_traj_seed(protocol, "H4_a1", "rho010", 0, base_method="FC_SE")

    # 1. arm_coeff step-0 parity with pilot1a.run_pilot_trial + compute_exact=True
    study = p1b.IGStudy("H4_a1", 1e10, 1e12, 1, 1e-5, completion="arm_coeff", leader_out=False, compute_exact=True)
    assert study.exact_iterations == 1 and len(study.exact_energy_errors) == 2 and study.exact_bfgs_failures == 0

    task = {
        "task_id": p1b._traj_task_id(base_key, "IG_SE_FW", "arm_coeff", False, 1, 1e10, 1e12, 1e-5),
        "system_id": "H4_a1",
        "method": "IG_SE_FW",
        "setting_id": "rho010",
        "rho": 0.1,
        "delta": 0.05,
        "trial": 0,
        "seed": seed,
    }
    rec = study.run_trajectory(task, ckpt_path=None)
    assert rec["bfgs_failures"] == 0 and rec["interval_conflicts"] == 0
    assert rec["selections"][0]["bfgs_success"] is True

    # Direct pilot1a.run_pilot_trial on the exact same HF state & library gives bit-for-bit identical step-0 shots/selection
    full_hf = study.system.full_state(study.system.hf)
    dist_hf = p1a._build_distributions_inplace(study.library, full_hf)
    np.testing.assert_allclose(dist_hf, study._update_distributions_inplace(full_hf), atol=1e-15)
    prob_hf = p1b.problem_at(study.system.problem, full_hf, f"{study.case}_step0", energy=study.system.energy(study.system.hf), sector_gradients=study.system.gradients(study.system.hf))
    sel_1a = p1b.ReframeSelector(prob_hf, study.library, dist_hf, study.base, study.coords, None, cap=1e10)
    res_1a = p1a.run_pilot_trial(sel_1a, np.random.default_rng(seed), "IG_SE_FW", 0.1, 0.05, arm_ranges=study.arm_ranges, arm_problems=study.arm_problems)
    assert rec["selections"][0]["shots"] == res_1a["selection_shots"]
    assert rec["selections"][0]["selected"] == res_1a["selected_index"]

    # 2. canonical completion path runs cleanly
    study_can = p1b.IGStudy("H4_a1", 1e10, 1e12, 1, 1e-5, completion="canonical", leader_out=False, compute_exact=False)
    rec_can = study_can.run_trajectory({**task, "method": "IG_SE"}, ckpt_path=None)
    assert rec_can["iterations"] == 1 and rec_can["invalid_designs"] == 0 and rec_can["bfgs_failures"] == 0


def test_checkpoint_interrupt_resume_bit_for_bit_parity():
    """Interrupted trajectory resumed from step-0 checkpoint matches uninterrupted 3-step run bit-for-bit."""
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))
    seed, base_key = p1b._paired_traj_seed(protocol, "H4_a1", "rho010", 0, base_method="FC_SE")
    tid = p1b._traj_task_id(base_key, "IG_SE_FW", "arm_coeff", False, 3, 1e10, 1e12, 1e-5)

    study = p1b.IGStudy("H4_a1", 1e10, 1e12, 3, 1e-5, completion="arm_coeff", leader_out=False, compute_exact=False)
    task = {
        "task_id": tid,
        "system_id": "H4_a1",
        "method": "IG_SE_FW",
        "setting_id": "rho010",
        "rho": 0.1,
        "delta": 0.05,
        "trial": 0,
        "seed": seed,
    }

    full_rec = study.run_trajectory(task, ckpt_path=None)
    assert full_rec["iterations"] == 3 and full_rec["invalid_designs"] == 0 and full_rec["bfgs_failures"] == 0
    assert full_rec["rho_good_count"] == 3

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ckpt.json"
        orig_save = p1b._save_checkpoint
        snap_after_0 = None

        def _spy_save(path, steps):
            nonlocal snap_after_0
            orig_save(path, steps)
            if len(steps) == 1:
                snap_after_0 = json.loads(path.read_text(encoding="utf-8"))

        p1b._save_checkpoint = _spy_save
        try:
            study.run_trajectory(task, ckpt_path=ckpt)
        finally:
            p1b._save_checkpoint = orig_save
        assert snap_after_0 is not None and len(snap_after_0["steps"]) == 1
        assert not ckpt.exists()  # cleaned up after normal completion

        ckpt.write_text(json.dumps(snap_after_0), encoding="utf-8")
        resumed_rec = study.run_trajectory(task, ckpt_path=ckpt)
        assert resumed_rec["total_shots"] == full_rec["total_shots"]
        assert [s["selected"] for s in resumed_rec["selections"]] == [s["selected"] for s in full_rec["selections"]]
        assert [s["shots"] for s in resumed_rec["selections"]] == [s["shots"] for s in full_rec["selections"]]
        np.testing.assert_allclose(resumed_rec["energy_errors"], full_rec["energy_errors"], rtol=1e-12, atol=1e-12)


def test_budget_boundaries_preserve_checkpoint_and_prevent_zeroshot_loop():
    """Straddles remaining=4096 AND 4096 < remaining < floor*n_active: both exit ended='budget' keeping ckpt on disk."""
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))
    seed, base_key = p1b._paired_traj_seed(protocol, "H4_a1", "rho010", 0, base_method="FC_SE")
    task = {
        "task_id": p1b._traj_task_id(base_key, "IG_SE", "arm_coeff", False, 3, 1e10, 4096.0, 1e-5),
        "system_id": "H4_a1",
        "method": "IG_SE",
        "setting_id": "rho010",
        "rho": 0.1,
        "delta": 0.05,
        "trial": 0,
        "seed": seed,
    }

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Exact threshold remaining == 4096 with pre-existing step-0 checkpoint preserved on disk
        ckpt1 = Path(tmp) / "ckpt_4096.json"
        dummy_step0 = {
            "k": 0,
            "selected": 0,
            "info": {
                "iteration": 0, "selected": 0, "selected_label": "op0", "status": "certified",
                "shots": 1000, "exact_best": True, "rho_good": True, "shortfall": 0.0,
                "n_blocks": 1, "rounds": 1, "block_failures": 0, "history_failures": 0,
                "interval_conflict": False, "cap_hit": False, "fallback": False,
                "fallback_designs": 0, "invalid_designs": 0, "rejected_cost_designs": 0,
                "optimized_designs": 0, "design_choices": ["fixed"], "max_abs_gradient": 0.1,
                "dist_seconds": 0.0, "solve_seconds": 0.0, "seconds": 0.0, "peak_rss_mb": 0.0,
            },
            "rng": p1b._serialize_rng_state(np.random.default_rng(seed).bit_generator.state),
        }
        p1b._save_checkpoint(ckpt1, [dummy_step0])
        # trajectory_cap = 1000 + 4096 = 5096 -> remaining at step 1 is exactly 4096 <= MIN_REMAINING_SHOTS
        study_4096 = p1b.IGStudy("H4_a1", 1e10, 5096.0, 3, 1e-5, completion="arm_coeff", leader_out=False, compute_exact=False)
        rec1 = study_4096.run_trajectory(task, ckpt_path=ckpt1)
        assert rec1["ended"] == "budget" and rec1["iterations"] == 1
        assert ckpt1.exists(), "Checkpoint must be preserved on ended='budget'"

        # 2. Boundary 4096 < remaining < floor*n_active (remaining=4500 on H4_a1 with 163*32=5216 > 4500):
        # Must terminate immediately as ended='budget' (NOT zero-shot loop to max_generators!) and preserve checkpoint.
        ckpt2 = Path(tmp) / "ckpt_4500.json"
        p1b._save_checkpoint(ckpt2, [dummy_step0])
        study_4500 = p1b.IGStudy("H4_a1", 1e10, 5500.0, 3, 1e-5, completion="arm_coeff", leader_out=False, compute_exact=False)
        rec2 = study_4500.run_trajectory(task, ckpt_path=ckpt2)
        assert rec2["ended"] == "budget" and rec2["iterations"] == 1
        assert ckpt2.exists(), "Checkpoint must be preserved on 0-shot budget exhaustion"


def test_corrupted_malformed_mismatched_checkpoints_and_summary_isolation():
    """Corrupted, malformed, and step-mismatched checkpoints fail loud; separate methods never clobber summaries."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        bad = out / "bad_ckpt.json"
        bad.write_text("{corrupted", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Corrupted checkpoint"):
            p1b._load_checkpoint(bad)

        malformed = out / "malformed.json"
        malformed.write_text(json.dumps({"wrong_key": 123}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="Malformed checkpoint"):
            p1b._load_checkpoint(malformed)

        # Step-k mismatch fails loud during replay
        mismatch = out / "mismatch.json"
        p1b._save_checkpoint(mismatch, [{"k": 5, "selected": 0, "info": {"shots": 0}, "rng": {}}])
        study = p1b.IGStudy("H4_a1", 1e10, 1e12, 2, 1e-5, completion="arm_coeff", leader_out=False, compute_exact=False)
        task = {"task_id": "t", "system_id": "H4_a1", "method": "IG_SE", "setting_id": "rho010", "rho": 0.1, "delta": 0.05, "trial": 0, "seed": 1}
        with pytest.raises(RuntimeError, match="Checkpoint step mismatch"):
            study.run_trajectory(task, ckpt_path=mismatch)

        # Per-method summaries do not clobber
        p1b.run_pilot1b_batch("H4_a1", ["IG_SE"], "rho010", 1, 0, out, max_generators=1, compute_exact=False)
        p1b.run_pilot1b_batch("H4_a1", ["IG_SE_FW"], "rho010", 1, 0, out, max_generators=1, compute_exact=False)
        assert (out / "summary_pilot_1b__H4_a1__IG_SE__rho010.json").exists()
        assert (out / "summary_pilot_1b__H4_a1__IG_SE_FW__rho010.json").exists()


def test_pilot1b_smoke_gate():
    """End-to-end <10s smoke gate passes cleanly."""
    p1b.run_smoke()
