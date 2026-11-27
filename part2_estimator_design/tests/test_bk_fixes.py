"""Unit & regression tests for baseline-killer fixes #1-#5 and recheck fixes."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cluster"))

import part1_bridge  # noqa: E402,F401
from reframe_run import build  # noqa: E402


def test_fix1_igse_dead_context_pruning():
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="individual_mass", need_prior=False)
    r_old = [sel.run(np.random.default_rng(100 + t), "FC_SE", 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=False) for t in range(5)]
    r_new = [sel.run(np.random.default_rng(100 + t), "FC_SE", 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=True) for t in range(5)]
    assert all(r["correct"] and r["status"] == "certified" for r in r_new)
    assert sum(r["block_failures"] + r["history_failures"] for r in r_new) == 0
    assert np.mean([r["selection_shots"] for r in r_new]) < 0.5 * np.mean([r["selection_shots"] for r in r_old])


def test_fix3_alt_pruned_and_sgse_prior():
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_linf", need_prior=True)
    for pd in (False, True):
        r_se = sel.run(np.random.default_rng(200), "FC_SE", 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=pd)
        for m in ("FC_SE_PRIOR", "FC_SE_ALT", "FC_SE_ALT_PRIOR"):
            r = sel.run(np.random.default_rng(200), m, 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=pd)
            assert r["correct"] and r["status"] == "certified"
            assert r["block_failures"] == 0 and r["history_failures"] == 0
            assert r["fallback_designs"] == 0
            if m == "FC_SE_ALT":
                # Upgraded 15-iter pruned ALT must never plan more shots than fixed FC_SE
                assert r["blocks"][0]["plan_total"] <= r_se["blocks"][0]["plan_total"]


def test_fix4_qwc_linf_zero_cz_and_weighted_completion():
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="qwc_linf", need_prior=False)
    assert int(sel.library.two_qubit_counts().max()) == 0
    for m in ("FC_SE", "FC_SE_ALT", "FC_SE_CS_DATA"):
        r = sel.run(np.random.default_rng(300), m, 0.1, 0.05, restart_ratio=0.0, batch_fix=True, split_mode="convex", prune_dead=True)
        assert r["correct"] and r["status"] == "certified"
        assert "fixed_invalid" not in r["design_choices"]


def test_fix5_floor_cap_scales_with_floor():
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_linf", need_prior=False)
    for fl in (8, 32, 128, 400):
        r = sel.run(np.random.default_rng(400), "FC_SE", 0.0, 0.05, restart_ratio=0.0, batch_fix=True, floor=fl, prune_dead=True)
        assert r["correct"] and r["status"] == "certified"
        b0 = r["blocks"][0]
        assert b0["base_total"] <= max(4096, 2 * fl * b0["contexts"]) or b0["base_total"] == fl * b0["contexts"]


def test_fix2_convex_softmax_zero_fixed_invalid():
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_linf", need_prior=True)
    for m in ("FC_SE_CS_DATA", "FC_SE_CS"):
        for t in range(5):
            r = sel.run(
                np.random.default_rng(500 + t), m, 0.0, 0.05,
                restart_ratio=0.0, batch_fix=True, split_mode="convex", prune_dead=True,
            )
            assert r["correct"] and r["status"] == "certified"
            assert "fixed_invalid" not in r["design_choices"]
            assert r["block_failures"] == 0 and r["history_failures"] == 0


def test_allocate_underflow_guard_extreme_range():
    from allocation import allocate, reconstruction_variances

    eps = 1e-3
    cases = [
        np.array([[10.0, 0.0], [1e-6, 1e-18]]),
        np.array([[10.0, 0.0], [1e-2, 1e-10]]),
        np.array([[10.0, 0.0], [1e-10, 1e-90]]),
    ]
    for sigmas in cases:
        shots = allocate(sigmas, eps)
        assert shots[0] > 0.0 and shots[1] > 0.0
        v = reconstruction_variances(sigmas ** 2, shots)
        assert np.all(np.isfinite(v)) and np.max(v) <= eps ** 2 * (1.0 + 1e-9)


def test_tiny_shots_active_union_no_keyerror_or_fixed_invalid():
    """When allocate() gives 0 < plan[a] <= 1e-9 to a used context, rounded_total and active still fund it."""
    from reframe import rounded_total

    plan = np.array([1.0e8, 1.0e-14, 0.0])
    assert rounded_total(plan, floor=32, used_contexts={0, 1}) == 100_000_032
    # Integration check on DesignSet.solve with floor parameter and extreme-scale coordinates
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_linf", need_prior=False)
    for m in ("FC_SE", "FC_SE_ALT", "FC_SE_CS_DATA"):
        r = sel.run(np.random.default_rng(600), m, 0.0, 0.05, restart_ratio=0.0, batch_fix=True, split_mode="convex", prune_dead=True)
        assert r["correct"] and r["status"] == "certified"
        assert "fixed_invalid" not in r["design_choices"]


def test_jctc_r2_quad_modes_with_prune_dead_and_prior_methods():
    import jctc_r2_experiments as r2
    from reframe import PRIOR_METHODS

    assert {"FC_SE_CS", "FC_SE_PRIOR", "FC_SE_ALT_PRIOR"}.issubset(set(PRIOR_METHODS))
    sel, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_linf", need_prior=True)
    for hmode in ("quad_x0", "quad_own", "linear"):
        for method in ("FC_SE", "FC_SE_CS_DATA", "FC_SE_PRIOR", "FC_SE_ALT", "FC_SE_FW"):
            rec = r2.run_extended(
                sel, np.random.default_rng(700), method, 0.0, 0.05,
                history_mode=hmode, split_mode="convex", prune_dead=True,
            )
            assert rec["rho_good"] and rec["status"] == "certified"
            assert rec["block_failures"] == 0 and rec["history_failures"] == 0
            assert not any(b["choice"] == "fixed_invalid" for b in rec["blocks"])


def test_fc_l2_and_fw_and_convex_duality_and_pilot2():
    import jctc_r2_experiments as r2
    import pilot_bk_rehome_regroup as p2
    from reframe_traj_run import tasks_for

    # Pool l2 grouping
    sel_l2, _, _ = build("H4_square_eq_side1p0_ADAPT3", 1e10, grouping="fc_l2", need_prior=True)
    for m in ("FC_SE", "FC_SE_FW", "FC_SE_FW_PRIOR"):
        r = sel_l2.run(np.random.default_rng(800), m, 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=True)
        assert r["correct"] and r["status"] == "certified"
        assert r["block_failures"] == 0 and r["history_failures"] == 0

    # Exact convex simplex Fenchel dual lower bound:
    # (a) Reviewer 7's 2-context empty-context torture test must achieve exact 0.00% gap (no kink!)
    from design import FragmentProblem

    p_toy = FragmentProblem(
        0,
        np.array([0, 1], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        {0: 1.0},
        np.array([0], dtype=np.int64),
        lambda a, pp: np.eye(len(pp)),
    )
    p_toy.x = np.array([1.0, 0.0])  # context 1 is completely empty (Q_1 = 0)
    eps_toy = 0.01
    lb_toy = r2.compute_convex_fenchel_dual([p_toy], [0], 2, eps_toy, np.array([1.0]))
    opt_toy = 1.0 / (eps_toy ** 2)
    assert abs(lb_toy - opt_toy) / opt_toy < 1e-10

    # (b) Full-pool H4 convex duality (identity & exact covariances)
    r2.DEFAULT_GROUPING = "fc_linf"
    for cm in ("identity", "exact"):
        dres = r2.worker_task5_convex_duality("H4_a1_ADAPT5", cm, None)
        assert dres["dual_lb"] > 0.0 and dres["dual_lb"] <= dres["primal_cont"] * (1.0 + 1e-6)
        assert dres["gap_pct"] < 15.0

    # Pilot 1 FC_SE_FW must NOT freeze when a covering context has n_cur == 0
    sel_fw, _, _ = build("H4_square_eq_side1p0_ADAPT5", 1e10, grouping="fc_linf", need_prior=True)
    r_fw = sel_fw.run(np.random.default_rng(850), "FC_SE_FW", 0.0, 0.05, restart_ratio=0.0, batch_fix=True, prune_dead=True)
    assert r_fw["correct"] and r_fw["status"] == "certified" and r_fw["block_failures"] == 0

    # Pilot 2 REHOME & REGROUP on a multi-block state (assert r >= 2 paths actually execute!)
    for mode in ("rehome", "regroup_se", "regroup_cs"):
        rr = p2.run_consolidated(sel_fw, np.random.default_rng(900), mode, 0.0, 0.05, prune_dead=True)
        assert rr["rho_good"] and rr["status"] == "certified"
        assert rr["block_failures"] == 0
        if mode == "rehome":
            assert rr["rehome_count"] >= 1
        else:
            assert rr["regroup_count"] >= 1

    # Trajectory task_id distinguishes prune_dead
    proto = {"protocol_version": "GS-1.0"}
    t_f = tasks_for(proto, "H4_a1", "FC_SE", "strict", 1, 0, prune_dead=False)[0]
    t_t = tasks_for(proto, "H4_a1", "FC_SE", "strict", 1, 0, prune_dead=True)[0]
    assert t_f["task_id"] != t_t["task_id"] and t_f["seed"] == t_t["seed"]

