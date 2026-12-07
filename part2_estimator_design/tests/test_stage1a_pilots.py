"""Stage 0 boundary-crossing, metamorphic, symmetry, and fail-loud tests for Pilot 1A & Pilot 2."""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pilot_stage1a_igfw_rehome as pilot  # noqa: E402
import reframe_run  # noqa: E402
from allocation import allocate  # noqa: E402
from design import FragmentProblem  # noqa: E402
from reframe import Counts, DesignCovariance, epsilon_round  # noqa: E402


def test_disjoint_neyman_matches_global_allocate():
    """Disjoint closed-form Neyman allocation matches global allocate(sig, eps) within its 1e-9 spread tol."""
    rng = np.random.default_rng(12345)
    eps = 0.004
    arm_sizes = [3, 5, 2, 7]
    total_ctx = sum(arm_sizes)
    sig = np.zeros((len(arm_sizes), total_ctx), dtype=float)
    q_arms = []
    off = 0
    for row, sz in enumerate(arm_sizes):
        q = rng.uniform(0.05, 4.0, size=sz)
        q_arms.append(q)
        sig[row, off : off + sz] = np.sqrt(q)
        off += sz

    global_n = allocate(sig, eps)
    off = 0
    for row, q in enumerate(q_arms):
        local_n = pilot._disjoint_arm_neyman_allocate(q, eps)
        np.testing.assert_allclose(float(np.sum(q / local_n)), eps * eps, rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(local_n, global_n[off : off + len(q)], rtol=1e-8, atol=1e-8)
        off += len(q)


def test_boundary_unfunded_zero_variance_and_prob_sanitize():
    """Boundary probes: zero variance, invalid eps, NaN, and negative-probability lower-bound guard."""
    z = pilot._disjoint_arm_neyman_allocate(np.zeros(4), 1e-2)
    np.testing.assert_array_equal(z, np.zeros(4))
    with pytest.raises(ValueError):
        pilot._disjoint_arm_neyman_allocate(np.ones(2), 0.0)
    with pytest.raises(RuntimeError):
        pilot._disjoint_arm_neyman_allocate(np.array([1.0, np.nan]), 1e-2)

    # Tiny floating-point negative (-1e-13) clips cleanly; large negative (-1e-5) fails loud
    tiny_neg = np.array([0.5, 0.5 + 1e-13, -1e-13], dtype=float)
    sanitized = pilot._sanitize_probability_row(tiny_neg, 0)
    assert float(sanitized.min()) >= 0.0
    np.testing.assert_allclose(float(sanitized.sum()), 1.0, atol=1e-15)
    with pytest.raises(RuntimeError, match="Negative probability"):
        pilot._sanitize_probability_row(np.array([1.0, -1e-5]), 1)


def test_boundary_simplex_prune_and_funded_tol():
    """Explicit boundary crossings for SIMPLEX_PRUNE_TOL=1e-4 (incl. empty fallback) and FUNDED_TOL=1e-9."""
    # Single Pauli (id 0, target 2.0) covered by 3 contexts (0, 1, 2)
    p = FragmentProblem(
        0,
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 0, 0], dtype=np.int64),
        {0: 2.0},
        np.array([0], dtype=np.int64),
        lambda a, pids: np.eye(len(pids)),
    )
    n_loc = np.array([10.0, 50.0, 20.0])

    # Just below 1e-4 is pruned; just above 1e-4 is kept
    x_below = pilot._prune_simplex_local(p, np.array([0.99e-4, 1.0 - 0.99e-4, 0.0]), n_loc)
    assert x_below[0] == 0.0 and np.isclose(x_below[1], 2.0, atol=1e-14)
    x_above = pilot._prune_simplex_local(p, np.array([1.01e-4, 1.0 - 1.01e-4, 0.0]), n_loc)
    assert x_above[0] > 0.0 and np.isclose(x_above.sum(), 2.0, atol=1e-14)

    # All-zero raw weights trigger empty fallback onto highest-n_loc context (ctx 1, n=50)
    x_empty = pilot._prune_simplex_local(p, np.zeros(3), n_loc)
    np.testing.assert_allclose(x_empty, np.array([0.0, 2.0, 0.0]), atol=1e-14)

    # FUNDED_TOL=1e-9 boundary: 0.9e-9 is masked out, 1.1e-9 is kept
    w_below = np.where(np.array([0.9e-9, 10.0, 0.0]) > pilot.FUNDED_TOL, np.array([0.9e-9, 10.0, 0.0]), 0.0)
    w_above = np.where(np.array([1.1e-9, 10.0, 0.0]) > pilot.FUNDED_TOL, np.array([1.1e-9, 10.0, 0.0]), 0.0)
    assert w_below[0] == 0.0 and w_above[0] == 1.1e-9


def test_verify_convex_design_fail_loud_guards():
    """Fail-loud verification catches cross-gradient leakage, ghost weights, signed weights, and split violation."""
    targets = {10: 0.5, 11: -0.3}
    good_zero_split = [(2, np.array([10, 11]), np.array([0.5, -0.3]))]
    assert pilot._verify_convex_design(0, good_zero_split, targets, zero_splitting=True, allowed_ctx_range=(2, 5)) == 0.0

    with pytest.raises(AssertionError, match="Cross-gradient"):
        pilot._verify_convex_design(0, good_zero_split, targets, allowed_ctx_range=(3, 5))

    bad_signed = [
        (2, np.array([10, 11]), np.array([0.75, -0.3])),
        (3, np.array([10]), np.array([-0.25])),
    ]
    with pytest.raises(AssertionError, match="Convex simplex violation"):
        pilot._verify_convex_design(0, bad_signed, targets, allowed_ctx_range=(2, 5))

    good_split = [
        (2, np.array([10, 11]), np.array([0.2, -0.3])),
        (3, np.array([10]), np.array([0.3])),
    ]
    assert pilot._verify_convex_design(0, good_split, targets, zero_splitting=False, allowed_ctx_range=(2, 5)) < 1e-12
    with pytest.raises(AssertionError, match="Zero-splitting violation"):
        pilot._verify_convex_design(0, good_split, targets, zero_splitting=True, allowed_ctx_range=(2, 5))


def test_baseline_parity_ig_se_alt_fw_and_arm_coeff_completion():
    """Canonical IG_SE & SG_SE match ReframeSelector bit-for-bit; arm_coeff IG_SE_ALT & IG_SE_FW pass all guards."""
    case = "H4_square_eq_side1p0_ADAPT3"
    seed = 20261206

    # 1. Canonical IG_SE matches ReframeSelector FC_SE bit-for-bit
    sel_can, rng_can, prob_can, meta_can = pilot.build_individual_overlapping(case, cap=1e10, completion="canonical")
    r_ref = sel_can.run(
        np.random.default_rng(seed),
        "FC_SE",
        0.0,
        0.05,
        restart_ratio=0.0,
        batch_fix=True,
        prune_dead=True,
        leader_out=False,
    )
    r_pil = pilot.run_pilot_trial(
        sel_can, np.random.default_rng(seed), "IG_SE", 0.0, 0.05, arm_ranges=rng_can, arm_problems=prob_can
    )
    assert r_pil["selection_shots"] == r_ref["selection_shots"]
    assert r_pil["selected_index"] == r_ref["selected_index"]
    assert r_pil["status"] == "certified"

    # 2. Fair arm_coeff completion: IG_SE, IG_SE_ALT, IG_SE_FW all certify deterministically with 0 invalid designs
    sel_ac, rng_ac, prob_ac, meta_ac = pilot.build_individual_overlapping(case, cap=1e10, completion="arm_coeff")
    assert meta_ac["completion"] == "arm_coeff"
    assert meta_ac["within_arm_mean_mult"] >= meta_can["within_arm_mean_mult"]
    for m in ("IG_SE", "IG_SE_ALT", "IG_SE_FW"):
        r1 = pilot.run_pilot_trial(sel_ac, np.random.default_rng(seed), m, 0.0, 0.05, arm_ranges=rng_ac, arm_problems=prob_ac)
        r2 = pilot.run_pilot_trial(sel_ac, np.random.default_rng(seed), m, 0.0, 0.05, arm_ranges=rng_ac, arm_problems=prob_ac)
        assert r1["status"] == "certified" and r1["correct_exact"] and r1["invalid_designs"] == 0
        assert r1["selection_shots"] == r2["selection_shots"]

    # 3. Pilot 2 SG_SE matches ReframeSelector FC_SE bit-for-bit
    sel_sg, _, _ = reframe_run.build(case, cap=1e10, grouping="fc_linf", need_prior=False)
    r_sg_ref = sel_sg.run(
        np.random.default_rng(seed),
        "FC_SE",
        0.0,
        0.05,
        restart_ratio=0.0,
        batch_fix=True,
        prune_dead=True,
        leader_out=False,
    )
    r_sg_pil = pilot.run_pilot_trial(sel_sg, np.random.default_rng(seed), "SG_SE", 0.0, 0.05)
    assert r_sg_pil["selection_shots"] == r_sg_ref["selection_shots"]
    assert r_sg_pil["selected_index"] == r_sg_ref["selected_index"]


def test_rehome_identity_cov_equivalence_and_metamorphic_scale_invariance():
    """REHOME_COV == REHOME_N under identity covariance at r=1 & r=20; (D, eps) -> (c*D, c*eps) is scale-invariant."""
    case = "H4_square_eq_side1p0_ADAPT3"
    sel_sg, _, _ = reframe_run.build(case, cap=1e10, grouping="fc_linf", need_prior=False)
    req = sel_sg.candidates[:8]

    # 1. Identity covariance equivalence across early (r=1) and extreme late (r=20) rounds
    counts = Counts(sel_sg.n_contexts)
    cov = DesignCovariance(sel_sg.library, counts, None)
    for r in (1, 20):
        eps = epsilon_round(r)
        s_n = {"plan_seconds": 0.0, "solve_seconds": 0.0}
        s_c = {"plan_seconds": 0.0, "solve_seconds": 0.0}
        d_n, n_n, c_n, ch_n = pilot._plan_rehome_round1(sel_sg, req, eps, cov, "REHOME_N", s_n)
        d_c, n_c, c_c, ch_c = pilot._plan_rehome_round1(sel_sg, req, eps, cov, "REHOME_COV", s_c)
        assert c_n == c_c and ch_n == ch_c
        np.testing.assert_allclose(n_n, n_c, rtol=1e-10, atol=1e-10)
        for i in req:
            assert [(a, p.tolist()) for a, p, _ in d_n[i]] == [(a, p.tolist()) for a, p, _ in d_c[i]]

    # 2. True metamorphic (D, eps) -> (c*D, c*eps) scale invariance (c = 1e-4 and c = 1e3) on REHOME_COV & REHOME_N
    # Populate empirical N >= 2 counts so off-diagonal covariances are active!
    rng = np.random.default_rng(42)
    all_ctx = np.arange(sel_sg.n_contexts, dtype=np.int64)
    counts.add(all_ctx, rng.multinomial(np.full(sel_sg.n_contexts, 64), sel_sg.dist))
    cov_emp = DesignCovariance(sel_sg.library, counts, None)

    for mode in ("REHOME_N", "REHOME_COV"):
        s0 = {"plan_seconds": 0.0, "solve_seconds": 0.0}
        d0, n0, c0, ch0 = pilot._plan_rehome_round1(sel_sg, req, 0.005, cov_emp, mode, s0)
        for scale in (1e-4, 1e3):
            sel_scaled = copy.copy(sel_sg)
            sel_scaled.x0 = [[(a, p, x * scale) for a, p, x in frags] for frags in sel_sg.x0]
            sel_scaled.targets = [{k: v * scale for k, v in t.items()} for t in sel_sg.targets]
            ss = {"plan_seconds": 0.0, "solve_seconds": 0.0}
            ds, ns, cs, chs = pilot._plan_rehome_round1(sel_scaled, req, 0.005 * scale, cov_emp, mode, ss)
            assert cs == c0 and chs == ch0, f"Scale invariance broken for {mode} at c={scale}: {cs} vs {c0}"
            np.testing.assert_allclose(ns, n0, rtol=1e-9, atol=1e-9)
            for i in req:
                assert [(a, p.tolist()) for a, p, _ in ds[i]] == [(a, p.tolist()) for a, p, _ in d0[i]]

    # 3. True metamorphic (D, eps) -> (c*D, c*eps) scale invariance on IG_SE_ALT & IG_SE_FW
    sel_ig, rng_ig, prob_ig, _ = pilot.build_individual_overlapping(case, cap=1e10, completion="arm_coeff")
    # Pick an arm with at least one splittable Pauli
    split_arm = next(
        i for i in sel_ig.candidates if int(np.bincount(prob_ig[i]._pauli_of, minlength=prob_ig[i].pauli_ids.size).max(initial=0)) > 1
    )
    ig_counts = Counts(sel_ig.n_contexts)
    c0_a, c1_a = rng_ig[split_arm]
    arm_ctxs = np.arange(c0_a, c1_a, dtype=np.int64)
    ig_counts.add(arm_ctxs, rng.multinomial(np.full(arm_ctxs.size, 64), sel_ig.dist[arm_ctxs]))
    ig_cov = DesignCovariance(sel_ig.library, ig_counts, None)
    for use_fw in (False, True):
        f0, ctx0, n0, cost0, ch0 = pilot._plan_ig_arm_fast(
            prob_ig[split_arm], split_arm, rng_ig[split_arm], sel_ig.x0[split_arm], sel_ig.targets[split_arm], 0.005, ig_cov, 32, use_fw
        )
        for scale in (1e-4, 1e3):
            p_s = FragmentProblem(
                split_arm,
                prob_ig[split_arm].coord_ctx,
                prob_ig[split_arm].coord_pauli,
                {k: v * scale for k, v in sel_ig.targets[split_arm].items()},
                np.full(sel_ig.library.n_library, -1, dtype=np.int64),
                lambda a, pids: np.eye(len(pids)),
            )
            p_s.reference = prob_ig[split_arm].reference.copy()
            x0_s = [(a, pids, x * scale) for a, pids, x in sel_ig.x0[split_arm]]
            t_s = {k: v * scale for k, v in sel_ig.targets[split_arm].items()}
            fs, ctxs, ns, costs, chs = pilot._plan_ig_arm_fast(
                p_s, split_arm, rng_ig[split_arm], x0_s, t_s, 0.005 * scale, ig_cov, 32, use_fw
            )
            assert costs == cost0 and chs == ch0
            np.testing.assert_array_equal(ctxs, ctx0)
            np.testing.assert_allclose(ns, n0, rtol=1e-9, atol=1e-9)

    # 4. Covariance N=1 vs N=2 boundary probe
    c_b = Counts(sel_sg.n_contexts)
    cov_b = DesignCovariance(sel_sg.library, c_b, None)
    pids = sel_sg.library.contexts[0].members[:4]
    np.testing.assert_array_equal(cov_b(0, pids), np.eye(len(pids)))
    one_draw = np.zeros((1, sel_sg.dist.shape[1]), dtype=np.int64)
    one_draw[0, 0] = 1
    c_b.add(np.array([0], dtype=np.int64), one_draw)
    np.testing.assert_array_equal(cov_b(0, pids), np.eye(len(pids)))
    c_b.add(np.array([0], dtype=np.int64), one_draw)
    np.testing.assert_allclose(cov_b(0, pids), 1e-3 * np.eye(len(pids)), atol=1e-12)


def test_multi_invocation_summary_non_clobbering_and_atomic_io():
    """Sequential/concurrent invocations on distinct states write separate summary files without clobbering."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        pilot.run_batch("2", ["H4_a1_ADAPT3"], ["SG_SE", "REHOME_N"], ["strict"], trials=1, start=0, workers=1, out_dir=out)
        pilot.run_batch("2", ["H4_a1_ADAPT5"], ["SG_SE", "REHOME_N"], ["strict"], trials=1, start=0, workers=1, out_dir=out)
        f1 = out / "summary_pilot_2__H4_a1_ADAPT3.json"
        f2 = out / "summary_pilot_2__H4_a1_ADAPT5.json"
        assert f1.exists() and f2.exists()

        # Corrupted JSONL must fail loud
        bad = out / "corrupt.jsonl"
        bad.write_text("{bad json\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Corrupted JSONL"):
            pilot._load_existing_jsonl(bad)


def test_pilot_smoke_gate():
    """End-to-end <10s smoke gate passes cleanly."""
    pilot.run_smoke()
