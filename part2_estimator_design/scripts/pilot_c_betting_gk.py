#!/usr/bin/env python3
"""Track C compact pilot: (1) Waudby-Smith & Ramdas (2024) Predictable Plug-in
Empirical-Bernstein (PrPl-EB) anytime confidence sequence ratio-transferability check,
and (2) exact-covariance asymptotic Gaussian & Garivier-Kaufmann (2016) lower bounds.

Zero modifications to production src/: mirrors ReframeSelector.run() identically
(same block planning, doubling checkpoints, --prune-dead, stopping rules, RNG seeds),
swapping ONLY the statistical interval wrapper from Maurer-Pontil EB to PrPl-EB.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
os.environ.setdefault("FLEXIBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import reframe_run  # noqa: E402
from allocation import allocate  # noqa: E402
from design import DesignSet, FragmentProblem  # noqa: E402
from reframe import (  # noqa: E402
    CONFLICT_TOLERANCE,
    FIRST_CHECK,
    MAX_ROUNDS,
    T_MULT,
    TIE_TOLERANCE,
    Counts,
    DesignCovariance,
    ReframeSelector,
    epsilon_round,
    fragment_moments,
    magnitude_interval,
)


def psi_e(u: np.ndarray | float) -> np.ndarray | float:
    """Sub-exponential Empirical-Bernstein cumulant psi_E(u) = -log(1 - u) - u for u in [0, 1)."""
    return -np.log1p(-u) - u


# 24 geometric precision-scaling multipliers for stitched PrPl-EB (Howard et al. 2021 / Waudby-Smith & Ramdas 2024)
# Grid covers c_s = sqrt(2 log(2MS/delta) / P_T) across P_T in [10^0, 10^14] (i.e. sigma in [10^-7, 10^0])
GRID_SCALES = np.geomspace(1e-5, 1e2, 24)


def synthetic_prpl_coverage_check(n_trials: int = 5000, delta: float = 0.05) -> dict:
    """Stage 0 worst-case coverage verification of multi-context changing-design stitched PrPl-EB."""
    rng = np.random.default_rng(20261123)
    regimes = {
        "bernoulli_0.5": (0.5, 0.5),
        "skewed_0.02": (0.02, 0.98),
        "near_zero_var": (0.999, 0.001),
        "changing_design": (0.30, 0.30),  # same Pauli split w1+w2=1 across two contexts with changing (w1, w2)
    }
    results = {}
    n_grid = len(GRID_SCALES)
    log_term = math.log(2.0 * n_grid / delta)  # M = 1 candidate, S = n_grid scales
    for name, (p1, p2) in regimes.items():
        m1, m2 = 2.0 * p1 - 1.0, 2.0 * p2 - 1.0
        misses = 0
        for _ in range(n_trials):
            sum_lam = np.zeros(n_grid, dtype=float)
            sum_lam_y = np.zeros(n_grid, dtype=float)
            sum_v = np.zeros(n_grid, dtype=float)
            block_weights = [(0.6, 0.4), (0.3, 0.7), (0.85, 0.15)] if name == "changing_design" else [(0.5, 0.5)] * 3
            missed = False
            for blk_idx, (w1, w2) in enumerate(block_weights):
                mu_true = w1 * m1 + w2 * m2
                blk_n1 = blk_n2 = 0
                blk_s1 = blk_s2 = 0.0
                v_hat1 = 1.0 if blk_idx == 0 else max(1e-3, 4.0 * p1 * (1.0 - p1))
                v_hat2 = 1.0 if blk_idx == 0 else max(1e-3, 4.0 * p2 * (1.0 - p2))
                for ell in range(1, 5):
                    dn1 = 32 * (2 ** (ell - 1)) if ell == 1 else 32 * (2 ** (ell - 2))
                    dn2 = 32 * (2 ** (ell - 1)) if ell == 1 else 32 * (2 ** (ell - 2))
                    mu_hat1 = float(np.clip(blk_s1 / blk_n1, -abs(w1), abs(w1))) if blk_n1 > 0 else 0.0
                    mu_hat2 = float(np.clip(blk_s2 / blk_n2, -abs(w2), abs(w2))) if blk_n2 > 0 else 0.0
                    b1, b2 = 2.0 * abs(w1), 2.0 * abs(w2)
                    c_max = max(b1 / dn1, b2 / dn2)
                    sig2_pred = (w1 * w1 * v_hat1) / dn1 + (w2 * w2 * v_hat2) / dn2
                    lams = np.minimum(0.75 / c_max, GRID_SCALES / max(sig2_pred, 1e-30))
                    k1 = rng.binomial(dn1, p1)
                    k2 = rng.binomial(dn2, p2)
                    mean1 = w1 * (2.0 * k1 - dn1) / dn1
                    mean2 = w2 * (2.0 * k2 - dn2) / dn2
                    q1 = k1 * (w1 - mu_hat1) ** 2 + (dn1 - k1) * (-w1 - mu_hat1) ** 2
                    q2 = k2 * (w2 - mu_hat2) ** 2 + (dn2 - k2) * (-w2 - mu_hat2) ** 2
                    y_t = mean1 + mean2
                    v_t = (psi_e(lams * (b1 / dn1)) / (b1 * b1)) * q1 + (psi_e(lams * (b2 / dn2)) / (b2 * b2)) * q2
                    sum_lam += lams
                    sum_lam_y += lams * y_t
                    sum_v += v_t
                    blk_n1 += dn1
                    blk_n2 += dn2
                    blk_s1 += mean1 * dn1
                    blk_s2 += mean2 * dn2
                    centers = sum_lam_y / sum_lam
                    rads = (log_term + sum_v) / sum_lam
                    iv_lo = float(np.max(centers - rads))
                    iv_hi = float(np.min(centers + rads))
                    if not (iv_lo - 1e-12 <= mu_true <= iv_hi + 1e-12):
                        missed = True
                        break
                if missed:
                    break
            if missed:
                misses += 1
        miss_rate = misses / n_trials
        results[name] = {"misses": misses, "n_trials": n_trials, "miss_rate": round(miss_rate, 5)}
        if miss_rate > delta:
            raise AssertionError(f"PrPl-EB coverage violated on {name}: {miss_rate:.4f} > {delta}")
    return results


def run_prpl_eb(
    selector: ReframeSelector,
    rng: np.random.Generator,
    method: str,
    *,
    rho: float = 0.0,
    delta: float = 0.05,
    leader_out: bool = False,
    split_mode: str = "convex",
    prune_dead: bool = True,
) -> dict:
    """Mirror ReframeSelector.run() with Waudby-Smith & Ramdas (2024) PrPl-EB confidence sequences."""
    started = time.perf_counter()
    counts = Counts(selector.n_contexts)
    prior_cov = selector.prior if method in ("FC_SE_CS", "FC_SE_PRIOR", "FC_SE_ALT_PRIOR", "FC_SE_FW_PRIOR") else None
    covariance = DesignCovariance(selector.library, counts, prior_cov)
    M = len(selector.candidates)
    truth_abs = np.abs(selector.truth)
    top = float(truth_abs[selector.candidates].max()) if M else 0.0
    maximizers = {i for i in selector.candidates if truth_abs[i] >= top - TIE_TOLERANCE}
    lo = {i: -float(selector.bound[i]) for i in selector.candidates}
    hi = {i: float(selector.bound[i]) for i in selector.candidates}
    survivors = list(selector.candidates)
    n_grid = len(GRID_SCALES)
    log_term = math.log(2.0 * M * n_grid / delta)

    # Per-candidate 24-scale stitched PrPl-EB supermartingale accumulators (persist across blocks & changing designs!)
    sum_lam = {i: np.zeros(n_grid, dtype=float) for i in selector.candidates}
    sum_lam_y = {i: np.zeros(n_grid, dtype=float) for i in selector.candidates}
    sum_v = {i: np.zeros(n_grid, dtype=float) for i in selector.candidates}
    sum_lam_rec = {i: np.zeros(n_grid, dtype=float) for i in selector.candidates}

    stats = {"plan_seconds": 0.0, "solve_seconds": 0.0, "sample_seconds": 0.0, "interval_seconds": 0.0}
    shots_total = 0
    r = 1
    block = 0
    block_failures = 0
    maximizer_eliminated = False
    fallback_designs = 0
    cap_hit = False
    status = None
    selected_index = None

    def halfwidth(i: int) -> float:
        return 0.5 * (hi[i] - lo[i])

    def certificate() -> int | None:
        if len(survivors) == 1:
            return survivors[0]
        if rho <= 0.0:
            return None
        mags = {i: magnitude_interval(lo[i], hi[i]) for i in survivors}
        best = max(survivors, key=lambda i: (mags[i][0], -i))
        ceiling = max(mags[i][1] for i in survivors if not (leader_out and i == best))
        return best if mags[best][0] >= (1.0 - rho) * ceiling else None

    decided = certificate()
    while decided is None:
        requested = [i for i in survivors if halfwidth(i) > T_MULT * epsilon_round(r)]
        while not requested and r < MAX_ROUNDS:
            r += 1
            requested = [i for i in survivors if halfwidth(i) > T_MULT * epsilon_round(r)]
        if not requested:
            status = "unresolved"
            break
        epsilon = epsilon_round(r)
        threshold = T_MULT * epsilon
        designs, plan, _, choice = selector._plan(method, requested, epsilon, covariance, stats, split_mode=split_mode)
        fallback_designs += int(choice.startswith("fixed_"))
        block += 1
        used_ctx = {a for fragments in designs.values() for a, _, _ in fragments}
        active = np.array(sorted(set(np.flatnonzero(plan > 1e-9).tolist()) | used_ctx), dtype=np.int64)
        q = np.zeros(selector.n_contexts, dtype=np.int64)
        k = 0
        while True:
            q[:] = 0
            q[active] = np.maximum(selector.floor, np.ceil(plan[active] / 2.0 ** k - 1e-9)).astype(np.int64)
            if q.sum() < max(FIRST_CHECK, 2 * selector.floor * int(active.size)) or (q[active] == selector.floor).all():
                break
            k += 1
        residuals = {i: selector._residual(i, designs[i]) for i in requested}
        by_context = selector._by_context(designs)
        active_set = set(active.tolist())
        cached_live_count = len(requested)
        live_by_context = by_context

        # Deterministic range B[(i,a)] = 2 ||x||_1 strictly BEFORE any draws in this block.
        b_frag: dict[tuple[int, int], float] = {}
        for a, entries in by_context.items():
            for i, p_ids, coeffs in entries:
                b_frag[(i, a)] = float(2.0 * np.abs(coeffs).sum())

        ell = 0
        stop_block = False
        while not stop_block:
            ell += 1
            add = q if ell == 1 else q * (2 ** (ell - 2))
            if prune_dead:
                surv_set = set(survivors)
                eval_req = [i for i in requested if i in surv_set]
                if len(eval_req) != cached_live_count:
                    live_by_context = selector._by_context({i: designs[i] for i in eval_req})
                    cached_live_count = len(eval_req)
                sample_ctx = np.array(sorted(a for a in live_by_context if a in active_set), dtype=np.int64)
            else:
                eval_req = requested
                live_by_context = by_context
                sample_ctx = active
            increment = int(add[sample_ctx].sum())
            if shots_total + increment > selector.cap:
                status = "unresolved"
                cap_hit = True
                break

            # Predictable pre-batch fragment means mu_hat and variances s2_pred from PRIOR counts (strictly F_{t-1}-measurable!)
            pre_moments = fragment_moments(counts, selector.library, live_by_context)
            lam_of: dict[int, float] = {}
            mu_hat_of: dict[tuple[int, int], float] = {}
            for i in eval_req:
                c_max = 0.0
                sig2_pred = 0.0
                for a, p_ids, coeffs in designs[i]:
                    dn = int(add[a])
                    b_ia = b_frag[(i, a)]
                    if b_ia <= 0.0:
                        continue
                    c_max = max(c_max, b_ia / dn)
                    pm = pre_moments.get((i, a))
                    if pm is not None and pm[0] >= 2:
                        n_prev, mean_prev, s2_prev, l1_prev = pm
                        mu_hat_of[(i, a)] = float(np.clip(mean_prev, -l1_prev, l1_prev))
                        # Shrunk predictable variance: avoids 0-variance trap on small n_prev
                        v_use = (n_prev * s2_prev + 0.05 * l1_prev * l1_prev) / (n_prev + 1.0)
                    else:
                        mu_hat_of[(i, a)] = 0.0
                        # Strictly data-only Popoviciu variance at ell=1 for ALL methods (prior_cov NEVER enters CIs)
                        v_use = max(1e-12, 0.25 * b_ia * b_ia)
                    sig2_pred += max(1e-12, v_use) / dn
                if c_max <= 0.0:
                    continue
                lam_of[i] = np.minimum(0.75 / c_max, GRID_SCALES / max(sig2_pred, 1e-30))

            clock = time.perf_counter()
            inc_blk = Counts(selector.n_contexts)
            if sample_ctx.size:
                draws = rng.multinomial(add[sample_ctx], selector.dist[sample_ctx])
                counts.add(sample_ctx, draws)
                inc_blk.add(sample_ctx, draws)
            shots_total += increment
            stats["sample_seconds"] += time.perf_counter() - clock

            clock = time.perf_counter()
            inc_moments = fragment_moments(inc_blk, selector.library, live_by_context)
            for i in eval_req:
                lams = lam_of.get(i)
                if lams is None:
                    continue
                y_t = 0.0
                v_t = np.zeros(n_grid, dtype=float)
                for a, _, _ in designs[i]:
                    dn_ia, mean_ia, var_ia, l1_ia = inc_moments[(i, a)]
                    b_ia = 2.0 * l1_ia
                    y_t += mean_ia
                    if b_ia > 0.0:
                        mu_hat = mu_hat_of.get((i, a), 0.0)
                        ss_within = max(0.0, (dn_ia - 1) * var_ia) if dn_ia >= 2 else 0.0
                        q_ia = ss_within + dn_ia * (mean_ia - mu_hat) ** 2
                        u = lams * (b_ia / dn_ia)
                        v_t += (psi_e(u) / (b_ia * b_ia)) * q_ia

                sum_lam[i] += lams
                sum_lam_y[i] += lams * y_t
                sum_v[i] += v_t
                sum_lam_rec[i] += lams * residuals[i]

                centers = sum_lam_y[i] / sum_lam[i]
                rads = (log_term + sum_v[i] + sum_lam_rec[i]) / sum_lam[i]
                iv_lo = float(np.max(centers - rads))
                iv_hi = float(np.min(centers + rads))
                if not (iv_lo - CONFLICT_TOLERANCE <= selector.truth[i] <= iv_hi + CONFLICT_TOLERANCE):
                    block_failures += 1
                lo[i], hi[i] = max(lo[i], iv_lo), min(hi[i], iv_hi)

            stats["interval_seconds"] += time.perf_counter() - clock
            if any(lo[i] > hi[i] + CONFLICT_TOLERANCE for i in survivors):
                status = "interval_conflict"
                break
            mags = {i: magnitude_interval(lo[i], hi[i]) for i in survivors}
            best_lower = max(mags[i][0] for i in survivors)
            survivors = [i for i in survivors if mags[i][1] >= best_lower]
            if maximizers and not (maximizers & set(survivors)):
                maximizer_eliminated = True
            decided = certificate()
            if decided is not None:
                stop_block = True
                break
            live = [i for i in requested if i in set(survivors)]
            if all(halfwidth(i) <= threshold for i in live):
                r += 1
                stop_block = True
        if status in ("unresolved", "interval_conflict"):
            break
        if decided is None and r > MAX_ROUNDS:
            status = "unresolved"
            break

    if status is None and decided is not None:
        status = "certified"
        selected_index = int(decided)
    else:
        midpoints = {i: abs(0.5 * (lo[i] + hi[i])) for i in survivors}
        selected_index = int(max(midpoints, key=midpoints.get)) if midpoints else None
    rho_good = bool(selected_index is not None and truth_abs[selected_index] >= (1.0 - rho) * top - TIE_TOLERANCE)
    return {
        "status": status,
        "selected_index": selected_index,
        "rho_good": rho_good,
        "selection_shots": int(shots_total),
        "n_blocks": block,
        "rounds_reached": r,
        "block_failures": block_failures,
        "maximizer_eliminated": maximizer_eliminated,
        "fallback_designs": fallback_designs,
        "cap_hit": cap_hit,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "solve_seconds": round(stats["solve_seconds"], 3),
    }


def compute_asymptotic_bounds(selector: ReframeSelector, rho: float = 0.0, delta: float = 0.05) -> dict:
    """Compute closed-form exact-covariance asymptotic benchmarks on the shared FC library:
    (1) Marginal Gaussian Neyman allocation at half-width Delta_i / 2 (z_{delta/(2M)}),
        for fixed x^0 (SG-SE) and exact-covariance convex splitting (SG-SE-CS).
    (2) Pairwise Garivier-Kaufmann (2016) lower bound (KL(delta, 1-delta) ~ log(1/(2.4*delta)))
        using true pairwise contrast variances Var(D_{i*} - s_i D_i) on fixed x^0.
    """
    M = len(selector.candidates)
    truth = selector.truth
    truth_abs = np.abs(truth)
    cands = list(selector.candidates)
    star = max(cands, key=lambda i: (truth_abs[i], -i))
    g_star = float(truth_abs[star])
    s_star = 1.0 if truth[star] >= 0.0 else -1.0
    z_marg = float(norm.ppf(1.0 - delta / (2.0 * M)))
    kl_gk = math.log(1.0 / (2.4 * delta))

    # Effective separation margin per suboptimal arm i != star
    # For rho = 0: Delta_i = |g_*| - |g_i|; runner-up gap sets leader's target too.
    gaps = {}
    for i in cands:
        if i == star:
            continue
        gap = g_star - float(truth_abs[i])
        if rho > 0.0:
            # Leader-out sufficient separation: rho*|g_*| + (1-rho)*gap
            eff_gap = rho * g_star + (1.0 - rho) * gap
        else:
            eff_gap = gap
        if eff_gap > TIE_TOLERANCE:
            gaps[i] = eff_gap
    min_gap = min(gaps.values())

    # Exact true covariances from oracle
    oracle = selector.truth_moments
    if oracle is None:
        raise RuntimeError("compute_asymptotic_bounds requires need_oracle=True")

    def exact_cov_reg(a: int, paulis: np.ndarray) -> np.ndarray:
        sig = oracle.covariance(a, paulis)
        return 0.5 * (sig + sig.T) + 1e-6 * np.eye(len(paulis))

    # (A) Marginal Gaussian on fixed x^0 (SG-SE), matched to Proposition 3 leader-out at rho >= 0:
    # Var(g_i) <= (eff_gap / ((2 - rho) * z_marg))^2
    n_ctx = selector.n_contexts
    scaled_rows_se = []
    for i in cands:
        eff_gap = min_gap if i == star else gaps.get(i, min_gap)
        mult = (2.0 - rho) * z_marg / eff_gap
        row = np.zeros(n_ctx, dtype=float)
        for a, p_ids, coeffs in selector.x0[i]:
            v = max(0.0, float(coeffs @ exact_cov_reg(a, p_ids) @ coeffs))
            row[a] = math.sqrt(v) * mult
        scaled_rows_se.append(row)
    mat_se = np.vstack(scaled_rows_se)
    n_gauss_se = float(allocate(mat_se, epsilon=1.0).sum())

    # (B) Pairwise GK lower bound on fixed x^0:
    # Contrast C_i = s_* D_* - (1 - rho) s_i D_i has mean eff_gap = |g_*| - (1 - rho)|g_i|;
    # GK lower bound requires sum_a Var(C_{i,a}) / n_a <= eff_gap^2 / (2 * KL(delta, 1-delta))
    scaled_rows_gk = []
    x0_star = {a: dict(zip(p_ids.tolist(), coeffs.tolist())) for a, p_ids, coeffs in selector.x0[star]}
    for i, eff_gap in gaps.items():
        s_i = 1.0 if truth[i] >= 0.0 else -1.0
        mult = math.sqrt(2.0 * kl_gk) / eff_gap
        x0_i = {a: dict(zip(p_ids.tolist(), coeffs.tolist())) for a, p_ids, coeffs in selector.x0[i]}
        row = np.zeros(n_ctx, dtype=float)
        for a in set(x0_star) | set(x0_i):
            d_s = x0_star.get(a, {})
            d_i = x0_i.get(a, {})
            p_union = sorted(set(d_s) | set(d_i))
            c_vec = np.array(
                [s_star * d_s.get(p, 0.0) - (1.0 - rho) * s_i * d_i.get(p, 0.0) for p in p_union],
                dtype=float,
            )
            p_arr = np.array(p_union, dtype=np.int64)
            v = max(0.0, float(c_vec @ exact_cov_reg(a, p_arr) @ c_vec))
            row[a] = math.sqrt(v) * mult
        scaled_rows_gk.append(row)
    mat_gk = np.vstack(scaled_rows_gk)
    n_gk_se = float(allocate(mat_gk, epsilon=1.0).sum())

    # (C) Marginal Gaussian on exact-cov convex splitting (SG-SE-CS) over the IDENTICAL full M-arm set:
    tight = list(cands)
    scaled_probs = []
    for i in tight:
        c, p_arr, orig_t = selector.split_coords[i]
        eff_gap = min_gap if i == star else gaps.get(i, min_gap)
        mult = (2.0 - rho) * z_marg / eff_gap
        scaled_t = {pid: float(val) * mult for pid, val in orig_t.items()}
        scaled_probs.append(FragmentProblem(i, c, p_arr, scaled_t, selector.library.home, exact_cov_reg))
    ds = DesignSet(scaled_probs, n_ctx)
    sol_cs = ds.solve(list(range(len(scaled_probs))), epsilon=1.0, split_mode="convex")
    n_gauss_cs = float(sol_cs.shots.sum())

    return {
        "n_candidates": M,
        "min_gap": round(min_gap, 6),
        "n_gauss_se": round(n_gauss_se, 1),
        "n_gauss_cs": round(n_gauss_cs, 1),
        "gauss_ratio_se_over_cs": round(n_gauss_se / max(1.0, n_gauss_cs), 3),
        "n_gk_pairwise_x0": round(n_gk_se, 1),
    }


_CACHE: dict[str, ReframeSelector] = {}


def _worker_cell(state_id: str, setting_id: str, method: str, wrapper: str, start: int, count: int) -> dict:
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    if state_id not in _CACHE:
        _CACHE.clear()
        case = reframe_run.case_of(state_id, protocol)
        sel, _, _ = reframe_run.build(case, 1e10, grouping="fc_linf", need_prior=False, need_oracle=False)
        _CACHE[state_id] = sel
    sel = _CACHE[state_id]
    rho = reframe_run.SETTINGS[setting_id]
    tasks = reframe_run.task_list(
        protocol, "x", state_id, method, count, start,
        setting_id=setting_id, restart_ratio=0.0, batch_fix=True, split_mode="convex", prune_dead=True,
    )
    recs = []
    for t in tasks:
        rng = np.random.default_rng(t["seed"])
        lo_flag = rho > 0.0
        if wrapper == "eb":
            r = sel.run(rng, method, rho=rho, delta=0.05, restart_ratio=0.0, batch_fix=True, leader_out=lo_flag, split_mode="convex", prune_dead=True)
        elif wrapper == "prpl_eb":
            r = run_prpl_eb(sel, rng, method, rho=rho, delta=0.05, leader_out=lo_flag, split_mode="convex", prune_dead=True)
        else:
            raise ValueError(f"Unknown wrapper {wrapper}")
        recs.append(r)
    return {
        "key": f"{state_id}__{setting_id}__{method}__{wrapper}__{start}_{count}",
        "state_id": state_id,
        "setting_id": setting_id,
        "method": method,
        "wrapper": wrapper,
        "start": start,
        "count": count,
        "shots": [int(r["selection_shots"]) for r in recs],
        "mean_shots": float(np.mean([r["selection_shots"] for r in recs])),
        "cert": sum(int(r["status"] == "certified") for r in recs),
        "wrong": sum(int(r["status"] == "certified" and not r["rho_good"]) for r in recs),
        "block_failures": sum(int(r["block_failures"]) for r in recs),
        "wall_mean_s": float(np.mean([r["wall_seconds"] for r in recs])),
        "solve_mean_s": float(np.mean([r["solve_seconds"] for r in recs])),
    }


def _atomic_save_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", default=["H4_a1_ADAPT5", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_str_ADAPT8"])
    ap.add_argument("--settings", nargs="+", default=["strict", "rho010"])
    ap.add_argument("--methods", nargs="+", default=["FC_SE", "FC_SE_ALT", "FC_SE_CS_DATA"])
    ap.add_argument("--wrappers", nargs="+", default=["eb", "prpl_eb"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "reframe_pd" / "pilot_c_betting_gk.json")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        t0 = time.perf_counter()
        print("=== 1. Synthetic worst-case PrPl-EB coverage check (5,000 trials x 4 regimes) ===", flush=True)
        cov = synthetic_prpl_coverage_check(n_trials=5000, delta=0.05)
        for k, v in cov.items():
            print(f"  {k:18s}: misses={v['misses']}/{v['n_trials']} ({v['miss_rate']:.4f} <= 0.05)", flush=True)
        print("=== 2. H4_a1_ADAPT5 EB vs PrPl-EB + GK/Gaussian lower bounds ===", flush=True)
        protocol = json.loads(reframe_run.PROTOCOL.read_text())
        sel, _, _ = reframe_run.build(reframe_run.case_of("H4_a1_ADAPT5", protocol), 1e10, grouping="fc_linf", need_oracle=True)
        lb = compute_asymptotic_bounds(sel, rho=0.0, delta=0.05)
        print("  Asymptotic bounds:", lb, flush=True)
        r_eb = sel.run(np.random.default_rng(42), "FC_SE", rho=0.0, delta=0.05, restart_ratio=0.0, batch_fix=True, split_mode="convex", prune_dead=True)
        r_pr = run_prpl_eb(sel, np.random.default_rng(42), "FC_SE", rho=0.0, delta=0.05, split_mode="convex", prune_dead=True)
        assert r_pr["status"] == "certified" and r_pr["rho_good"]
        print(f"  H4_a1_ADAPT5 FC_SE: EB={r_eb['selection_shots']:,} vs PrPl-EB={r_pr['selection_shots']:,} "
              f"(tightening={r_eb['selection_shots']/r_pr['selection_shots']:.2f}x, vs GK={r_eb['selection_shots']/lb['n_gk_pairwise_x0']:.1f}x)", flush=True)
        print(f"=== SMOKE PASSED in {time.perf_counter() - t0:.2f}s ===", flush=True)
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.out.read_text()) if args.out.exists() else {"coverage": None, "asymptotic": {}, "chunks": {}}
    if data["coverage"] is None:
        data["coverage"] = synthetic_prpl_coverage_check(n_trials=5000, delta=0.05)

    # Part 2: Closed-form exact-covariance asymptotic bounds
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    for st in args.states:
        need = [sid for sid in args.settings if f"{st}__{sid}" not in data["asymptotic"]]
        if not need:
            continue
        t0 = time.perf_counter()
        sel, _, _ = reframe_run.build(reframe_run.case_of(st, protocol), 1e10, grouping="fc_linf", need_oracle=True)
        for sid in need:
            rho = reframe_run.SETTINGS[sid]
            res = compute_asymptotic_bounds(sel, rho=rho, delta=0.05)
            data["asymptotic"][f"{st}__{sid}"] = res
            print(f"[asymptotic] {st:18s} {sid:6s}: Gauss_SE={res['n_gauss_se']:.2e} Gauss_CS={res['n_gauss_cs']:.2e} "
                  f"ratio={res['gauss_ratio_se_over_cs']:.2f}x GK={res['n_gk_pairwise_x0']:.2e} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del sel
        _atomic_save_json(args.out, data)

    # Part 1: Paired EB vs PrPl-EB trials (resumable chunks)
    jobs = []
    for st in args.states:
        for sid in args.settings:
            for m in args.methods:
                for w in args.wrappers:
                    for s0 in range(0, args.trials, args.chunk):
                        cnt = min(args.chunk, args.trials - s0)
                        key = f"{st}__{sid}__{m}__{w}__{s0}_{cnt}"
                        if key not in data["chunks"]:
                            jobs.append((st, sid, m, w, s0, cnt))
    print(f"[pilot_c] submitting {len(jobs)} resumable chunks across {args.workers} workers", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_worker_cell, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            data["chunks"][rec["key"]] = rec
            _atomic_save_json(args.out, data)
            print(f"[pilot_c {k}/{len(futs)}] {rec['key']:54s} mean={rec['mean_shots']:.3e} cert={rec['cert']}/{rec['count']} wrong={rec['wrong']} fail={rec['block_failures']} wall={rec['wall_mean_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
