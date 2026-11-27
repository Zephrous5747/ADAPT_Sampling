#!/usr/bin/env python3
"""JCTC Round 2 referee-revision experiments on Trillium (1 node, 192 cores, 755 GB RAM).

Covers:
  Task 1 (Major 1a): History-vs-block stopping attribution + Freedman anytime quadrature history bound
  Task 2 (Major 1b): LiH 1.6 HF floor-8 diagnosis + convex-combination (0 <= x/a <= 1) & smooth L1-penalized splitting
  Task 3 (Major 2a): Single-core wall-time & peak-RAM breakdown (sampling / cov / design / intervals / prior) across all 5 systems
  Task 4 (Major 2c): Deferred-CS mitigation (SG-SE until |S| <= 15 or round >= 2)
  Task 5 (Minor 1) : Rigorous Fenchel duality-gap optimality certificate up to 16-qubit CAS(8e,8o) (360 arms, 5,408 contexts)
  Task 6 (Minor 3) : IG-SE decreasing-weight vs. Crawford coefficient-magnitude sorted insertion

Usage:
  python scripts/jctc_r2_experiments.py --smoke                       # fast local 5-second sanity check
  python scripts/jctc_r2_experiments.py --out runs/reframe_pd/aux_r2  # full Trillium run (path read by sync_pd_to_reports.py)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402
import reframe_run  # noqa: E402
from allocation import allocate  # noqa: E402
from design import DesignSet, FragmentProblem, _Stack  # noqa: E402
from reframe import (  # noqa: E402
    CONFLICT_TOLERANCE,
    FIRST_CHECK,
    FLOOR,
    MAX_ROUNDS,
    ORACLE_METHODS,
    PRIOR_METHODS,
    T_MULT,
    TIE_TOLERANCE,
    Counts,
    DesignCovariance,
    ReframeSelector,
    bernstein_interval,
    epsilon_round,
    fragment_moments,
    history_fragment,
    magnitude_interval,
    rounded_total,
)
from sampler import OracleMoments, pauli_covariance  # noqa: E402

OUT_DIR = Path(os.environ.get("JCTC_R2_OUT_DIR", str(ROOT / "runs" / "jctc_r2_experiments")))
DEFAULT_GROUPING = os.environ.get("JCTC_R2_GROUPING", "fc")
DEFAULT_SPLIT_MODE = os.environ.get("JCTC_R2_SPLIT_MODE", "unconstrained")
DEFAULT_PRUNE_DEAD = os.environ.get("JCTC_R2_PRUNE_DEAD", "0").lower() in ("1", "true", "yes")


def _save_json(name: str, payload) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, default=str))


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ==============================================================================
# Helper: Freedman anytime quadrature history bound + attribution + deferred CS
#         + convex-combination / L1-penalized splitting + fine timing breakdown
# ==============================================================================

class ConvexSoftmaxStack:
    """Convex-combination splitting: x_{i,a,j} = a_{i,j} * softmax_a(z_{i,a,j}), conserving ||x_i||_1 == ||a_i||_1."""

    def __init__(self, problems, arms, n_contexts: int):
        self.problems = [problems[i] for i in arms]
        self.n_contexts = n_contexts
        self.B = sp.block_diag([p._block_matrix for p in self.problems], format="csr")
        frag_starts, frag_ctx, frag_arm, coord_arm, coord_ctx = [], [], [], [], []
        self.offsets_x = [0]
        g_coords, g_starts, g_targets = [], [], []
        z0_list = []
        off = 0
        for a, p in enumerate(self.problems):
            frag_starts.append(p.ctx_ptr[:-1] + off)
            frag_ctx.append(p.ctx_ids)
            frag_arm.append(np.full(p.ctx_ids.size, a))
            coord_arm.append(np.full(p.n_coordinates, a))
            coord_ctx.append(p.ctx_ids[p.coord_block])
            for idx_p, (coords, tgt) in enumerate(zip(p.pauli_coords, p.pauli_target)):
                g_starts.append(len(g_coords))
                g_coords.extend((coords + off).tolist())
                g_targets.append(float(tgt))
                ref_c = int(p.reference[idx_p])
                # Initialize near x^0 (reference logit = 2.0, others = 0.0) so we never start worse than x^0
                for c in coords.tolist():
                    z0_list.append(2.0 if c == ref_c else 0.0)
            off += p.n_coordinates
            self.offsets_x.append(off)
        self.n_x = off
        self.z0 = np.array(z0_list, dtype=float)
        self.frag_starts = np.concatenate(frag_starts)
        self.frag_ctx = np.concatenate(frag_ctx)
        self.frag_arm = np.concatenate(frag_arm)
        self.coord_arm = np.concatenate(coord_arm)
        self.coord_ctx = np.concatenate(coord_ctx)
        self.g_coords = np.array(g_coords, dtype=np.int64)
        self.g_starts = np.array(g_starts, dtype=np.int64)
        self.g_lens = np.diff(np.append(self.g_starts, len(g_coords)))
        self.g_of_pos = np.repeat(np.arange(len(g_starts)), self.g_lens)
        self.g_targets = np.array(g_targets, dtype=float)
        self.pos_targets = self.g_targets[self.g_of_pos]
        self.inv_perm = np.argsort(self.g_coords)

    def x_and_w(self, z: np.ndarray):
        z_max = np.maximum.reduceat(z, self.g_starts)
        ez = np.exp(z - z_max[self.g_of_pos])
        denom = np.add.reduceat(ez, self.g_starts)
        w = ez / denom[self.g_of_pos]
        x_g = self.pos_targets * w
        x = x_g[self.inv_perm]
        return x, w, x_g

    def solve(self, eps: float, max_outer: int = 35, inner_iter: int = 150, dual_steps: int = 20):
        target = eps ** 2
        z = self.z0.copy()
        x, _, _ = self.x_and_w(z)
        q = np.maximum(np.add.reduceat(x * (self.B @ x), self.frag_starts), 0.0)
        per_arm = np.bincount(self.frag_arm, weights=np.sqrt(q), minlength=len(self.problems))
        lam = np.maximum(per_arm ** 2, 1e-300) / (target ** 2) / len(self.problems)

        def dual_step(q_, lam_):
            load = np.bincount(self.frag_ctx, weights=lam_[self.frag_arm] * q_, minlength=self.n_contexts)
            sh = np.sqrt(load)
            with np.errstate(divide="ignore", invalid="ignore"):
                rat = np.where(sh[self.frag_ctx] > 0, q_ / sh[self.frag_ctx], 0.0)
            var = np.bincount(self.frag_arm, weights=rat, minlength=len(self.problems))
            return np.clip(lam_ * np.sqrt(np.where(var > 0, var / target, 1.0)), 1e-300, 1e300)

        for _ in range(60):
            lam = dual_step(q, lam)

        def exact_alloc(xv):
            for a, p in enumerate(self.problems):
                p.x = xv[self.offsets_x[a] : self.offsets_x[a + 1]].copy()
            sigs = np.zeros((len(self.problems), self.n_contexts))
            for a, p in enumerate(self.problems):
                sigs[a, p.ctx_ids] = np.sqrt(np.maximum(p.context_second_moments(), 0.0))
            sh = allocate(sigs, eps)
            return float(sh.sum()), sh

        best_tot, best_sh = exact_alloc(x)
        best_z = z.copy()
        stall = 0
        for outer in range(1, max_outer + 1):
            rdelta = max(1e-7, 0.3 * (0.3 ** (outer - 1)))
            load0 = np.bincount(self.frag_ctx, weights=lam[self.frag_arm] * q, minlength=self.n_contexts)
            scale_q = float(load0[load0 > 0].mean()) if (load0 > 0).any() else 1.0
            dsq = (rdelta ** 2) * scale_q
            weights = lam[self.coord_arm]
            ref = None

            def obj(zv):
                nonlocal ref
                xv, wv, xgv = self.x_and_w(zv)
                Bx = self.B @ xv
                qv = np.maximum(np.add.reduceat(xv * Bx, self.frag_starts), 0.0)
                Q = np.bincount(self.frag_ctx, weights=lam[self.frag_arm] * qv, minlength=self.n_contexts) + dsq
                rt = np.sqrt(Q)
                val = float(2.0 * rt.sum())
                gx = 2.0 * weights * Bx / rt[self.coord_ctx]
                gx_g = gx[self.g_coords]
                x_gx = xgv * gx_g
                g_dot = np.add.reduceat(x_gx, self.g_starts)
                gz = x_gx - wv * g_dot[self.g_of_pos]
                if ref is None:
                    ref = max(val, 1e-300)
                return val / ref, gz / ref

            res = scipy.optimize.minimize(
                obj, z, jac=True, method="L-BFGS-B",
                options={"maxiter": inner_iter, "maxcor": 10, "ftol": 1e-15, "gtol": 1e-12},
            )
            z = res.x
            x, _, _ = self.x_and_w(z)
            q = np.maximum(np.add.reduceat(x * (self.B @ x), self.frag_starts), 0.0)
            for _ in range(dual_steps):
                lam = dual_step(q, lam)
            tot, sh = exact_alloc(x)
            if tot < best_tot * (1 - 1e-7):
                best_tot, best_z, best_sh = tot, z.copy(), sh
                stall = 0
            elif rdelta <= 1e-7:
                stall += 1
                if stall >= 6:
                    break
        x, _, _ = self.x_and_w(best_z)
        for a, p in enumerate(self.problems):
            p.x = x[self.offsets_x[a] : self.offsets_x[a + 1]].copy()
        return best_sh, best_tot


def solve_l1_penalized(problems, arms, n_contexts: int, eps: float, gamma_rel: float, max_outer: int = 35, inner_iter: int = 150):
    """Unconstrained splitting with smooth L1 penalty gamma * sum sqrt(x^2 + eta^2) scaled to initial objective."""
    stack = _Stack(problems, arms, n_contexts)
    committed = np.zeros(n_contexts)
    target = eps ** 2

    def exact(y):
        stack.set_designs(y)
        sigs = np.zeros((len(arms), n_contexts))
        for row, i in enumerate(arms):
            p = problems[i]
            sigs[row, p.ctx_ids] = np.sqrt(np.maximum(p.context_second_moments(), 0.0))
        sh = allocate(sigs, eps)
        return float(sh.sum()), sh

    y = np.zeros(stack.n_vars)
    best_tot, best_sh = exact(y)
    best_y = y.copy()
    if stack.n_vars == 0:
        return best_sh, best_tot
    q = stack.fragment_moments(y)
    lam = stack.initial_multipliers(q, target)
    for _ in range(60):
        lam = stack.dual_step(q, lam, committed, target)

    l1_base = max(float(np.abs(stack.x_start).sum()), 1e-12)
    eta_sq = 1e-10
    stall = 0
    for outer in range(1, max_outer + 1):
        rdelta = max(1e-7, 0.3 * (0.3 ** (outer - 1)))
        load0 = stack._context_load(stack.fragment_moments(y), lam)
        scale_q = float(load0[load0 > 0].mean()) if (load0 > 0).any() else 1.0
        dsq = (rdelta ** 2) * scale_q
        base_val = max(float(2.0 * np.sqrt(load0 + dsq).sum()), 1e-300)
        pen_weight = gamma_rel * base_val / l1_base
        weights = lam[stack.coord_arm]
        ref = None

        def obj(v):
            nonlocal ref
            x = stack.designs(v)
            Bx = stack.B @ x
            qv = np.maximum(np.add.reduceat(x * Bx, stack.frag_starts), 0.0)
            Q = stack._context_load(qv, lam) + dsq
            rt = np.sqrt(Q)
            l1_sm = np.sqrt(x * x + eta_sq)
            val = float(2.0 * rt.sum() + pen_weight * l1_sm.sum())
            grad_x = 2.0 * weights * Bx / rt[stack.coord_ctx] + pen_weight * (x / l1_sm)
            grad = stack.NT @ grad_x
            if ref is None:
                ref = max(val, 1e-300)
            return val / ref, grad / ref

        res = scipy.optimize.minimize(
            obj, y, jac=True, method="L-BFGS-B",
            options={"maxiter": inner_iter, "maxcor": 10, "ftol": 1e-15, "gtol": 1e-12},
        )
        y = res.x
        q = stack.fragment_moments(y)
        for _ in range(20):
            lam = stack.dual_step(q, lam, committed, target)
        tot, sh = exact(y)
        if tot < best_tot * (1 - 1e-7):
            best_tot, best_sh, best_y = tot, sh, y.copy()
            stall = 0
        elif rdelta <= 1e-7:
            stall += 1
            if stall >= 6:
                break
    stack.set_designs(best_y)
    return best_sh, best_tot


def run_extended(
    selector: ReframeSelector,
    rng: np.random.Generator,
    method: str,
    rho: float,
    delta: float,
    *,
    floor: int = FLOOR,
    history_mode: str = "linear",  # "linear", "block_only", "quad_x0", "quad_own"
    split_mode: str | None = None,  # None -> DEFAULT_SPLIT_MODE; "unconstrained", "convex", "l1_0.05"
    defer_mode: str = "none",  # "none", "s15", "round2"
    leader_out: bool = False,
    log_attribution: bool = False,
    profile_timing: bool = False,
    prune_dead: bool | None = None,
) -> dict:
    """Extended ReframeSelector runner supporting quadrature history, convex/L1 splitting, deferred CS, attribution, and fine timing."""
    if split_mode is None:
        split_mode = DEFAULT_SPLIT_MODE
    if prune_dead is None:
        prune_dead = DEFAULT_PRUNE_DEAD
    selector.floor = int(floor)
    started = time.perf_counter()
    full = method == "FC_FULL"
    sparse_prior = selector.prior if method in PRIOR_METHODS else None
    counts = Counts(selector.n_contexts)
    if method in ORACLE_METHODS:
        covariance = DesignCovariance(selector.library, counts, selector.truth_moments, exact=True)
    else:
        covariance = DesignCovariance(selector.library, counts, sparse_prior)

    M = len(selector.candidates)
    A = selector.n_contexts
    truth_abs = np.abs(selector.truth)
    top = float(truth_abs[selector.candidates].max()) if M else 0.0
    maximizers = {i for i in selector.candidates if truth_abs[i] >= top - TIE_TOLERANCE}
    lo = {i: -float(selector.bound[i]) for i in selector.candidates}
    hi = {i: float(selector.bound[i]) for i in selector.candidates}
    # Track block-only intervals in parallel if log_attribution is requested
    lo_blk = dict(lo) if log_attribution else None
    hi_blk = dict(hi) if log_attribution else None
    survivors = list(selector.candidates)

    # Precompute x^0 context sets and B^0_{i,a} for quadrature martingale history
    x0_ctx_set = {i: {a for a, _, _ in selector.x0[i]} for i in selector.candidates}
    x0_b_map = {i: {a: 2.0 * float(np.abs(x).sum()) for a, _, x in selector.x0[i]} for i in selector.candidates}
    # Quadrature martingale accumulators per candidate i:
    #   quad_w_sum[i] = sum_k W_{ik}
    #   quad_wg_sum[i] = sum_k W_{ik} g_hat_{ik}
    #   quad_var_coeff[i][a] = sum_k W_{ik}^2 / dn_{a,k}  (for quad_x0)
    #   own_block_var[i] = list of dicts per block: {a: (coeff_sum, vbar_best)}  (for quad_own)
    quad_w_sum = {i: 0.0 for i in selector.candidates}
    quad_wg_sum = {i: 0.0 for i in selector.candidates}
    quad_w_res_sum = {i: 0.0 for i in selector.candidates}
    quad_var_coeff = {i: {} for i in selector.candidates}
    own_block_records = {i: [] for i in selector.candidates}

    record = {
        "status": None, "selected_index": None, "block_shots": [], "blocks": [],
        "block_failures": 0, "history_failures": 0, "maximizer_eliminated": False,
        "checkpoints": 0, "rounds_reached": 1, "history_mode": history_mode,
        "split_mode": split_mode, "defer_mode": defer_mode, "floor": floor,
        "hist_tightened_ckpts": 0, "hist_drove_stop": False, "hist_drove_elims": 0,
    }
    stats = {
        "plan_seconds": 0.0, "cov_seconds": 0.0, "solve_seconds": 0.0,
        "sample_seconds": 0.0, "interval_seconds": 0.0,
    }

    history_by_context = None
    shots_total = 0
    r = 1
    block = 0

    def halfwidth(i):
        return 0.5 * (hi[i] - lo[i])

    def check_cert(lo_d, hi_d, surv):
        if len(surv) == 1:
            return surv[0]
        mags = {i: magnitude_interval(lo_d[i], hi_d[i]) for i in surv}
        best = max(surv, key=lambda i: (mags[i][0], -i))
        ceiling = max(mags[i][1] for i in surv if not (leader_out and i == best))
        return best if mags[best][0] >= (1.0 - rho) * ceiling and (rho > 0.0) else None

    def plan_block(requested, epsilon, round_num):
        if method in ("FC_SE_ALT", "FC_SE_ALT_PRIOR", "FC_SE_FW", "FC_SE_FW_PRIOR"):
            return selector._plan(method, requested, epsilon, covariance, stats, split_mode=split_mode)
        # Measure cov_seconds separately from fixed allocate and CS solve
        t0 = time.perf_counter()
        sigmas = np.zeros((len(requested), selector.n_contexts))
        t_cov_acc = 0.0
        for row, i in enumerate(requested):
            for a, p, x in selector.x0[i]:
                tc0 = time.perf_counter()
                C = covariance(a, p)
                t_cov_acc += time.perf_counter() - tc0
                sigmas[row, a] = math.sqrt(max(float(x @ C @ x), 0.0))
        t_alloc0 = time.perf_counter()
        fixed_plan = allocate(sigmas, epsilon)
        fixed_used = {a for i in requested for a, _, _ in selector.x0[i]}
        fixed_cost = rounded_total(fixed_plan, selector.floor, fixed_used)
        stats["cov_seconds"] += t_cov_acc
        stats["plan_seconds"] += (time.perf_counter() - t_alloc0)

        designs, plan, cost, choice = selector._fixed_designs(requested), fixed_plan, fixed_cost, "fixed"
        use_cs = method in ("FC_SE_CS", "FC_SE_CS_DATA", "FC_SE_CS_ORACLE")
        if use_cs:
            if defer_mode == "s15" and len(survivors) > 15:
                use_cs = False
            elif defer_mode == "round2" and round_num < 2:
                use_cs = False
        if use_cs:
            t_cs0 = time.perf_counter()
            problems = selector._split_problems()
            tc0 = time.perf_counter()
            for i in requested:
                p = problems[i]
                p.x = np.zeros(p.n_coordinates)
                p.x[p.reference] = p.pauli_target
                p.update_blocks(covariance)
            dt_cov = time.perf_counter() - tc0
            stats["cov_seconds"] += dt_cov

            ts0 = time.perf_counter()
            if split_mode in ("unconstrained", "convex"):
                sol = DesignSet(problems, selector.n_contexts).solve(
                    requested, epsilon, split_mode=split_mode, floor=selector.floor
                )
                sol_shots = sol.shots
            elif split_mode.startswith("l1_"):
                gamma_rel = float(split_mode.split("_")[1])
                sol_shots, _ = solve_l1_penalized(problems, requested, selector.n_contexts, epsilon, gamma_rel)
            else:
                raise ValueError(f"Unknown split_mode {split_mode}")
            stats["solve_seconds"] += time.perf_counter() - ts0

            candidate = {}
            valid = True
            for i in requested:
                p = problems[i]
                keep = p.x != 0.0
                ctx, pauli, x = p.coord_ctx[keep], p.coord_pauli[keep], p.x[keep]
                if p.constraint_residual() > 1e-9 * max(1.0, float(np.abs(p.pauli_target).max(initial=1.0))):
                    valid = False
                    break
                fragments = []
                for a in np.unique(ctx):
                    chosen = ctx == a
                    fragments.append((int(a), pauli[chosen].copy(), x[chosen].copy()))
                candidate[i] = fragments
            cand_used = {a for frags in candidate.values() for a, _, _ in frags}
            optimized_cost = rounded_total(sol_shots, selector.floor, cand_used)
            if valid and any(sol_shots[a] <= 0.0 for a in cand_used):
                valid = False
            if valid and optimized_cost < fixed_cost:
                designs, plan, cost, choice = candidate, sol_shots, optimized_cost, "optimized"
            elif not valid:
                choice = "fixed_invalid"
        return designs, plan, cost, choice

    decided = check_cert(lo, hi, survivors)
    block_delta_share = 1.0 if history_mode == "block_only" else 0.5

    while decided is None:
        requested = [i for i in survivors if halfwidth(i) > T_MULT * epsilon_round(r)]
        while not requested and r < MAX_ROUNDS:
            r += 1
            requested = [i for i in survivors if halfwidth(i) > T_MULT * epsilon_round(r)]
        if not requested:
            record["status"] = "unresolved"
            break
        record["rounds_reached"] = r
        epsilon = epsilon_round(r)
        threshold = T_MULT * epsilon
        designs, plan, cost, choice = plan_block(requested, epsilon, r)
        block += 1
        used_ctx = {a for frags in designs.values() for a, _, _ in frags}
        active = np.array(sorted(set(np.flatnonzero(plan > 1e-9).tolist()) | used_ctx), dtype=np.int64)
        active_set = set(active.tolist())
        q = np.zeros(selector.n_contexts, dtype=np.int64)
        k = 0
        while True:
            q[:] = 0
            q[active] = np.maximum(selector.floor, np.ceil(plan[active] / (2.0 ** k) - 1e-9)).astype(np.int64)
            if q.sum() < max(FIRST_CHECK, 2 * selector.floor * int(active.size)) or (q[active] == selector.floor).all():
                break
            k += 1
        residuals = {i: selector._residual(i, designs[i]) for i in requested}
        by_context = selector._by_context(designs)
        cached_live_count = len(requested)
        live_by_context = by_context
        blk = Counts(selector.n_contexts)
        block_total = 0
        record["blocks"].append({
            "round": r, "requested": len(requested), "survivors": len(survivors),
            "contexts": int(active.size), "plan_total": cost, "choice": choice,
            "base_total": int(q.sum()), "halvings": k,
        })
        ell = 0
        stop_block = False
        while not stop_block:
            ell += 1
            add = q if ell == 1 else q * (2 ** (ell - 2))
            if prune_dead and not full:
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
            sample_ctx_set = set(sample_ctx.tolist())
            increment = int(add[sample_ctx].sum())
            if shots_total + increment > selector.cap:
                record["status"] = "unresolved"
                record["cap_hit"] = True
                break
            t_s0 = time.perf_counter()
            if sample_ctx.size:
                draws = rng.multinomial(add[sample_ctx], selector.dist[sample_ctx])
                counts.add(sample_ctx, draws)
                blk.add(sample_ctx, draws)
            else:
                draws = np.empty((0, 0), dtype=np.int64)
            shots_total += increment
            block_total += increment
            stats["sample_seconds"] += time.perf_counter() - t_s0
            record["checkpoints"] += 1

            t_i0 = time.perf_counter()
            eta = (delta * block_delta_share) / (M * block * (block + 1) * ell * (ell + 1))
            moments = fragment_moments(blk, selector.library, live_by_context)
            block_vbar = {}  # (i, a) -> Maurer-Pontil vbar in current block
            for i in eval_req:
                items = [(a, moments[(i, a)]) for a, _, _ in designs[i]]
                h_i = len(items)
                log_h = math.log(2.0 * h_i / eta)
                for a, (n_a, _, s2_a, l1_a) in items:
                    B_a = 2.0 * l1_a
                    spread = math.sqrt(s2_a) + B_a * math.sqrt(2.0 * log_h / (n_a - 1.0))
                    block_vbar[(i, a)] = min(B_a * B_a / 4.0, spread * spread)
                interval = bernstein_interval(
                    [m[1][0] for m in items], [m[1][1] for m in items],
                    [m[1][2] for m in items], [m[1][3] for m in items],
                    eta, h_i, 0.0, residuals[i],
                )
                if not (interval[0] - CONFLICT_TOLERANCE <= selector.truth[i] <= interval[1] + CONFLICT_TOLERANCE):
                    record["block_failures"] += 1
                lo[i], hi[i] = max(lo[i], interval[0]), min(hi[i], interval[1])
                if log_attribution:
                    lo_blk[i], hi_blk[i] = max(lo_blk[i], interval[0]), min(hi_blk[i], interval[1])

            conflict = False
            if history_mode == "linear":
                if history_by_context is None:
                    history_by_context = selector._by_context({i: selector.x0[i] for i in survivors})
                hist_moments = fragment_moments(counts, selector.library, history_by_context)
                zeta_base = (delta * 0.5) / (M * A)
                accum_lo = {i: 0.0 for i in survivors}
                accum_hi = {i: 0.0 for i in survivors}
                measured_l1 = {i: 0.0 for i in survivors}
                for (i, a), (n, m, s2, l1) in hist_moments.items():
                    flo, fhi = history_fragment(n, m, s2, l1, zeta_base)
                    accum_lo[i] += flo
                    accum_hi[i] += fhi
                    measured_l1[i] += l1
                tightened_here = False
                for i in survivors:
                    unmeasured = float(selector.x0_l1_total[i]) - measured_l1[i]
                    hlo, hhi = accum_lo[i] - unmeasured, accum_hi[i] + unmeasured
                    if not (hlo - CONFLICT_TOLERANCE <= selector.truth[i] <= hhi + CONFLICT_TOLERANCE):
                        record["history_failures"] += 1
                    if log_attribution and (hlo > lo[i] + 1e-12 or hhi < hi[i] - 1e-12):
                        tightened_here = True
                    lo[i], hi[i] = max(lo[i], hlo), min(hi[i], hhi)
                    if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                        conflict = True
                        break
                if log_attribution and tightened_here:
                    record["hist_tightened_ckpts"] += 1

            elif history_mode == "quad_x0":
                inc_counts = Counts(selector.n_contexts)
                if sample_ctx.size:
                    inc_counts.add(sample_ctx, draws)
                if history_by_context is None:
                    history_by_context = selector._by_context({i: selector.x0[i] for i in survivors})
                inc_by_ctx = {a: frags for a, frags in history_by_context.items() if a in sample_ctx_set}
                inc_mom = fragment_moments(inc_counts, selector.library, inc_by_ctx)
                for i in survivors:
                    cset = x0_ctx_set[i]
                    if cset and cset.issubset(sample_ctx_set):
                        max_ratio = max(x0_b_map[i][a] / float(add[a]) for a in cset)
                        W_ik = 1.0 / max_ratio
                        g_ik = sum(inc_mom[(i, a)][1] for a in cset)
                        quad_w_sum[i] += W_ik
                        quad_wg_sum[i] += W_ik * g_ik
                        vc = quad_var_coeff[i]
                        w2 = W_ik * W_ik
                        for a in cset:
                            vc[a] = vc.get(a, 0.0) + w2 / float(add[a])
                hist_moments = fragment_moments(counts, selector.library, history_by_context)
                zeta_var_base = (delta * 0.25) / (M * A)
                for i in survivors:
                    W_tot = quad_w_sum[i]
                    if W_tot <= 0.0:
                        continue
                    V_bar = 0.0
                    for a, coeff_a in quad_var_coeff[i].items():
                        n_a, _, s2_a, l1_a = hist_moments[(i, a)]
                        B_a = 2.0 * l1_a
                        if n_a >= 2:
                            z_a = zeta_var_base / (n_a * (n_a - 1.0))
                            spread = math.sqrt(s2_a) + B_a * math.sqrt(2.0 * math.log(2.0 / z_a) / (n_a - 1.0))
                            v_bar_a = min(B_a * B_a / 4.0, spread * spread)
                        else:
                            v_bar_a = B_a * B_a / 4.0
                        V_bar += coeff_a * v_bar_a
                    m_lvl = max(0, int(math.ceil(math.log2(max(V_bar, 1e-30)))))
                    v_m = float(2 ** m_lvl)
                    eta_m = (delta * 0.25) / (M * (m_lvl + 1) * (m_lvl + 2))
                    t_m = math.log(2.0 / eta_m)
                    rad = (math.sqrt(2.0 * v_m * t_m) + (2.0 / 3.0) * t_m) / W_tot
                    est = quad_wg_sum[i] / W_tot
                    hlo, hhi = max(est - rad, -selector.bound[i]), min(est + rad, selector.bound[i])
                    if not (hlo - CONFLICT_TOLERANCE <= selector.truth[i] <= hhi + CONFLICT_TOLERANCE):
                        record["history_failures"] += 1
                    lo[i], hi[i] = max(lo[i], hlo), min(hi[i], hhi)
                    if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                        conflict = True
                        break

            elif history_mode == "quad_own":
                # Symmetric cross-block Freedman martingale using each method's OWN block designs x_{i,a,b}
                # Variance upper bounds reuse the already-budgeted block Maurer-Pontil event (delta/2);
                # Freedman peeling uses the remaining delta/2 budget!
                inc_counts = Counts(selector.n_contexts)
                if sample_ctx.size:
                    inc_counts.add(sample_ctx, draws)
                inc_mom = fragment_moments(inc_counts, selector.library, live_by_context)
                for i in eval_req:
                    frags = designs[i]
                    if ell == 1:
                        own_block_records[i].append({"coeff": {}, "vbar": {}})
                    brec = own_block_records[i][-1]
                    max_ratio = max(2.0 * float(np.abs(x).sum()) / float(add[a]) for a, _, x in frags)
                    W_ik = 1.0 / max_ratio
                    g_ik = sum(inc_mom[(i, a)][1] for a, _, _ in frags)
                    quad_w_sum[i] += W_ik
                    quad_wg_sum[i] += W_ik * g_ik
                    quad_w_res_sum[i] += W_ik * residuals.get(i, 0.0)
                    w2 = W_ik * W_ik
                    for a, _, _ in frags:
                        brec["coeff"][a] = brec["coeff"].get(a, 0.0) + w2 / float(add[a])
                        vb = block_vbar[(i, a)]
                        brec["vbar"][a] = min(brec["vbar"].get(a, vb), vb)
                for i in survivors:
                    W_tot = quad_w_sum[i]
                    if W_tot <= 0.0:
                        continue
                    V_bar = sum(
                        coeff_a * brec["vbar"][a]
                        for brec in own_block_records[i]
                        for a, coeff_a in brec["coeff"].items()
                    )
                    m_lvl = max(0, int(math.ceil(math.log2(max(V_bar, 1e-30)))))
                    v_m = float(2 ** m_lvl)
                    eta_m = (delta * 0.5) / (M * (m_lvl + 1) * (m_lvl + 2))
                    t_m = math.log(2.0 / eta_m)
                    rad = (math.sqrt(2.0 * v_m * t_m) + (2.0 / 3.0) * t_m) / W_tot + quad_w_res_sum[i] / W_tot
                    est = quad_wg_sum[i] / W_tot
                    hlo, hhi = max(est - rad, -selector.bound[i]), min(est + rad, selector.bound[i])
                    if not (hlo - CONFLICT_TOLERANCE <= selector.truth[i] <= hhi + CONFLICT_TOLERANCE):
                        record["history_failures"] += 1
                    lo[i], hi[i] = max(lo[i], hlo), min(hi[i], hhi)
                    if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                        conflict = True
                        break
            stats["interval_seconds"] += time.perf_counter() - t_i0

            if conflict:
                record["status"] = "interval_conflict"
                stop_block = True
                break
            for i in survivors:
                if lo[i] > hi[i]:
                    mid = 0.5 * (lo[i] + hi[i])
                    lo[i] = hi[i] = mid
            if not full:
                best_lower = max(magnitude_interval(lo[i], hi[i])[0] for i in survivors)
                kept = [i for i in survivors if magnitude_interval(lo[i], hi[i])[1] >= best_lower]
                if log_attribution and len(kept) < len(survivors):
                    best_lower_blk = max(magnitude_interval(lo_blk[i], hi_blk[i])[0] for i in survivors)
                    kept_blk = [i for i in survivors if magnitude_interval(lo_blk[i], hi_blk[i])[1] >= best_lower_blk]
                    if len(kept) < len(kept_blk):
                        record["hist_drove_elims"] += (len(kept_blk) - len(kept))
                if len(kept) < len(survivors):
                    gone = set(survivors) - set(kept)
                    if maximizers & gone:
                        record["maximizer_eliminated"] = True
                    survivors = kept
                    history_by_context = None
            decided = check_cert(lo, hi, survivors)
            if decided is not None:
                if log_attribution:
                    # Would block-only intervals alone have certified at this checkpoint?
                    best_lower_blk = max(magnitude_interval(lo_blk[i], hi_blk[i])[0] for i in selector.candidates)
                    surv_blk = [i for i in selector.candidates if magnitude_interval(lo_blk[i], hi_blk[i])[1] >= best_lower_blk]
                    if check_cert(lo_blk, hi_blk, surv_blk) is None:
                        record["hist_drove_stop"] = True
                stop_block = True
                break
            live = [i for i in requested if i in set(survivors)] if not full else requested
            if all(halfwidth(i) <= threshold for i in live):
                r += 1
                stop_block = True
        record["block_shots"].append(block_total)
        if record["status"] in ("unresolved", "interval_conflict"):
            break
        if decided is None and r > MAX_ROUNDS:
            record["status"] = "unresolved"
            break

    if record["status"] is None and decided is not None:
        record["status"] = "certified"
        record["selected_index"] = int(decided)
    elif record["status"] in ("unresolved", "interval_conflict"):
        midpoints = {i: abs(0.5 * (lo[i] + hi[i])) for i in survivors}
        record["selected_index"] = int(max(midpoints, key=midpoints.get)) if midpoints else None
    record["selection_shots"] = int(shots_total)
    chosen = record["selected_index"]
    record["rho_good"] = bool(chosen is not None and truth_abs[chosen] >= (1.0 - rho) * top - TIE_TOLERANCE)
    record["wall_seconds"] = round(time.perf_counter() - started, 3)
    record.update({k: round(v, 3) for k, v in stats.items()})
    record["n_blocks"] = len(record["blocks"])
    return record


# ==============================================================================
# Task 1a-0: Synthetic coverage verification of Freedman quadrature history bound
# ==============================================================================

def task_quad_coverage(n_trials: int = 5000) -> dict:
    """Verify empirical failure rate of Freedman quadrature history bound <= delta/2 across worst-case variances."""
    delta = 0.05
    M = 3
    A = 4
    rng = np.random.default_rng(20261121)
    out = {}
    for regime, p_vals in [("max_var", [0.5, 0.5, 0.5, 0.5]), ("near_zero_var", [0.99, 0.01, 0.99, 0.01])]:
        # 1 arm summing 4 fragments with weights [0.4, 0.3, 0.2, 0.1] over 12 incremental doubling batches (3 blocks x 4 ckpts)
        ws_frag = np.array([0.4, 0.3, 0.2, 0.1])
        Bs = 2.0 * np.abs(ws_frag)
        mus = np.array([2.0 * p - 1.0 for p in p_vals])
        truth_g = float(np.dot(ws_frag, mus))
        zeta_var_base = (delta * 0.25) / (M * A)
        misses = 0
        for _ in range(n_trials):
            n_tot = np.zeros(4, dtype=np.int64)
            s_tot = np.zeros(4, dtype=float)
            w_sum = 0.0
            wg_sum = 0.0
            vc = np.zeros(4, dtype=float)
            failed = False
            for blk_i in range(3):
                base_q = np.array([32, 48, 32, 64]) * (blk_i + 1)
                for ell in range(1, 5):
                    dn = base_q if ell == 1 else base_q * (2 ** (ell - 2))
                    # Draw binomial (+1 with prob p_vals, -1 with 1-p_vals)
                    k_plus = rng.binomial(dn, p_vals)
                    sums = 2.0 * k_plus - dn  # sum of +-1 outcomes
                    n_tot += dn
                    s_tot += sums
                    means_inc = sums / dn
                    W_k = 1.0 / float(np.max(Bs / dn))
                    g_k = float(np.dot(ws_frag, means_inc))
                    w_sum += W_k
                    wg_sum += W_k * g_k
                    vc += (W_k ** 2) / dn
                    # Cumulative unbiased variance of +-1 outcomes: s2 = n/(n-1) * (1 - mean^2) * w^2
                    m_cum = s_tot / n_tot
                    s2_cum = (ws_frag ** 2) * (1.0 - m_cum ** 2) * n_tot / (n_tot - 1.0)
                    V_bar = 0.0
                    for a in range(4):
                        z_a = zeta_var_base / (n_tot[a] * (n_tot[a] - 1.0))
                        spread = math.sqrt(max(s2_cum[a], 0.0)) + Bs[a] * math.sqrt(2.0 * math.log(2.0 / z_a) / (n_tot[a] - 1.0))
                        v_bar_a = min(Bs[a] ** 2 / 4.0, spread ** 2)
                        V_bar += vc[a] * v_bar_a
                    m_lvl = max(0, int(math.ceil(math.log2(max(V_bar, 1e-30)))))
                    v_m = float(2 ** m_lvl)
                    eta_m = (delta * 0.25) / (M * (m_lvl + 1) * (m_lvl + 2))
                    t_m = math.log(2.0 / eta_m)
                    rad = (math.sqrt(2.0 * v_m * t_m) + (2.0 / 3.0) * t_m) / w_sum
                    est = wg_sum / w_sum
                    if abs(est - truth_g) > rad + 1e-12:
                        failed = True
                        break
                if failed:
                    break
            misses += int(failed)
        out[regime] = {"trials": n_trials, "misses": misses, "rate": misses / n_trials, "budget": delta / 2}
    return out


# ==============================================================================
# Worker functions for parallel execution
# ==============================================================================

def worker_task1_state(state_id: str, setting_id: str, n_trials: int) -> dict:
    """Task 1: linear (with attribution), block_only, and quadrature history on paired seeds."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    cap = 1e11 if "cas" in state_id else 1e10
    sel, _, _ = reframe_run.build(case, cap, grouping=DEFAULT_GROUPING, need_prior=False)
    rho = reframe_run.SETTINGS[setting_id]
    res = {"state_id": state_id, "setting_id": setting_id, "n_trials": n_trials, "modes": {}}
    for mode in ("linear", "block_only", "quad_x0", "quad_own"):
        res["modes"][mode] = {}
        for method in ("FC_SE", "FC_SE_CS_DATA"):
            tasks = reframe_run.task_list(protocol, "x", state_id, method, n_trials, 0, setting_id=setting_id, restart_ratio=0.0, batch_fix=True)
            shots, cert, wrong, miss, drove_stop, tight_ckpts, total_ckpts = [], 0, 0, 0, 0, 0, 0
            for t in tasks:
                r = run_extended(
                    sel, np.random.default_rng(t["seed"]), method, rho, 0.05,
                    history_mode=mode, log_attribution=(mode == "linear"),
                )
                shots.append(r["selection_shots"])
                cert += int(r["status"] == "certified")
                wrong += int(r["status"] == "certified" and not r["rho_good"])
                miss += int((r["block_failures"] + r["history_failures"]) > 0)
                drove_stop += int(r["hist_drove_stop"])
                tight_ckpts += int(r["hist_tightened_ckpts"])
                total_ckpts += int(r["checkpoints"])
            res["modes"][mode][method] = {
                "mean_shots": float(np.mean(shots)),
                "cert": cert, "wrong": wrong, "miss": miss,
                "hist_drove_stop": drove_stop,
                "hist_tightened_frac": tight_ckpts / max(total_ckpts, 1),
            }
        se_m = res["modes"][mode]["FC_SE"]["mean_shots"]
        cs_m = res["modes"][mode]["FC_SE_CS_DATA"]["mean_shots"]
        res["modes"][mode]["ratio_SE_over_CS"] = se_m / cs_m
    return res


def worker_task2_floor8_diag() -> dict:
    """Task 2a: Diagnose LiH 1.6 HF at floor=8 (why SG-SE-CS+prior is 7.79x worse than SG-SE-CS)."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    sel, _, _ = reframe_run.build("LiH_R1p6_HF", 1e10, grouping=DEFAULT_GROUPING, need_prior=True)
    truth = OracleMoments(sel.library, sel.problem.evaluator.state)
    sel.truth_moments = truth
    out = {}
    for method in ("FC_SE_CS_DATA", "FC_SE_CS"):
        tasks = reframe_run.task_list(protocol, "x", "LiH_r16_HF", method, 5, 0, setting_id="strict", restart_ratio=0.0, batch_fix=True, floor=8)
        recs = []
        for t in tasks:
            r = run_extended(sel, np.random.default_rng(t["seed"]), method, 0.0, 0.05, floor=8)
            recs.append({"shots": r["selection_shots"], "blocks": r["blocks"], "ckpts": r["checkpoints"]})
        # Also inspect Round-1 design L1 norms and B_{ia}/n_a at floor=8 directly
        cov = DesignCovariance(sel.library, Counts(sel.n_contexts), sel.prior if method == "FC_SE_CS" else None)
        probs = sel._split_problems()
        for i in sel.candidates:
            p = probs[i]
            p.x = np.zeros(p.n_coordinates)
            p.x[p.reference] = p.pauli_target
            p.update_blocks(cov)
        sol = DesignSet(probs, sel.n_contexts).solve(sel.candidates, epsilon_round(1))
        active = np.flatnonzero(sol.shots > 1e-9)
        q = np.zeros(sel.n_contexts, dtype=np.int64)
        k = 0
        while True:
            q[:] = 0
            q[active] = np.maximum(8, np.ceil(sol.shots[active] / (2.0 ** k) - 1e-9)).astype(np.int64)
            if q.sum() < max(FIRST_CHECK, 64 * int(active.size)) or (q[active] == 8).all():
                break
            k += 1
        # Inspect leader (91) and runner-up (79)
        arm_diag = {}
        for arm in (91, 79):
            p = probs[arm]
            l1s, bs_over_q, at_floor8 = [], [], 0
            for idx_c, a in enumerate(p.ctx_ids):
                lo_c, hi_c = p.ctx_ptr[idx_c], p.ctx_ptr[idx_c + 1]
                l1 = float(np.abs(p.x[lo_c:hi_c]).sum())
                if l1 > 0:
                    l1s.append(l1)
                    bs_over_q.append(2.0 * l1 / max(int(q[a]), 1))
                    if q[a] == 8:
                        at_floor8 += 1
            arm_diag[str(arm)] = {
                "sum_l1": float(sum(l1s)), "max_l1": float(max(l1s)),
                "max_B_over_q": float(max(bs_over_q)),
                "n_frags": len(l1s), "n_at_floor8": at_floor8,
            }
        out[method] = {
            "mean_shots_5": float(np.mean([x["shots"] for x in recs])),
            "r1_unrounded_total": float(sol.total),
            "r1_base_total": int(q.sum()), "r1_halvings": k,
            "r1_frac_ctx_at_floor8": float(np.mean(q[active] == 8)),
            "arms": arm_diag,
            "trials": recs,
        }
    return out


def worker_task2_stabilize(state_id: str, floor: int, n_trials: int) -> dict:
    """Task 2b: Compare unconstrained vs convex-combination vs smooth L1-penalized splitting."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    sel, _, _ = reframe_run.build(case, 1e10, grouping=DEFAULT_GROUPING, need_prior=True)
    res = {"state_id": state_id, "floor": floor, "n_trials": n_trials, "results": {}}
    # Baseline SG-SE
    se_tasks = reframe_run.task_list(protocol, "x", state_id, "FC_SE", n_trials, 0, setting_id="strict", restart_ratio=0.0, batch_fix=True, floor=floor)
    se_shots = [run_extended(sel, np.random.default_rng(t["seed"]), "FC_SE", 0.0, 0.05, floor=floor)["selection_shots"] for t in se_tasks]
    res["SG_SE_mean"] = float(np.mean(se_shots))

    for smode in ("unconstrained", "convex", "l1_0.05"):
        res["results"][smode] = {}
        for method in ("FC_SE_CS_DATA", "FC_SE_CS"):
            tasks = reframe_run.task_list(protocol, "x", state_id, method, n_trials, 0, setting_id="strict", restart_ratio=0.0, batch_fix=True, floor=floor)
            shots, cert, wrong = [], 0, 0
            for t in tasks:
                r = run_extended(sel, np.random.default_rng(t["seed"]), method, 0.0, 0.05, floor=floor, split_mode=smode)
                shots.append(r["selection_shots"])
                cert += int(r["status"] == "certified")
                wrong += int(r["status"] == "certified" and not r["rho_good"])
            m_sh = float(np.mean(shots))
            res["results"][smode][method] = {
                "mean_shots": m_sh, "cert": cert, "wrong": wrong,
                "SE_over_method": res["SG_SE_mean"] / m_sh,
            }
        res["results"][smode]["prior_over_data"] = (
            res["results"][smode]["FC_SE_CS"]["mean_shots"] / res["results"][smode]["FC_SE_CS_DATA"]["mean_shots"]
        )
    return res


def worker_task3_timing(state_id: str, method: str, n_trials: int) -> dict:
    """Task 3: Clean single-core wall-time & memory breakdown (sampling / cov / design / intervals / prior)."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    cap = 1e11 if "cas" in state_id else 1e10
    need_prior = method in PRIOR_METHODS

    t_build0 = time.perf_counter()
    sel, _, _ = reframe_run.build(case, cap, grouping=DEFAULT_GROUPING, need_prior=False)
    t_build_base = time.perf_counter() - t_build0
    dist_mb = sel.dist.nbytes / (1024.0 ** 2)

    t_prior = 0.0
    if need_prior:
        from classical_prior import sparse_state_for_case
        tp0 = time.perf_counter()
        state, _ = sparse_state_for_case(case)
        prior = OracleMoments(sel.library, state)
        for alpha in range(sel.library.n_contexts):
            prior.group_means(alpha)
        t_prior = time.perf_counter() - tp0
        sel.prior = prior

    tasks = reframe_run.task_list(protocol, "x", state_id, method, n_trials, 0, setting_id="strict", restart_ratio=0.0, batch_fix=True)
    recs = []
    for t in tasks:
        r = run_extended(sel, np.random.default_rng(t["seed"]), method, 0.0, 0.05, profile_timing=True)
        recs.append(r)

    def avg(key):
        return float(np.mean([x[key] for x in recs]))

    return {
        "state_id": state_id, "method": method, "n_trials": n_trials,
        "prior_build_s": round(t_prior, 3),
        "sample_s": round(avg("sample_seconds"), 3),
        "cov_online_s": round(avg("cov_seconds"), 3),
        "plan_alloc_s": round(avg("plan_seconds"), 3),
        "design_solve_s": round(avg("solve_seconds"), 3),
        "interval_s": round(avg("interval_seconds"), 3),
        "trial_wall_s": round(avg("wall_seconds"), 3),
        "total_incl_prior_s": round(avg("wall_seconds") + t_prior, 3),
        "peak_rss_mb": round(_rss_mb(), 1),
        "sim_dist_mb": round(dist_mb, 1),
        "mean_shots": float(np.mean([x["selection_shots"] for x in recs])),
        "mean_ckpts": float(np.mean([x["checkpoints"] for x in recs])),
        "base_build_s": round(t_build_base, 2),
    }


def worker_task4_deferred(state_id: str, setting_id: str, n_trials: int) -> dict:
    """Task 4: Deferred-CS mitigation (none vs s15 vs round2 vs SG-SE)."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    cap = 1e11 if "cas" in state_id else 1e10
    sel, _, _ = reframe_run.build(case, cap, grouping=DEFAULT_GROUPING, need_prior=False)
    rho = reframe_run.SETTINGS[setting_id]
    out = {"state_id": state_id, "setting_id": setting_id, "n_trials": n_trials, "modes": {}}

    # SG-SE baseline
    se_tasks = reframe_run.task_list(protocol, "x", state_id, "FC_SE", n_trials, 0, setting_id=setting_id, restart_ratio=0.0, batch_fix=True)
    se_recs = [run_extended(sel, np.random.default_rng(t["seed"]), "FC_SE", rho, 0.05) for t in se_tasks]
    out["SG_SE"] = {
        "mean_shots": float(np.mean([r["selection_shots"] for r in se_recs])),
        "mean_solve_s": 0.0,
        "mean_wall_s": float(np.mean([r["wall_seconds"] for r in se_recs])),
    }

    cs_tasks = reframe_run.task_list(protocol, "x", state_id, "FC_SE_CS_DATA", n_trials, 0, setting_id=setting_id, restart_ratio=0.0, batch_fix=True)
    for dmode in ("none", "s15", "round2"):
        recs = [run_extended(sel, np.random.default_rng(t["seed"]), "FC_SE_CS_DATA", rho, 0.05, defer_mode=dmode) for t in cs_tasks]
        out["modes"][dmode] = {
            "mean_shots": float(np.mean([r["selection_shots"] for r in recs])),
            "mean_solve_s": float(np.mean([r["solve_seconds"] for r in recs])),
            "mean_cov_s": float(np.mean([r["cov_seconds"] for r in recs])),
            "mean_wall_s": float(np.mean([r["wall_seconds"] for r in recs])),
            "cert": sum(int(r["status"] == "certified") for r in recs),
            "wrong": sum(int(r["status"] == "certified" and not r["rho_good"]) for r in recs),
        }
    full_sh = out["modes"]["none"]["mean_shots"]
    full_sv = max(out["modes"]["none"]["mean_solve_s"], 1e-6)
    for dmode in ("s15", "round2"):
        out["modes"][dmode]["shot_ratio_vs_full_CS"] = out["modes"][dmode]["mean_shots"] / full_sh
        out["modes"][dmode]["solve_speedup_vs_full_CS"] = full_sv / max(out["modes"][dmode]["mean_solve_s"], 1e-6)
        out["modes"][dmode]["SE_over_deferred"] = out["SG_SE"]["mean_shots"] / out["modes"][dmode]["mean_shots"]
    return out


def worker_task5_duality(state_id: str, cov_mode: str, subset_k: int | None) -> dict:
    """Task 5: Rigorous Fenchel duality-gap certificate at full production scale (up to 16-qubit CAS 360 arms)."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    need_prior = (cov_mode == "prior")
    sel, _, _ = reframe_run.build(case, 1e11, grouping=DEFAULT_GROUPING, need_prior=need_prior)
    if cov_mode == "identity":
        cov = lambda a, pp: np.eye(len(pp))
    elif cov_mode == "exact":
        truth = OracleMoments(sel.library, sel.problem.evaluator.state)
        cov = lambda a, pp: 0.5 * (truth.covariance(a, pp) + truth.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    elif cov_mode == "prior":
        cov = lambda a, pp: 0.5 * (sel.prior.covariance(a, pp) + sel.prior.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    else:
        raise ValueError(cov_mode)

    all_arms = list(sel.candidates)
    if subset_k is not None and subset_k < len(all_arms):
        order = sorted(all_arms, key=lambda i: -abs(sel.truth[i]))
        arms = sorted(order[:subset_k])
    else:
        arms = all_arms

    t0 = time.perf_counter()
    probs = [FragmentProblem(i, ca, pa, tgt, sel.library.home, cov) for i, (ca, pa, tgt) in enumerate(sel.split_coords)]
    eps = epsilon_round(1)
    sol = DesignSet(probs, sel.library.n_contexts).solve(arms, epsilon=eps)
    t_solve = time.perf_counter() - t0

    # Rigorous Fenchel dual lower bound:
    # 1) Settle lambda on current sol.x
    t_d0 = time.perf_counter()
    stack = _Stack(probs, arms, sel.library.n_contexts)
    q0 = np.concatenate([np.maximum(p.context_second_moments(), 0.0) for p in stack.problems])
    lam = stack.initial_multipliers(q0, eps ** 2)
    for _ in range(400):
        lam = stack.dual_step(q0, lam, np.zeros(sel.library.n_contexts), eps ** 2)
    # 2) Tighten x for THIS fixed lambda at tiny smoothing delta so KKT gradient is constant across copies
    y_opt = stack.inner(np.zeros(stack.n_vars), lam, np.zeros(sel.library.n_contexts), 1e-8, 800)
    stack.set_designs(y_opt)
    q = stack.fragment_moments(y_opt)
    load = stack._context_load(q, lam)
    scale_q = float(load[load > 0].mean()) if (load > 0).any() else 1.0
    delta_sq = (1e-8 ** 2) * scale_q
    Q_sm = load + delta_sq

    # 3) Construct dual multipliers mu_{i,j} (evaluate both plain mean and load-weighted mean; both are valid Fenchel lower bounds!)
    best_dual_lb = -1.0
    best_kappa = float("inf")
    for weighted in (False, True):
        ctx_inv = np.zeros(sel.library.n_contexts)
        S_total = 0.0
        for ai, p in enumerate(stack.problems):
            li = float(lam[ai])
            if li <= 1e-30:
                continue
            g_coord = np.zeros(p.n_coordinates)
            w_coord = np.zeros(p.n_coordinates)
            for k, alpha in enumerate(p.ctx_ids):
                lo_c, hi_c = p.ctx_ptr[k], p.ctx_ptr[k + 1]
                g_coord[lo_c:hi_c] = (2.0 * li / math.sqrt(Q_sm[alpha])) * (p.blocks[k] @ p.x[lo_c:hi_c])
                w_coord[lo_c:hi_c] = math.sqrt(Q_sm[alpha]) if weighted else 1.0
            mu_pauli = np.array([
                float(np.dot(w_coord[c], g_coord[c]) / max(w_coord[c].sum(), 1e-300)) for c in p.pauli_coords
            ])
            S_total += float(np.dot(mu_pauli, p.pauli_target))
            eta_coord = mu_pauli[p._pauli_of]
            for k, alpha in enumerate(p.ctx_ids):
                lo_c, hi_c = p.ctx_ptr[k], p.ctx_ptr[k + 1]
                eta = eta_coord[lo_c:hi_c]
                sol_v = scipy.linalg.solve(p.blocks[k], eta, assume_a="pos")
                ctx_inv[alpha] += float(eta @ sol_v) / (4.0 * li)
        kappa_c = float(np.sqrt(ctx_inv.max()))
        lb_c = (S_total ** 2) / (4.0 * (kappa_c ** 2) * (eps ** 2) * float(lam.sum()))
        if lb_c > best_dual_lb:
            best_dual_lb = lb_c
            best_kappa = kappa_c

    kappa = best_kappa
    dual_lb = best_dual_lb
    rel_gap = (sol.total - dual_lb) / dual_lb
    t_dual = time.perf_counter() - t_d0
    return {
        "state_id": state_id, "cov_mode": cov_mode, "n_arms": len(arms),
        "n_contexts": sel.library.n_contexts, "primal_saddle": float(sol.total),
        "fenchel_dual_lb": float(dual_lb), "kappa": kappa,
        "certified_rel_gap_pct": round(100.0 * rel_gap, 4),
        "solve_s": round(t_solve, 2), "dual_cert_s": round(t_dual, 2),
    }


def worker_task6_ig_order(state_id: str, setting_id: str, n_trials: int) -> dict:
    """Task 6: Compare IG-SE with decreasing Pauli weight (default) vs Crawford coefficient-magnitude sorted insertion (mass)."""
    from step4_learned_designs import load_problem
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    rho = reframe_run.SETTINGS[setting_id]
    tasks = reframe_run.task_list(protocol, "x", state_id, "FC_SE", n_trials, 0, setting_id=setting_id, restart_ratio=0.0, batch_fix=True, grouping="individual")

    out = {"state_id": state_id, "setting_id": setting_id, "n_trials": n_trials}
    for order in ("weight", "mass"):
        problem = load_problem(case)
        if order == "mass":
            part1_bridge.apply_grouping(problem, "mass")
        shared = reframe_run.individual_setup(problem)
        lib, oracle, base, coords = shared["library"], shared["oracle"], shared["base"], shared["coords"]
        dist = np.clip(oracle.distributions_matrix().copy(), 0.0, None)
        dist /= dist.sum(axis=1, keepdims=True)
        sel = ReframeSelector(problem, lib, dist, base, coords, None, cap=1e10)
        shots, cert, wrong = [], 0, 0
        for t in tasks:
            r = sel.run(np.random.default_rng(t["seed"]), "FC_SE", rho, 0.05, "literal", restart_ratio=0.0, batch_fix=True)
            shots.append(r["selection_shots"])
            cert += int(r["status"] == "certified")
            wrong += int(r["status"] == "certified" and not r["rho_good"])
        out[order] = {"n_contexts": lib.n_contexts, "mean_shots": float(np.mean(shots)), "cert": cert, "wrong": wrong}
    out["mass_over_weight"] = out["mass"]["mean_shots"] / out["weight"]["mean_shots"]
    return out


def compute_convex_fenchel_dual(
    problems: list[FragmentProblem],
    arms: list[int],
    n_contexts: int,
    epsilon: float,
    lam: np.ndarray,
) -> float:
    """Exact strong-duality simplex-constrained Fenchel lower bound on OPT_convex.

    Valid for ANY dual weights lam >= 0, per-Pauli signed prices mu_hat_{i,p}, and
    non-negative simplex dual slacks xi_{i,a,p} >= 0 (including empty contexts Q_a == 0):
        OPT_convex >= max(sum_{i,p} mu_hat_{i,p} |a_{i,p}|, 0)^2 / (4 kappa^2 eps^2 sum_i lam_i),
    where kappa^2 = max_a sum_{i: lam_i > 0} (1/(4 lam_i)) eta_{i,a}^T Sigma_a^{-1} eta_{i,a}
    and eta_{i,a,p} = sign(a_{i,p}) (mu_hat_{i,p} + xi_{i,a,p}).
    Evaluates both KKT-min and active-support-mean dual pricing and returns the tighter valid bound.
    """
    lam = np.asarray(lam, dtype=float)
    active_arms = [idx for idx, l in enumerate(lam) if l > 1e-30]
    if not active_arms:
        return 0.0
    lam_sum = float(sum(lam[idx] for idx in active_arms))

    # Context loads Q_a = sum_i lam_i x_{i,a}^T Sigma_a x_{i,a}
    Q = np.zeros(n_contexts, dtype=float)
    bx_by_arm: dict[int, np.ndarray] = {}
    for idx in active_arms:
        p = problems[arms[idx]]
        if p.n_coordinates == 0:
            continue
        bx = p._block_matrix @ p.x
        bx_by_arm[idx] = bx
        q_f = np.maximum(np.add.reduceat(p.x * bx, p.ctx_ptr[:-1]), 0.0)
        Q[p.ctx_ids] += lam[idx] * q_f
    sqrt_Q = np.sqrt(np.maximum(Q, 0.0))

    # Precompute Cholesky factors per (arm, context_block) for fast exact Sigma_a^{-1} solves
    chol_cache: dict[tuple[int, int], tuple[np.ndarray, int, int, int]] = {}
    for idx in active_arms:
        p = problems[arms[idx]]
        if p.n_coordinates == 0:
            continue
        for b_idx, a in enumerate(p.ctx_ids.tolist()):
            s0, s1 = int(p.ctx_ptr[b_idx]), int(p.ctx_ptr[b_idx + 1])
            blk = p._block_matrix[s0:s1, s0:s1].toarray()
            blk = 0.5 * (blk + blk.T)
            try:
                L = np.linalg.cholesky(blk)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(blk + 1e-12 * np.eye(s1 - s0))
            chol_cache[(idx, b_idx)] = (L, a, s0, s1)

    best_lb = 0.0
    for price_mode in ("kkt_min", "active_mean"):
        num_sum = 0.0
        kappa_sq = np.zeros(n_contexts, dtype=float)
        for idx in active_arms:
            p = problems[arms[idx]]
            if p.n_coordinates == 0:
                continue
            bx = bx_by_arm[idx]
            tgt = p.pauli_target[p._pauli_of]
            sgn = np.where(tgt >= 0.0, 1.0, -1.0)
            u = sgn * p.x  # >= 0 on simplex
            q_ctx = Q[p.coord_ctx]
            act_ctx = q_ctx > 1e-30
            g_u = np.where(
                act_ctx,
                (2.0 * lam[idx] * sgn * bx) / np.where(act_ctx, sqrt_Q[p.coord_ctx], 1.0),
                0.0,
            )
            mu_hat_p = np.zeros(p.pauli_ids.size, dtype=float)
            for pi in range(p.pauli_ids.size):
                coords = p.pauli_coords[pi]
                a_abs = abs(float(p.pauli_target[pi]))
                if a_abs <= 0.0:
                    continue
                act_c = coords[act_ctx[coords]]
                if not act_c.size:
                    mu_hat_p[pi] = 0.0
                elif price_mode == "kkt_min":
                    mu_hat_p[pi] = float(np.min(g_u[act_c]))
                else:
                    supp = act_c[u[act_c] > 1e-12 * a_abs]
                    mu_hat_p[pi] = float(np.mean(g_u[supp])) if supp.size else float(np.min(g_u[act_c]))
                num_sum += mu_hat_p[pi] * a_abs

            mu_c = mu_hat_p[p._pauli_of]
            # Non-negative simplex dual slack xi >= 0:
            #   active context (Q_a > 0): r = max(mu_c, g_u) = mu_c + max(g_u - mu_c, 0)
            #   empty  context (Q_a == 0): r = max(mu_c, 0.0) = mu_c + max(-mu_c, 0)
            r_u = np.where(act_ctx, np.maximum(mu_c, g_u), np.maximum(mu_c, 0.0))
            eta = sgn * r_u
            inv_4lam = 0.25 / lam[idx]
            for b_idx in range(p.ctx_ids.size):
                L, a, s0, s1 = chol_cache[(idx, b_idx)]
                e_blk = eta[s0:s1]
                if not np.any(e_blk != 0.0):
                    continue
                y = scipy.linalg.solve_triangular(L, e_blk, lower=True, check_finite=False)
                kappa_sq[a] += inv_4lam * float(np.dot(y, y))

        kmax_sq = float(np.max(kappa_sq)) if kappa_sq.size else 0.0
        if num_sum > 0.0 and kmax_sq > 0.0:
            lb = (num_sum * num_sum) / (4.0 * kmax_sq * (epsilon ** 2) * lam_sum)
            if lb > best_lb:
                best_lb = lb
    return best_lb


def worker_task5_convex_duality(state_id: str, cov_mode: str, subset_k: int | None) -> dict:
    """Rigorous simplex-constrained convex Fenchel dual lower bound for Eq. (5)+Eq. (7) at full scale."""
    from design import _ConvexStack

    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    need_prior = (cov_mode == "prior")
    sel, _, _ = reframe_run.build(case, 1e11, grouping=DEFAULT_GROUPING, need_prior=need_prior)
    if cov_mode == "identity":
        cov = lambda a, pp: np.eye(len(pp))
    elif cov_mode == "exact":
        truth = OracleMoments(sel.library, sel.problem.evaluator.state)
        cov = lambda a, pp: 0.5 * (truth.covariance(a, pp) + truth.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    elif cov_mode == "prior":
        cov = lambda a, pp: 0.5 * (sel.prior.covariance(a, pp) + sel.prior.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    else:
        raise ValueError(cov_mode)

    all_arms = list(sel.candidates)
    if subset_k is not None and subset_k < len(all_arms):
        order = sorted(all_arms, key=lambda i: -abs(sel.truth[i]))
        arms = sorted(order[:subset_k])
    else:
        arms = all_arms

    t0 = time.perf_counter()
    probs = [FragmentProblem(i, ca, pa, tgt, sel.library.home, cov) for i, (ca, pa, tgt) in enumerate(sel.split_coords)]
    eps = epsilon_round(1)
    sol = DesignSet(probs, sel.library.n_contexts).solve(arms, epsilon=eps, split_mode="convex")
    t_solve = time.perf_counter() - t0
    primal_cont = float(sol.shots.sum())

    # Settle dual weights lambda in Delta_M on the convex primal solution, then evaluate exact simplex Fenchel dual
    t_d0 = time.perf_counter()
    cstack = _ConvexStack(probs, arms, sel.library.n_contexts)
    x_vec = np.concatenate([p.x.copy() for p in cstack.problems])
    q0 = np.maximum(np.add.reduceat(x_vec * (cstack.B @ x_vec), cstack.frag_starts), 0.0)
    lam = cstack.initial_multipliers(q0, eps ** 2)
    for _ in range(400):
        lam = cstack.dual_step(q0, lam, np.zeros(sel.library.n_contexts), eps ** 2)
    lam = np.maximum(lam, 0.0)
    lam /= float(lam.sum())

    dual_lb = compute_convex_fenchel_dual(probs, arms, sel.library.n_contexts, eps, lam)
    if dual_lb > primal_cont * (1.0 + 1e-9) + 1e-12:
        raise RuntimeError(
            f"Invalid convex Fenchel dual LB ({dual_lb:.6e}) > primal ({primal_cont:.6e}) on {state_id} ({cov_mode})"
        )
    gap_pct = 100.0 * (primal_cont - dual_lb) / max(dual_lb, 1e-30)
    return {
        "state_id": state_id, "cov_mode": cov_mode, "subset_k": subset_k,
        "split_mode": "convex", "n_arms": len(arms), "n_contexts": sel.library.n_contexts,
        "primal_cont": primal_cont, "dual_lb": dual_lb, "gap_pct": round(gap_pct, 4),
        "solve_s": round(t_solve, 2), "dual_s": round(time.perf_counter() - t_d0, 2),
    }


_QUAD_SEL_CACHE: dict[tuple[str, bool], ReframeSelector] = {}


def worker_quad_chunk(state_id: str, setting_id: str, method: str, history_mode: str, defer_mode: str, start: int, count: int) -> dict:
    """Resumable chunk worker for Freedman quadrature, attribution & deferred-CS on STO-3G and 16-qubit CAS."""
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    need_prior = method in PRIOR_METHODS
    ck = (state_id, need_prior)
    if ck not in _QUAD_SEL_CACHE:
        _QUAD_SEL_CACHE.clear()  # 1-entry cap: prevents holding two 16q CAS selectors in RAM simultaneously
        case = reframe_run.case_of(state_id, protocol)
        cap = 1e11 if "cas" in state_id else 1e10
        sel, _, _ = reframe_run.build(case, cap, grouping=DEFAULT_GROUPING, need_prior=need_prior)
        _QUAD_SEL_CACHE[ck] = sel
    sel = _QUAD_SEL_CACHE[ck]
    rho = reframe_run.SETTINGS[setting_id]
    tasks = reframe_run.task_list(
        protocol, "x", state_id, method, count, start,
        setting_id=setting_id, restart_ratio=0.0, batch_fix=True,
        split_mode=DEFAULT_SPLIT_MODE, prune_dead=DEFAULT_PRUNE_DEAD,
    )
    do_attr = (history_mode == "linear" and defer_mode == "none")
    recs = [
        run_extended(
            sel, np.random.default_rng(t["seed"]), method, rho, 0.05,
            history_mode=history_mode, defer_mode=defer_mode, log_attribution=do_attr,
        )
        for t in tasks
    ]
    return {
        "key": f"{state_id}__{setting_id}__{method}__{history_mode}__{defer_mode}__{start}_{count}",
        "state_id": state_id, "setting_id": setting_id, "method": method,
        "history_mode": history_mode, "defer_mode": defer_mode,
        "start": start, "count": count,
        "split_mode": DEFAULT_SPLIT_MODE, "prune_dead": DEFAULT_PRUNE_DEAD,
        "shots": [int(r["selection_shots"]) for r in recs],
        "wall_s": [float(r["wall_seconds"]) for r in recs],
        "solve_s": [float(r["solve_seconds"]) for r in recs],
        "cert": sum(int(r["status"] == "certified") for r in recs),
        "wrong": sum(int(r["status"] == "certified" and not r["rho_good"]) for r in recs),
        "block_failures": sum(int(r["block_failures"]) for r in recs),
        "history_failures": sum(int(r["history_failures"]) for r in recs),
        "hist_drove_stop": sum(int(r.get("hist_drove_stop", False)) for r in recs),
        "hist_tightened_ckpts": sum(int(r.get("hist_tightened_ckpts", 0)) for r in recs),
        "total_ckpts": sum(int(r.get("checkpoints", 0)) for r in recs),
        "fallbacks": sum(int(any(b["choice"] == "fixed_invalid" for b in r["blocks"])) for r in recs),
    }


def _run_timing_isolated(specs: list[tuple[str, int]], out_name: str) -> None:
    """Run every (state_id, method) strictly serially in a fresh subprocess so ru_maxrss never latches."""
    out_path = OUT_DIR / out_name
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {r["key"]: r for r in json.loads(out_path.read_text())} if out_path.exists() else {}
    methods = ("FC_SE", "FC_SE_PRIOR", "FC_SE_ALT", "FC_SE_FW", "FC_SE_CS_DATA", "FC_SE_CS")
    for st, nt in specs:
        for m in methods:
            key = f"{st}__{m}"
            if key in done:
                continue
            with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as ex:
                rec = ex.submit(worker_task3_timing, st, m, nt).result()
            rec["key"] = key
            rec["split_mode"] = DEFAULT_SPLIT_MODE
            rec["prune_dead"] = DEFAULT_PRUNE_DEAD
            done[key] = rec
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(done.values()), indent=2))
            tmp.replace(out_path)
            print(f"[TIMING DONE] {key:36s} wall={rec['trial_wall_s']:7.2f}s solve={rec['design_solve_s']:7.2f}s rss={rec['peak_rss_mb']:7.1f}MB", flush=True)


# ==============================================================================
# Main orchestrator
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast local sanity test")
    parser.add_argument("--phase", choices=("all", "timing_serial", "timing_sto", "timing_cas", "duality_convex", "quad_sto", "quad_cas"), default="all")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--states", nargs="+", default=None, help="Optional subset of state IDs for quad_sto/quad_cas")
    parser.add_argument("--out-name", type=str, default=None, help="Optional output filename override for quad_sto/quad_cas")
    parser.add_argument("--shard", type=str, default=None, help="Optional deterministic chunk shard 'i/N' (0 <= i < N) for quad_sto/quad_cas")
    parser.add_argument("--base-done", type=str, default=None, help="Optional read-only existing chunks JSON in OUT_DIR whose completed keys are skipped")
    args = parser.parse_args()
    t_start = time.perf_counter()

    if args.phase == "timing_sto":
        print(f"[jctc_r2:timing_sto] start {time.ctime()} (fresh isolated subprocesses, unloaded node)", flush=True)
        _run_timing_isolated([
            ("H4_a1_ADAPT5", 3), ("LiH_r16_ADAPT2", 3), ("LiH_r30_ADAPT3", 3),
            ("BeH2_r133_ADAPT4", 3), ("H2O_eq_ADAPT11", 3), ("H2O_str_ADAPT8", 3),
        ], "timing_serial_sto.json")
        return

    if args.phase == "timing_cas":
        print(f"[jctc_r2:timing_cas] start {time.ctime()} (fresh isolated subprocesses, unloaded node)", flush=True)
        _run_timing_isolated([
            ("H2O_cas_eq_ADAPT10", 2), ("H2O_cas_str_ADAPT10", 2),
        ], "timing_serial_cas.json")
        return

    if args.phase == "timing_serial":
        print(f"[jctc_r2:timing_serial] start {time.ctime()} (fresh isolated subprocesses, unloaded node)", flush=True)
        _run_timing_isolated([
            ("H4_a1_ADAPT5", 3), ("LiH_r16_ADAPT2", 3), ("LiH_r30_ADAPT3", 3),
            ("BeH2_r133_ADAPT4", 3), ("H2O_eq_ADAPT11", 3), ("H2O_str_ADAPT8", 3),
            ("H2O_cas_eq_ADAPT10", 2), ("H2O_cas_str_ADAPT10", 2),
        ], "timing_serial.json")
        return

    if args.phase == "duality_convex":
        print(f"[jctc_r2:duality_convex] start {time.ctime()}", flush=True)
        out_path = OUT_DIR / "duality_convex.json"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        done = {r["key"]: r for r in json.loads(out_path.read_text())} if out_path.exists() else {}
        specs = [
            ("H4_a1_ADAPT5", "identity", None), ("H4_a1_ADAPT5", "exact", None),
            ("LiH_r16_ADAPT2", "identity", None), ("LiH_r16_ADAPT2", "exact", None),
            ("BeH2_r133_ADAPT4", "identity", None), ("BeH2_r133_ADAPT4", "exact", None),
            ("H2O_eq_ADAPT11", "identity", None), ("H2O_eq_ADAPT11", "exact", None),
            ("H2O_cas_eq_ADAPT10", "identity", None), ("H2O_cas_eq_ADAPT10", "prior", None),
            ("H2O_cas_str_ADAPT10", "identity", None), ("H2O_cas_str_ADAPT10", "prior", None),
        ]
        for st, cm, sk in specs:
            key = f"{st}__{cm}__{sk}"
            if key in done:
                continue
            rec = worker_task5_convex_duality(st, cm, sk)
            rec["key"] = key
            done[key] = rec
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(done.values()), indent=2))
            tmp.replace(out_path)
            print(f"[DUAL DONE] {key:36s} primal={rec['primal_cont']:.3e} lb={rec['dual_lb']:.3e} gap={rec['gap_pct']:.3f}% ({rec['dual_s']}s)", flush=True)
        return

    if args.phase in ("quad_sto", "quad_cas"):
        is_cas = (args.phase == "quad_cas")
        shard_idx, shard_total = None, None
        if args.shard is not None:
            parts = args.shard.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid --shard {args.shard!r}; expected 'i/N' with 0 <= i < N")
            shard_idx, shard_total = int(parts[0]), int(parts[1])
            if shard_total < 1 or not (0 <= shard_idx < shard_total):
                raise ValueError(f"Invalid --shard {args.shard!r}; require N >= 1 and 0 <= i < N")
        out_path = OUT_DIR / (args.out_name or f"{args.phase}_chunks.json")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        done = {r["key"]: r for r in json.loads(out_path.read_text())} if out_path.exists() else {}
        base_done_keys: set[str] = set()
        if args.base_done is not None:
            base_path = OUT_DIR / args.base_done
            if not base_path.exists():
                raise FileNotFoundError(f"--base-done file not found: {base_path}")
            base_done_keys = {r["key"] for r in json.loads(base_path.read_text())}
        all_jobs = []
        if not is_cas:
            sto_states = [
                "H4_a1_ADAPT3", "H4_a1_ADAPT5", "H4_a2_ADAPT2", "H4_a2_ADAPT5",
                "LiH_r16_HF", "LiH_r16_ADAPT2", "LiH_r16_ADAPT3", "LiH_r16_ADAPT4",
                "LiH_r30_HF", "LiH_r30_ADAPT3", "LiH_r30_ADAPT5",
                "BeH2_r133_ADAPT2", "BeH2_r133_ADAPT4", "BeH2_r133_ADAPT7", "BeH2_r133_ADAPT9",
                "H2O_eq_ADAPT11", "H2O_str_ADAPT8",
            ]
            if args.states:
                sto_states = [s for s in sto_states if s in set(args.states)]
            for st in sto_states:
                for sid in ("strict", "rho010"):
                    # Full Table S25 columns (linear+attr, block_only, quad_x0, quad_own) for SE & CS_DATA, plus quad_own for ALT & FW
                    for m in ("FC_SE", "FC_SE_CS_DATA"):
                        for hm in ("linear", "block_only", "quad_x0", "quad_own"):
                            for s0 in range(0, 30, 5):
                                all_jobs.append((st, sid, m, hm, "none", s0, 5))
                    for m in ("FC_SE_ALT", "FC_SE_FW"):
                        for hm in ("quad_own",):
                            for s0 in range(0, 30, 5):
                                all_jobs.append((st, sid, m, hm, "none", s0, 5))
            for st in ("LiH_r16_ADAPT2", "BeH2_r133_ADAPT4", "H2O_eq_ADAPT11", "H2O_str_ADAPT8"):
                if args.states and st not in set(args.states):
                    continue
                for sid in ("strict", "rho010"):
                    for dm in ("s15", "round2"):
                        for s0 in range(0, 30, 5):
                            all_jobs.append((st, sid, "FC_SE_CS_DATA", "linear", dm, s0, 5))
            n_workers = min(args.workers, 64)
        else:
            cas_states = ["H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"]
            if args.states:
                cas_states = [s for s in cas_states if s in set(args.states)]
            for st in cas_states:
                for sid in ("strict", "rho010"):
                    for m in ("FC_SE", "FC_SE_CS_DATA"):
                        for hm in ("linear", "block_only", "quad_x0", "quad_own"):
                            for s0 in range(0, 15, 5):
                                all_jobs.append((st, sid, m, hm, "none", s0, 5))
                    for m in ("FC_SE_ALT", "FC_SE_FW"):
                        for hm in ("quad_own",):
                            for s0 in range(0, 15, 5):
                                all_jobs.append((st, sid, m, hm, "none", s0, 5))
                    for dm in ("s15", "round2"):
                        for s0 in range(0, 10, 5):
                            all_jobs.append((st, sid, "FC_SE_CS_DATA", "linear", dm, s0, 5))
            n_workers = min(args.workers, 16)
        # Apply deterministic modulo sharding over all_jobs BEFORE skipping done keys
        # so shard ownership is strictly disjoint and invariant to partial progress.
        if shard_idx is not None:
            owned_jobs = [j for idx, j in enumerate(all_jobs) if idx % shard_total == shard_idx]
        else:
            owned_jobs = all_jobs
        jobs = [
            j for j in owned_jobs
            if f"{j[0]}__{j[1]}__{j[2]}__{j[3]}__{j[4]}__{j[5]}_{j[6]}" not in done
            and f"{j[0]}__{j[1]}__{j[2]}__{j[3]}__{j[4]}__{j[5]}_{j[6]}" not in base_done_keys
        ]
        flush_every = 1 if is_cas else 5
        shard_tag = f" shard={args.shard}" if args.shard is not None else ""
        print(f"[jctc_r2:{args.phase}{shard_tag}] submitting {len(jobs)}/{len(owned_jobs)} resumable 5-trial chunks across {n_workers} workers (flush_every={flush_every}, out={out_path.name})", flush=True)
        if not jobs:
            print(f"[jctc_r2:{args.phase}{shard_tag}] nothing remaining; exiting cleanly.", flush=True)
            return
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(worker_quad_chunk, *j): j for j in jobs}
            for k, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                done[rec["key"]] = rec
                if k % flush_every == 0 or k == len(futs):
                    tmp = out_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(list(done.values()), indent=1))
                    tmp.replace(out_path)
                print(f"[{args.phase}{shard_tag} {k}/{len(futs)}] {rec['key']} mean={np.mean(rec['shots']):.3e} cert={rec['cert']}/{rec['count']} fb={rec['fallbacks']}", flush=True)
        return

    if args.smoke:
        print("=== SMOKE TEST ===", flush=True)
        cov_res = task_quad_coverage(n_trials=300)
        print("Quad coverage:", cov_res, flush=True)
        t1 = worker_task1_state("H4_a1_ADAPT5", "strict", 1)
        print("Task1 H4:", {m: round(v["ratio_SE_over_CS"], 3) for m, v in t1["modes"].items()}, flush=True)
        t5 = worker_task5_duality("H4_a1_ADAPT5", "exact", None)
        print("Task5 H4:", t5, flush=True)
        t6 = worker_task6_ig_order("H4_a1_ADAPT5", "strict", 2)
        print("Task6 H4:", t6, flush=True)
        print(f"SMOKE PASSED in {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    print(f"[jctc_r2] start {time.ctime()} on {os.uname().nodename}", flush=True)

    # ------------------------------------------------------------------
    # PHASE A: All STO-3G tasks + synthetic coverage (high parallelism)
    # ------------------------------------------------------------------
    sto3g_t1_states = [
        "H4_a1_ADAPT3", "H4_a1_ADAPT5", "H4_a2_ADAPT2", "H4_a2_ADAPT5",
        "LiH_r16_HF", "LiH_r16_ADAPT2", "LiH_r16_ADAPT3", "LiH_r16_ADAPT4",
        "LiH_r30_HF", "LiH_r30_ADAPT3", "LiH_r30_ADAPT5",
        "BeH2_r133_ADAPT2", "BeH2_r133_ADAPT4", "BeH2_r133_ADAPT7", "BeH2_r133_ADAPT9",
        "H2O_eq_ADAPT11", "H2O_str_ADAPT8",
    ]
    sto3g_t2_specs = [
        ("H4_a1_ADAPT5", 32, 30), ("LiH_r16_HF", 32, 30), ("LiH_r16_HF", 8, 30),
        ("LiH_r30_HF", 32, 30), ("LiH_r30_ADAPT3", 32, 30),
        ("BeH2_r133_ADAPT4", 32, 15), ("H2O_eq_ADAPT11", 32, 15), ("H2O_str_ADAPT8", 32, 15),
    ]
    sto3g_t3_states = ["H4_a1_ADAPT5", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_eq_ADAPT11", "H2O_str_ADAPT8"]
    sto3g_t4_states = ["LiH_r16_ADAPT2", "BeH2_r133_ADAPT4", "H2O_eq_ADAPT11", "H2O_str_ADAPT8"]
    sto3g_t5_specs = [
        ("H4_a1_ADAPT5", "identity", None), ("H4_a1_ADAPT5", "exact", None),
        ("LiH_r16_ADAPT2", "identity", None), ("LiH_r16_ADAPT2", "exact", None),
        ("BeH2_r133_ADAPT4", "identity", None), ("BeH2_r133_ADAPT4", "exact", None),
        ("H2O_eq_ADAPT11", "identity", None), ("H2O_eq_ADAPT11", "exact", None),
    ]
    sto3g_t6_states = ["H4_a1_ADAPT5", "H4_a2_ADAPT2", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_eq_ADAPT11", "H2O_str_ADAPT8"]

    results = {"task1_cov": None, "task1": [], "task2_floor8": None, "task2": [], "task3": [], "task4": [], "task5": [], "task6": []}

    with ProcessPoolExecutor(max_workers=96) as ex:
        futs = {}
        if DEFAULT_SPLIT_MODE == "unconstrained":
            futs[ex.submit(task_quad_coverage, 5000)] = ("task1_cov", "synthetic")
            futs[ex.submit(worker_task2_floor8_diag)] = ("task2_floor8", "LiH_r16_HF_f8")
        for st in sto3g_t1_states:
            for sid in ("strict", "rho010"):
                futs[ex.submit(worker_task1_state, st, sid, 30)] = ("task1", f"{st}_{sid}")
        if DEFAULT_SPLIT_MODE == "unconstrained":
            for st, fl, nt in sto3g_t2_specs:
                futs[ex.submit(worker_task2_stabilize, st, fl, nt)] = ("task2", f"{st}_f{fl}")
        for st in sto3g_t3_states:
            for m in ("FC_SE", "FC_SE_CS_DATA", "FC_SE_CS"):
                futs[ex.submit(worker_task3_timing, st, m, 3)] = ("task3", f"{st}_{m}")
        for st in sto3g_t4_states:
            for sid in ("strict", "rho010"):
                futs[ex.submit(worker_task4_deferred, st, sid, 30)] = ("task4", f"{st}_{sid}")
        if DEFAULT_SPLIT_MODE == "unconstrained":
            for st, cm, sk in sto3g_t5_specs:
                futs[ex.submit(worker_task5_duality, st, cm, sk)] = ("task5", f"{st}_{cm}_{sk}")
            for st in sto3g_t6_states:
                for sid in ("strict", "rho010"):
                    futs[ex.submit(worker_task6_ig_order, st, sid, 30)] = ("task6", f"{st}_{sid}")

        for fut in as_completed(futs):
            bucket, tag = futs[fut]
            try:
                val = fut.result()
                if bucket in ("task1_cov", "task2_floor8"):
                    results[bucket] = val
                else:
                    results[bucket].append(val)
                print(f"[PHASE A DONE] {bucket:12s} {tag} ({time.perf_counter() - t_start:.0f}s)", flush=True)
            except Exception as exc:
                print(f"[PHASE A ERR ] {bucket:12s} {tag}: {exc!r}", flush=True)
                if bucket not in ("task1_cov", "task2_floor8"):
                    results[bucket].append({"tag": tag, "error": repr(exc)})
            _save_json("phaseA_partial", results)

    # ------------------------------------------------------------------
    # PHASE B: 16-qubit CAS(8e,8o) tasks (max 10 workers to stay < 500 GB)
    # ------------------------------------------------------------------
    print(f"[jctc_r2] starting Phase B (16-qubit CAS) at {time.perf_counter() - t_start:.0f}s", flush=True)
    cas_states = ["H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"]
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {}
        for st in cas_states:
            futs[ex.submit(worker_task1_state, st, "strict", 10)] = ("task1", f"{st}_strict")
            futs[ex.submit(worker_task1_state, st, "rho010", 10)] = ("task1", f"{st}_rho010")
            for m in ("FC_SE", "FC_SE_CS_DATA", "FC_SE_CS"):
                futs[ex.submit(worker_task3_timing, st, m, 2)] = ("task3", f"{st}_{m}")
            futs[ex.submit(worker_task4_deferred, st, "strict", 10)] = ("task4", f"{st}_strict")
            futs[ex.submit(worker_task4_deferred, st, "rho010", 10)] = ("task4", f"{st}_rho010")
            if DEFAULT_SPLIT_MODE == "unconstrained":
                futs[ex.submit(worker_task5_duality, st, "identity", None)] = ("task5", f"{st}_identity_all")
                futs[ex.submit(worker_task5_duality, st, "prior", None)] = ("task5", f"{st}_prior_all")
                futs[ex.submit(worker_task5_duality, st, "prior", 20)] = ("task5", f"{st}_prior_k20")

        for fut in as_completed(futs):
            bucket, tag = futs[fut]
            try:
                val = fut.result()
                results[bucket].append(val)
                print(f"[PHASE B DONE] {bucket:12s} {tag} ({time.perf_counter() - t_start:.0f}s)", flush=True)
            except Exception as exc:
                print(f"[PHASE B ERR ] {bucket:12s} {tag}: {exc!r}", flush=True)
                results[bucket].append({"tag": tag, "error": repr(exc)})
            _save_json("all_results", results)

    _save_json("all_results", results)
    print(f"[jctc_r2] ALL DONE in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
