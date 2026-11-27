#!/usr/bin/env python3
"""Reviewer 7 Pilot 2: Zero-solver late-round consolidation (SG-SE-REHOME & SG-SE-REGROUP).

Tests whether late-round context fragmentation (retaining pool-wide contexts for a tiny
survivor set |S| in Blocks 2+) drives SG-SE / SG-SE-CS gaps on multi-block 12-16q states:
  - REHOME:     Fixed library! At round r >= 2 with |S| < M/2, reassign each active Pauli to
                one existing context via greedy survivor-l_inf weighted set cover (0 splitting).
  - REGROUP_SE: Active-survivor FC regrouping! At round r >= 2 with |S| <= max(16, M/4), rebuild
                shared FC groups solely on union_{i in S} supp(D_i) in decreasing survivor l_inf
                order (caching sub-library & accumulated counts across unchanged survivor sets).
  - REGROUP_CS: Same active-survivor regrouping paired with convex SG-SE-CS in Round 1 and later.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402,F401
import reframe_run  # noqa: E402
from allocation import allocate  # noqa: E402
from contexts import build_context_library  # noqa: E402
from design import build_fragment_problems  # noqa: E402
from pauli_fc import greedy_fc_groups  # noqa: E402
from reframe import (  # noqa: E402
    CONFLICT_TOLERANCE,
    FIRST_CHECK,
    MAX_ROUNDS,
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
from sampler import OracleMoments  # noqa: E402


def _rehome_designs(selector: ReframeSelector, requested: list[int]) -> dict[int, list]:
    """Greedy survivor-l_inf weighted set cover over the EXISTING fixed library (w in {0,1}, zero splitting)."""
    active_paulis: dict[int, float] = {}
    for i in requested:
        for p_id, coeff in selector.targets[i].items():
            v = abs(float(coeff))
            if v > active_paulis.get(p_id, 0.0):
                active_paulis[p_id] = v
    uncovered = set(active_paulis)
    ctx_of = selector.library.contexts_of()
    ctx_paulis: dict[int, list[int]] = {}
    for p_id in uncovered:
        for a in ctx_of[p_id].tolist():
            ctx_paulis.setdefault(int(a), []).append(p_id)
    chosen_ctx_of: dict[int, int] = {}
    # Lazy max-heap for O(|U| log A) greedy weighted set cover (avoids O(K * |U|) rescan on CAS)
    ctx_weight: dict[int, float] = {a: sum(active_paulis[p] for p in plist) for a, plist in ctx_paulis.items()}
    heap = [(-w, a) for a, w in ctx_weight.items() if w > 0.0]
    heapq.heapify(heap)
    while uncovered and heap:
        neg_w, best_a = heapq.heappop(heap)
        cur_w = ctx_weight.get(best_a, 0.0)
        if cur_w <= 0.0:
            continue
        if abs(-neg_w - cur_w) > 1e-12 * max(1.0, cur_w):
            heapq.heappush(heap, (-cur_w, best_a))
            continue
        covered_now = [p for p in ctx_paulis[best_a] if p in uncovered]
        if not covered_now:
            ctx_weight[best_a] = 0.0
            continue
        for p in covered_now:
            chosen_ctx_of[p] = best_a
            uncovered.remove(p)
            wp = active_paulis[p]
            for a2 in ctx_of[p].tolist():
                a2_int = int(a2)
                if a2_int in ctx_weight:
                    ctx_weight[a2_int] = max(0.0, ctx_weight[a2_int] - wp)
        ctx_weight[best_a] = 0.0
    designs: dict[int, list] = {}
    for i in requested:
        by_ctx: dict[int, list[tuple[int, float]]] = {}
        for p_id, coeff in selector.targets[i].items():
            a = chosen_ctx_of.get(p_id, int(selector.library.home[p_id]))
            by_ctx.setdefault(a, []).append((p_id, float(coeff)))
        frags = []
        for a in sorted(by_ctx):
            pairs = sorted(by_ctx[a], key=lambda t: t[0])
            frags.append((a, np.array([t[0] for t in pairs], dtype=np.int64), np.array([t[1] for t in pairs], dtype=float)))
        designs[i] = frags
    return designs


def _build_regroup_subproblem(selector: ReframeSelector, requested: list[int]) -> ReframeSelector:
    """Build a compact fresh FC library strictly on union_{i in requested} supp(D_i) using survivor l_inf order."""
    prob = selector.problem
    score: dict[str, float] = {}
    for i in requested:
        for lbl, coeff in prob.commutator_terms[i].items():
            v = abs(float(coeff))
            if v > score.get(lbl, 0.0):
                score[lbl] = v
    order = sorted(score, key=lambda s: (-score[s], s))
    groups = greedy_fc_groups(order, sort=False)

    class _SubProb:
        def __init__(self):
            self.n_qubits = prob.n_qubits
            self.universal_support = list(order)
            self.commutator_terms = [prob.commutator_terms[i] for i in requested]
            self.n_generators = len(requested)
            self.evaluator = prob.evaluator
            self.gradients = prob.gradients[requested]
            self.metadata = prob.metadata

        def parent_fc_groups(self):
            return groups

    sub = _SubProb()
    lib = build_context_library(sub, "linf", groups=groups)
    oracle = OracleMoments(lib, prob.evaluator.state)
    dist = np.clip(oracle.distributions_matrix().copy(), 0.0, None)
    dist /= dist.sum(axis=1, keepdims=True)
    base = build_fragment_problems(sub, lib, oracle, "II-0")
    split = build_fragment_problems(sub, lib, oracle, "II-A")
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in split]
    sub_sel = ReframeSelector(sub, lib, dist, base, coords, None, cap=selector.cap)
    sub_sel.floor = selector.floor
    return sub_sel


def run_consolidated(
    selector: ReframeSelector,
    rng: np.random.Generator,
    mode: str,  # "rehome", "regroup_se", "regroup_cs"
    rho: float,
    delta: float,
    *,
    prune_dead: bool = True,
) -> dict:
    """Run GS-1.0 with late-round consolidation (REHOME or REGROUP), preserving exact fresh-block validity."""
    started = time.perf_counter()
    counts = Counts(selector.n_contexts)
    covariance = DesignCovariance(selector.library, counts, None)
    M = len(selector.candidates)
    A = selector.n_contexts
    truth_abs = np.abs(selector.truth)
    top = float(truth_abs[selector.candidates].max()) if M else 0.0
    lo = {i: -float(selector.bound[i]) for i in selector.candidates}
    hi = {i: float(selector.bound[i]) for i in selector.candidates}
    survivors = list(selector.candidates)
    shots_total = 0
    r = 1
    block = 0
    block_failures = 0
    history_failures = 0
    regroup_count = 0
    rehome_count = 0
    status = None
    selected_index = None
    cap_hit = False
    stats = {"plan_seconds": 0.0, "solve_seconds": 0.0, "sample_seconds": 0.0, "interval_seconds": 0.0}
    history_by_context = None
    # Cache regrouped sub-library and its accumulated counts across consecutive rounds of identical survivor sets
    regroup_cache: dict[tuple[int, ...], tuple[ReframeSelector, Counts, DesignCovariance]] = {}

    def halfwidth(i):
        return 0.5 * (hi[i] - lo[i])

    def check_cert(surv):
        if len(surv) == 1:
            return surv[0]
        if rho <= 0.0:
            return None
        mags = {i: magnitude_interval(lo[i], hi[i]) for i in surv}
        best = max(surv, key=lambda i: (mags[i][0], -i))
        ceiling = max(mags[i][1] for i in surv)
        return best if mags[best][0] >= (1.0 - rho) * ceiling else None

    decided = check_cert(survivors)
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
        block += 1

        use_regroup = mode in ("regroup_se", "regroup_cs") and r >= 2 and len(survivors) <= max(16, M // 4)
        sub_counts = None
        if use_regroup:
            regroup_count += 1
            req_key = tuple(requested)
            if req_key not in regroup_cache:
                regroup_cache.clear()  # 1-entry cap: evict superseded larger-survivor sub-libraries
                sub_sel = _build_regroup_subproblem(selector, requested)
                sc = Counts(sub_sel.n_contexts)
                scov = DesignCovariance(sub_sel.library, sc, None)
                regroup_cache[req_key] = (sub_sel, sc, scov)
            sub_sel, sub_counts, sub_cov = regroup_cache[req_key]
            sub_method = "FC_SE_CS_DATA" if mode == "regroup_cs" else "FC_SE"
            sub_req = list(range(len(requested)))
            sub_designs, sub_plan, _, _ = sub_sel._plan(sub_method, sub_req, epsilon, sub_cov, stats, split_mode="convex")
            active_lib = sub_sel.library
            active_dist = sub_sel.dist
            designs = {requested[k]: sub_designs[k] for k in sub_req}
            plan = sub_plan
            n_ctx_blk = sub_sel.n_contexts
            residuals = {requested[k]: sub_sel._residual(k, sub_designs[k]) for k in sub_req}
        else:
            active_lib = selector.library
            active_dist = selector.dist
            n_ctx_blk = selector.n_contexts
            if mode == "rehome" and r >= 2 and len(survivors) < M // 2:
                rehome_count += 1
                designs = _rehome_designs(selector, requested)
                sig = np.zeros((len(requested), selector.n_contexts))
                for row, i in enumerate(requested):
                    for a, p, x in designs[i]:
                        sig[row, a] = math.sqrt(max(float(x @ covariance(a, p) @ x), 0.0))
                plan = allocate(sig, epsilon)
                fixed_designs, fixed_plan, fixed_cost, _ = selector._plan("FC_SE", requested, epsilon, covariance, stats)
                rehome_used = {a for frags in designs.values() for a, _, _ in frags}
                if rounded_total(plan, selector.floor, rehome_used) >= fixed_cost:
                    designs, plan = fixed_designs, fixed_plan
            elif mode == "regroup_cs":
                designs, plan, _, _ = selector._plan("FC_SE_CS_DATA", requested, epsilon, covariance, stats, split_mode="convex")
            else:
                designs, plan, _, _ = selector._plan("FC_SE", requested, epsilon, covariance, stats)
            residuals = {i: selector._residual(i, designs[i]) for i in requested}

        used_ctx = {a for frags in designs.values() for a, _, _ in frags}
        active = np.array(sorted(set(np.flatnonzero(plan > 1e-9).tolist()) | used_ctx), dtype=np.int64)
        active_set = set(active.tolist())
        q = np.zeros(n_ctx_blk, dtype=np.int64)
        k = 0
        while True:
            q[:] = 0
            q[active] = np.maximum(selector.floor, np.ceil(plan[active] / (2.0 ** k) - 1e-9)).astype(np.int64)
            if q.sum() < max(FIRST_CHECK, 2 * selector.floor * int(active.size)) or (q[active] == selector.floor).all():
                break
            k += 1

        by_context = selector._by_context(designs)
        cached_live_count = len(requested)
        live_by_context = by_context
        blk = Counts(n_ctx_blk)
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
            if sample_ctx.size:
                draws = rng.multinomial(add[sample_ctx], active_dist[sample_ctx])
                blk.add(sample_ctx, draws)
                if use_regroup and sub_counts is not None:
                    sub_counts.add(sample_ctx, draws)
                else:
                    counts.add(sample_ctx, draws)
            shots_total += increment
            eta = (delta * 0.5) / (M * block * (block + 1) * ell * (ell + 1))
            moments = fragment_moments(blk, active_lib, live_by_context)
            conflict = False
            for i in eval_req:
                items = [(a, moments[(i, a)]) for a, _, _ in designs[i]]
                interval = bernstein_interval(
                    [m[1][0] for m in items], [m[1][1] for m in items],
                    [m[1][2] for m in items], [m[1][3] for m in items],
                    eta, len(items), 0.0, residuals[i],
                )
                if not (interval[0] - CONFLICT_TOLERANCE <= selector.truth[i] <= interval[1] + CONFLICT_TOLERANCE):
                    block_failures += 1
                lo[i], hi[i] = max(lo[i], interval[0]), min(hi[i], interval[1])
                if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                    conflict = True
                    break

            if not conflict and not use_regroup:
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
                for i in survivors:
                    unmeasured = float(selector.x0_l1_total[i]) - measured_l1[i]
                    hlo, hhi = accum_lo[i] - unmeasured, accum_hi[i] + unmeasured
                    if not (hlo - CONFLICT_TOLERANCE <= selector.truth[i] <= hhi + CONFLICT_TOLERANCE):
                        history_failures += 1
                    lo[i], hi[i] = max(lo[i], hlo), min(hi[i], hhi)
                    if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                        conflict = True
                        break

            if conflict:
                status = "interval_conflict"
                stop_block = True
                break
            for i in survivors:
                if lo[i] > hi[i]:
                    mid = 0.5 * (lo[i] + hi[i])
                    lo[i] = hi[i] = mid
            best_lower = max(magnitude_interval(lo[i], hi[i])[0] for i in survivors)
            new_survivors = [i for i in survivors if magnitude_interval(lo[i], hi[i])[1] >= best_lower]
            if len(new_survivors) < len(survivors):
                survivors = new_survivors
                history_by_context = None
            decided = check_cert(survivors)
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
        "mode": mode, "status": status, "selected_index": selected_index, "rho_good": rho_good,
        "selection_shots": int(shots_total), "n_blocks": block, "rounds_reached": r,
        "regroup_count": regroup_count, "rehome_count": rehome_count,
        "block_failures": block_failures, "history_failures": history_failures,
        "cap_hit": cap_hit, "prune_dead": prune_dead, "wall_seconds": round(time.perf_counter() - started, 3),
    }


_SEL_CACHE: dict[str, ReframeSelector] = {}


def _worker_chunk(state_id: str, setting_id: str, mode: str, start: int, count: int) -> dict:
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    if state_id not in _SEL_CACHE:
        _SEL_CACHE.clear()  # 1-state cap: prevents holding two 16q CAS selectors simultaneously
        case = reframe_run.case_of(state_id, protocol)
        cap = 1e11 if "cas" in state_id else 1e10
        sel, _, _ = reframe_run.build(case, cap, grouping="fc_linf", need_prior=False)
        _SEL_CACHE[state_id] = sel
    sel = _SEL_CACHE[state_id]
    rho = reframe_run.SETTINGS[setting_id]
    tasks = reframe_run.task_list(
        protocol, "x", state_id, "FC_SE", count, start,
        setting_id=setting_id, restart_ratio=0.0, batch_fix=True, prune_dead=True,
    )
    recs = [run_consolidated(sel, np.random.default_rng(t["seed"]), mode, rho, 0.05, prune_dead=True) for t in tasks]
    return {
        "key": f"{state_id}__{setting_id}__{mode}__{start}_{count}",
        "state_id": state_id, "setting_id": setting_id, "mode": mode, "start": start, "count": count,
        "shots": [r["selection_shots"] for r in recs],
        "mean_shots": float(np.mean([r["selection_shots"] for r in recs])),
        "cert": sum(int(r["status"] == "certified") for r in recs),
        "wrong": sum(int(r["status"] == "certified" and not r["rho_good"]) for r in recs),
        "block_failures": sum(int(r["block_failures"]) for r in recs),
        "regroup_mean": float(np.mean([r["regroup_count"] for r in recs])),
        "rehome_mean": float(np.mean([r["rehome_count"] for r in recs])),
        "wall_mean_s": float(np.mean([r["wall_seconds"] for r in recs])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--settings", nargs="+", default=["strict", "rho010"])
    ap.add_argument("--modes", nargs="+", default=["rehome", "regroup_se", "regroup_cs"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"]: r for r in json.loads(args.out.read_text())} if args.out.exists() else {}
    jobs = []
    for st in args.states:
        for sid in args.settings:
            for mode in args.modes:
                for s0 in range(0, args.trials, args.chunk):
                    cnt = min(args.chunk, args.trials - s0)
                    key = f"{st}__{sid}__{mode}__{s0}_{cnt}"
                    if key not in done:
                        jobs.append((st, sid, mode, s0, cnt))
    print(f"[pilot2] submitting {len(jobs)} resumable {args.chunk}-trial chunks across {args.workers} workers", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_worker_chunk, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            done[rec["key"]] = rec
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(done.values()), indent=2))
            tmp.replace(args.out)
            print(f"[pilot2 {k}/{len(futs)}] {rec['key']:44s} mean={rec['mean_shots']:.3e} cert={rec['cert']}/{rec['count']} rehome={rec['rehome_mean']:.1f} reg={rec['regroup_mean']:.1f} wall={rec['wall_mean_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
