#!/usr/bin/env python3
"""Stage 1B companion checks:
  Check A (--check noise): Exact Pauli-twirled CZ depolarizing bias, dimensionless
      relative-gap erosion, and ranking-flip sweep via src/noise.py across matched
      pool l_infinity-ordered 0-CZ qwc_linf, b=2,4 block-commuting, and full fc_linf,
      plus finite-sample noisy ReframeSelector MC (logging certified/unresolved/
      interval_conflict/history_failures across p2 in {0, 1e-4, 1e-3, 3e-3},
      including tight-gap LiH_r16_ADAPT4 at rho=0.1 and noiseless prior under noise).
  Check B (--check prpl_unc): 2-state LiH (LiH_r30_HF, LiH_r16_ADAPT2) convex vs.
      unconstrained coefficient splitting under strictly data-only 24-scale stitched
      PrPl-EB (pilot_c_betting_gk.py, prior_cov never enters CIs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import reframe_run  # noqa: E402
from clifford import complete_generators, independent_subset, synthesise_measurement_circuit  # noqa: E402
from contexts import (  # noqa: E402
    Context,
    ContextLibrary,
    coefficient_linf,
    contiguous_blocks,
    library_labels,
)
from design import build_fragment_problems  # noqa: E402
from noise import NoisyMoments, damping  # noqa: E402
from pilot_c_betting_gk import run_prpl_eb  # noqa: E402
from reframe import ReframeSelector, TIE_TOLERANCE  # noqa: E402
from sampler import OracleMoments  # noqa: E402
from step4_learned_designs import load_problem, setup  # noqa: E402
from step5_external_baselines import block_setup  # noqa: E402
from symplectic import commutes_with_all, masks_from_xz, pack, popcount, unpack, xz_from_labels, xz_from_masks  # noqa: E402


NOISE_STATES = [
    "H4_a1_ADAPT3",
    "H4_a2_ADAPT2",
    "LiH_r16_HF",
    "LiH_r16_ADAPT2",
    "LiH_r16_ADAPT4",
    "LiH_r30_HF",
]

P2_GRID = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
MC_SPECS = [
    ("H4_a1_ADAPT3", 0.0, False),
    ("LiH_r16_HF", 0.0, False),
    ("LiH_r16_ADAPT4", 0.1, True),
]
MC_P2_GRID = [0.0, 1e-4, 1e-3, 3e-3]
PRPL_STATES = ["LiH_r30_HF", "LiH_r16_ADAPT2"]


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _linf_block_library(problem, block_size: int) -> ContextLibrary:
    """Build pool l_infinity-ordered AND l_infinity-completed block-commuting context library."""
    labels, n_required = library_labels(problem, ())
    n = problem.n_qubits
    blocks = contiguous_blocks(n, block_size)
    linf_w = coefficient_linf(problem, len(labels))
    idx_of = {lbl: i for i, lbl in enumerate(labels)}

    # 1) Greedy first-fit block-commuting groups in decreasing pool l_infinity order
    order_idx = np.lexsort((np.arange(len(labels)), -linf_w))
    order_labels = [labels[int(i)] for i in order_idx]
    ox, oz = xz_from_labels(order_labels)
    oxm, ozm = masks_from_xz(ox, oz)
    bit_w = np.int64(1) << (n - 1 - np.arange(n, dtype=np.int64))
    block_masks = [int(bit_w[list(b)].sum()) for b in blocks]
    groups: list[list[str]] = []
    placed_x = np.empty(len(order_labels), dtype=np.int64)
    placed_z = np.empty(len(order_labels), dtype=np.int64)
    placed_group = np.empty(len(order_labels), dtype=np.int64)
    for k, (label, xi, zi) in enumerate(zip(order_labels, oxm, ozm)):
        target = len(groups)
        if k:
            form = (xi & placed_z[:k]) ^ (zi & placed_x[:k])
            anti = np.zeros(k, dtype=bool)
            for mask in block_masks:
                anti |= (popcount(form & mask) & 1).astype(bool)
            if anti.any():
                blocked = np.bincount(placed_group[:k][anti], minlength=len(groups)) > 0
                free = np.flatnonzero(~blocked)
                target = int(free[0]) if free.size else len(groups)
            else:
                target = 0
        if target == len(groups):
            groups.append([])
        groups[target].append(label)
        placed_x[k], placed_z[k], placed_group[k] = xi, zi, target

    # 2) Per-block l_infinity completion preferences (unique non-identity local Paulis in decreasing max l_inf)
    block_prefs: list[np.ndarray | None] = []
    for blk in blocks:
        b = len(blk)
        local_w: dict[str, float] = {}
        for lbl, w in zip(order_labels, linf_w[order_idx]):
            sub = "".join(lbl[q] for q in blk)
            if set(sub) != {"I"} and sub not in local_w:
                local_w[sub] = float(w)
        if local_w:
            pref_labels = list(local_w.keys())  # already in decreasing linf order
            block_prefs.append(pack(*masks_from_xz(*xz_from_labels(pref_labels)), b))
        else:
            block_prefs.append(None)

    # 3) Complete each group block-locally using l_infinity preference and synthesize circuits
    x, z = xz_from_labels(labels)
    xmask, zmask = masks_from_xz(x, z)
    home = np.full(len(labels), -1, dtype=np.int64)
    for alpha, grp in enumerate(groups):
        home[[idx_of[p] for p in grp]] = alpha

    contexts = []
    for alpha, grp in enumerate(groups):
        home_members = np.sort(np.array([idx_of[p] for p in grp], dtype=np.int64))
        generators: list[int] = []
        parent_rank = 0
        from_lib = 0
        for blk, pref in zip(blocks, block_prefs):
            b = len(blk)
            local = [s for s in dict.fromkeys("".join(lbl[q] for q in blk) for lbl in grp) if set(s) != {"I"}]
            base: list[int] = []
            if local:
                vecs = pack(*masks_from_xz(*xz_from_labels(local)), b)
                base = [int(vecs[p]) for p in independent_subset(vecs)]
            parent_rank += len(base)
            base, added = complete_generators(base, b, pref)
            from_lib += added
            for g in base:
                xl, zl = xz_from_masks(*unpack(np.int64(g), b), b)
                xb = np.zeros(n, dtype=bool)
                zb = np.zeros(n, dtype=bool)
                xb[blk], zb[blk] = xl[0], zl[0]
                generators.append(int(pack(*masks_from_xz(xb, zb), n)[0]))
        circuit = synthesise_measurement_circuit(generators, n)
        gx, gz = unpack(np.array(generators, dtype=np.int64), n)
        members = np.flatnonzero(commutes_with_all(xmask, zmask, gx, gz))
        if not np.isin(home_members, members).all():
            raise AssertionError(f"block context {alpha} does not measure its own home members")
        member_zmask, member_sign = circuit.diagonal_images(x[members], z[members])
        contexts.append(
            Context(
                index=alpha,
                home_members=home_members,
                generators=np.array(generators, dtype=np.int64),
                parent_rank=parent_rank,
                completed_from_library=from_lib,
                circuit=circuit,
                members=members,
                member_zmask=member_zmask,
                member_sign=member_sign,
            )
        )
    return ContextLibrary(
        n_qubits=n,
        labels=labels,
        n_required=n_required,
        xmask=xmask,
        zmask=zmask,
        home=home,
        contexts=contexts,
        strategy="linf",
        seed=0,
    )


def _exact_noisy_gradients(problem, library, ideal_means: list[np.ndarray], p2: float, pr: float) -> np.ndarray:
    """Compute exact analytical noisy gradients g'_i under Pauli-twirled CZ depolarizing (p2) + readout (pr)."""
    noisy_pauli = np.zeros(library.n_required, dtype=float)
    for alpha, ctx in enumerate(library.contexts):
        if ctx.home_members.size == 0:
            continue
        damp = damping(ctx.circuit, p2, pr) if (p2 > 0.0 or pr > 0.0) else None
        pos = ctx.positions(ctx.home_members)
        zmasks = ctx.member_zmask[pos]
        signs = ctx.member_sign[pos]
        vals = ideal_means[alpha][zmasks] * signs
        if damp is not None:
            vals = vals * damp[zmasks]
        noisy_pauli[ctx.home_members] = vals

    label_to_idx = {lbl: idx for idx, lbl in enumerate(library.labels[: library.n_required])}
    M = len(problem.gradients)
    g_noisy = np.zeros(M, dtype=float)
    for i, terms in enumerate(problem.commutator_terms):
        acc = 0.0
        for lbl, coeff in terms.items():
            if set(lbl) == {"I"}:
                acc += coeff
            else:
                acc += coeff * noisy_pauli[label_to_idx[lbl]]
        g_noisy[i] = acc
    return g_noisy


def _build_family(case: str, family: str):
    if family == "fc_linf":
        problem, library, oracle, _, base, coords = setup(case, "linf", "linf")
    else:
        problem = load_problem(case)
        if family == "qwc_linf":
            sh = block_setup(problem, 1, splitting=True, qwc_order="linf")
            library, oracle, base, coords = sh["library"], sh["oracle"], sh["base"], sh["coords"]
        elif family in ("block2_linf", "block4_linf"):
            bsize = 2 if family == "block2_linf" else 4
            library = _linf_block_library(problem, bsize)
            oracle = OracleMoments(library, problem.evaluator.state)
            base = build_fragment_problems(problem, library, oracle, "II-0")
            ref = build_fragment_problems(problem, library, oracle, "II-A")
            coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in ref]
        else:
            raise ValueError(family)
    return problem, library, oracle, base, coords


def run_noise_det_worker(state_id: str, p2_grid: list[float]) -> dict:
    """Deterministic exact analytical Pauli-twirled bias & relative-gap erosion sweep."""
    t0 = time.perf_counter()
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    families = ("qwc_linf", "block2_linf", "block4_linf", "fc_linf")
    out: dict = {"state_id": state_id, "case": case, "families": {}}

    for fam in families:
        problem, library, oracle, _, _ = _build_family(case, fam)
        truth = np.asarray(problem.gradients, dtype=float)
        cands = [i for i, t in enumerate(problem.commutator_terms) if len(t) > 0]
        truth_abs = np.abs(truth)
        order = sorted(cands, key=lambda i: (-truth_abs[i], i))
        star, runner = order[0], order[1]
        g_star = float(truth_abs[star])
        g_run = float(truth_abs[runner])
        delta_gap = g_star - g_run
        rel_gap = delta_gap / g_star
        cz = library.two_qubit_counts()
        ideal_means = [oracle.group_means(a) for a in range(library.n_contexts)]

        g0 = _exact_noisy_gradients(problem, library, ideal_means, 0.0, 0.0)
        err0 = float(np.max(np.abs(g0 - truth)))
        if err0 > 1e-10:
            raise RuntimeError(f"p2=0 gradient mismatch on {state_id}/{fam}: {err0:.3e}")

        sweep = []
        p2_erode_half_gap = None
        p2_flip_exact = None
        p2_flip_rho010 = None
        for p2 in p2_grid:
            gn = _exact_noisy_gradients(problem, library, ideal_means, p2, 0.0)
            gn_abs = np.abs(gn)
            d_star = float(gn_abs[star] / g_star)
            uniform_shrink = 1.0 - d_star
            # Dimensionless relative-gap erosion: max_{j: |g_j| < |g_*|-tol} ((d_j/d_* - 1)*|g_j| / (|g_*| - |g_j|))
            # Identically 0 under uniform damping; >= 1 iff differential damping inverts the exact ranking!
            rel_erosion = 0.0
            for j in cands:
                gap_j = g_star - float(truth_abs[j])
                if gap_j <= TIE_TOLERANCE:
                    continue
                if truth_abs[j] <= 1e-15:
                    continue
                d_j = float(gn_abs[j] / truth_abs[j])
                erode_j = ((d_j / max(d_star, 1e-30)) - 1.0) * float(truth_abs[j]) / gap_j
                if erode_j > rel_erosion:
                    rel_erosion = erode_j
            best_noisy = max(cands, key=lambda i: (gn_abs[i], -i))
            exact_match = bool(truth_abs[best_noisy] >= g_star - TIE_TOLERANCE)
            rho010_good = bool(truth_abs[best_noisy] >= 0.9 * g_star - TIE_TOLERANCE)
            noisy_rel_gap = float((gn_abs[star] - max(gn_abs[j] for j in cands if j != star)) / max(gn_abs[star], 1e-30))
            if p2 > 0.0:
                if p2_erode_half_gap is None and rel_erosion >= 0.5:
                    p2_erode_half_gap = p2
                if p2_flip_exact is None and not exact_match:
                    p2_flip_exact = p2
                if p2_flip_rho010 is None and not rho010_good:
                    p2_flip_rho010 = p2
            sweep.append({
                "p2": p2,
                "d_star": round(d_star, 6),
                "uniform_shrink": round(uniform_shrink, 6),
                "shot_inflation_1_over_d2": round(1.0 / max(d_star * d_star, 1e-30), 4),
                "rel_gap_erosion": round(rel_erosion, 6),
                "noisy_rel_gap": round(noisy_rel_gap, 6),
                "exact_match": exact_match,
                "rho010_good": rho010_good,
            })

        gn_ro = _exact_noisy_gradients(problem, library, ideal_means, 1e-3, 1e-2)
        best_ro = max(cands, key=lambda i: (abs(gn_ro[i]), -i))
        ro_check = {
            "p2": 1e-3,
            "pr": 1e-2,
            "d_star": round(float(abs(gn_ro[star]) / g_star), 6),
            "exact_match": bool(truth_abs[best_ro] >= g_star - TIE_TOLERANCE),
            "rho010_good": bool(truth_abs[best_ro] >= 0.9 * g_star - TIE_TOLERANCE),
        }

        out["families"][fam] = {
            "n_contexts": int(library.n_contexts),
            "cz_mean": round(float(cz.mean()), 2),
            "cz_max": int(cz.max()),
            "g_star": round(g_star, 6),
            "delta_gap": round(delta_gap, 6),
            "rel_gap": round(rel_gap, 6),
            "p2_erode_half_gap": p2_erode_half_gap,
            "p2_flip_exact": p2_flip_exact,
            "p2_flip_rho010": p2_flip_rho010,
            "sweep": sweep,
            "readout_p2_1e3_pr_1e2": ro_check,
        }

    out["wall_s"] = round(time.perf_counter() - t0, 2)
    return out


_MC_CACHE: dict[tuple[str, str, float], tuple[ReframeSelector, np.ndarray, float]] = {}


def _get_noisy_sel(state_id: str, fam: str, p2: float):
    ck = (state_id, fam, p2)
    if ck not in _MC_CACHE:
        _MC_CACHE.clear()  # 1-entry cap to keep worker RSS bounded
        protocol = json.loads(reframe_run.PROTOCOL.read_text())
        case = reframe_run.case_of(state_id, protocol)
        problem, library, oracle, base, coords = _build_family(case, fam)
        from classical_prior import sparse_state_for_case
        c_state, _ = sparse_state_for_case(case)
        prior_mom = OracleMoments(library, c_state)
        for a in range(library.n_contexts):
            prior_mom.group_means(a)
        if p2 > 0.0:
            mom = NoisyMoments(library, problem.evaluator.state, two_qubit_error=p2, readout_error=0.0)
        else:
            mom = oracle
        dist = mom.distributions_matrix().copy()
        dist = np.clip(dist, 0.0, None)
        dist /= dist.sum(axis=1, keepdims=True)
        sel = ReframeSelector(problem, library, dist, base, coords, prior_mom, cap=1e10)
        truth_abs = np.abs(np.asarray(problem.gradients, dtype=float))
        g_star = float(truth_abs[sel.candidates].max())
        _MC_CACHE[ck] = (sel, truth_abs, g_star)
    return _MC_CACHE[ck]


def run_noise_mc_task(state_id: str, fam: str, p2: float, rho: float, leader_out: bool, meth: str, trial: int) -> dict:
    sel, truth_abs, g_star = _get_noisy_sel(state_id, fam, p2)
    seed = int.from_bytes(hashlib.sha256(f"noise_mc|{state_id}|{fam}|{p2}|{rho}|{meth}|{trial}".encode()).digest()[:8], "big")
    res = sel.run(
        np.random.default_rng(seed),
        meth,
        rho=rho,
        delta=0.05,
        restart_ratio=0.0,
        batch_fix=True,
        full_dominance=True,
        leader_out=leader_out,
        split_mode="convex",
        prune_dead=True,
    )
    idx = res["selected_index"]
    exact_ok = bool(idx is not None and truth_abs[idx] >= g_star - TIE_TOLERANCE)
    rho_ok = bool(idx is not None and truth_abs[idx] >= (1.0 - rho) * g_star - TIE_TOLERANCE)
    rho010_ok = bool(idx is not None and truth_abs[idx] >= 0.9 * g_star - TIE_TOLERANCE)
    return {
        "state_id": state_id,
        "family": fam,
        "p2": p2,
        "rho": rho,
        "method": meth,
        "trial": trial,
        "status": str(res["status"]),
        "selection_shots": int(res["selection_shots"]),
        "exact_ok": exact_ok,
        "rho_ok": rho_ok,
        "rho010_ok": rho010_ok,
        "block_failures": int(res.get("block_failures", 0)),
        "history_failures": int(res.get("history_failures", 0)),
        "fallback_designs": int(res.get("fallback_designs", 0)),
    }


_PRPL_SEL_CACHE: dict[str, ReframeSelector] = {}


def _get_prpl_sel(state_id: str) -> ReframeSelector:
    if state_id not in _PRPL_SEL_CACHE:
        _PRPL_SEL_CACHE.clear()
        protocol = json.loads(reframe_run.PROTOCOL.read_text())
        case = reframe_run.case_of(state_id, protocol)
        sel, _, _ = reframe_run.build(case, 1e10, grouping="fc_linf", need_prior=True)
        _PRPL_SEL_CACHE[state_id] = sel
    return _PRPL_SEL_CACHE[state_id]


def run_prpl_task(state_id: str, arm_name: str, method: str, split_mode: str, trial: int) -> dict:
    sel = _get_prpl_sel(state_id)
    seed = int.from_bytes(hashlib.sha256(f"stage1b_prpl|{state_id}|{trial}".encode()).digest()[:8], "big")
    res = run_prpl_eb(
        sel,
        np.random.default_rng(seed),
        method,
        rho=0.0,
        delta=0.05,
        leader_out=False,
        split_mode=split_mode,
        prune_dead=True,
    )
    res.update(state_id=state_id, arm=arm_name, method=method, split_mode=split_mode, trial=trial)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=("noise", "prpl_unc", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prpl-trials", type=int, default=20)
    ap.add_argument("--mc-trials", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "stage1b_checks" / "stage1b_checks.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    payload: dict = {"smoke": args.smoke, "check": args.check}

    if args.check in ("noise", "all"):
        states = ["H4_a1_ADAPT3"] if args.smoke else NOISE_STATES
        p2_grid = [0.0, 1e-4, 1e-3, 1e-2] if args.smoke else P2_GRID
        t0 = time.perf_counter()
        noise_res = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(states))) as ex:
            futs = {ex.submit(run_noise_det_worker, st, p2_grid): st for st in states}
            for fut in as_completed(futs):
                st = futs[fut]
                r = fut.result()
                noise_res[st] = r
                print(f"[noise_det] {st} done in {r['wall_s']}s", flush=True)

        # Parallel finite-sample noisy MC across workers
        mc_specs = [("H4_a1_ADAPT3", 0.0, False)] if args.smoke else MC_SPECS
        mc_p2s = [0.0, 1e-3] if args.smoke else MC_P2_GRID
        mc_fams = ("qwc_linf", "block4_linf", "fc_linf")
        mc_tr = 1 if args.smoke else args.mc_trials
        mc_tasks = []
        for st, rho, lo_flag in mc_specs:
            for fam in mc_fams:
                for p2 in mc_p2s:
                    # Run full 3-method suite (incl. convex CS & noiseless prior) on fc_linf, plus FC_SE on qwc/block4
                    meths = ("FC_SE", "FC_SE_CS_DATA", "FC_SE_CS") if fam == "fc_linf" else ("FC_SE",)
                    for meth in meths:
                        for tr in range(mc_tr):
                            mc_tasks.append((st, fam, p2, rho, lo_flag, meth, tr))

        mc_rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_noise_mc_task, *tk) for tk in mc_tasks]
            for fut in as_completed(futs):
                mc_rows.append(fut.result())

        mc_summary: dict = {}
        for st, rho, _ in mc_specs:
            mc_summary[st] = {"rho": rho, "families": {}}
            for fam in mc_fams:
                mc_summary[st]["families"][fam] = {}
                for p2 in mc_p2s:
                    pk = f"p2_{p2:g}"
                    mc_summary[st]["families"][fam][pk] = {}
                    meths = ("FC_SE", "FC_SE_CS_DATA", "FC_SE_CS") if fam == "fc_linf" else ("FC_SE",)
                    for meth in meths:
                        sub = [r for r in mc_rows if r["state_id"] == st and r["family"] == fam and r["p2"] == p2 and r["method"] == meth]
                        n_s = len(sub)
                        mc_summary[st]["families"][fam][pk][meth] = {
                            "trials": n_s,
                            "mean_shots": round(float(np.mean([r["selection_shots"] for r in sub])), 1),
                            "certified": sum(r["status"] == "certified" for r in sub),
                            "unresolved": sum(r["status"] == "unresolved" for r in sub),
                            "interval_conflict": sum(r["status"] == "interval_conflict" for r in sub),
                            "exact_rate": round(sum(r["exact_ok"] for r in sub) / n_s, 3),
                            "rho_good_rate": round(sum(r["rho_ok"] for r in sub) / n_s, 3),
                            "rho010_rate": round(sum(r["rho010_ok"] for r in sub) / n_s, 3),
                            "block_miss_trials": sum(r["block_failures"] > 0 for r in sub),
                            "history_miss_trials": sum(r["history_failures"] > 0 for r in sub),
                        }
        payload["noise"] = {
            "wall_s": round(time.perf_counter() - t0, 2),
            "states": noise_res,
            "mc_summary": mc_summary,
        }
        atomic_write_json(args.out, payload)
        print(f"[noise] ALL done in {payload['noise']['wall_s']}s ({len(mc_rows)} MC trials)", flush=True)

    if args.check in ("prpl_unc", "all"):
        states = ["H4_a1_ADAPT3"] if args.smoke else PRPL_STATES
        n_tr = 1 if args.smoke else args.prpl_trials
        arms = [
            ("FC_SE", "FC_SE", "convex"),
            ("CS_DATA_cvx", "FC_SE_CS_DATA", "convex"),
            ("CS_DATA_unc", "FC_SE_CS_DATA", "unconstrained"),
            ("CS_PRIOR_cvx", "FC_SE_CS", "convex"),
            ("CS_PRIOR_unc", "FC_SE_CS", "unconstrained"),
        ]
        t0 = time.perf_counter()
        tasks = [(st, a_name, meth, sm, tr) for st in states for a_name, meth, sm in arms for tr in range(n_tr)]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_prpl_task, *tk) for tk in tasks]
            for fut in as_completed(futs):
                rows.append(fut.result())
        summary = {}
        for st in states:
            summary[st] = {}
            for a_name, _, _ in arms:
                sub = [r for r in rows if r["state_id"] == st and r["arm"] == a_name]
                shots = [r["selection_shots"] for r in sub]
                summary[st][a_name] = {
                    "trials": len(sub),
                    "mean_shots": round(float(np.mean(shots)), 1),
                    "certified": sum(r["status"] == "certified" for r in sub),
                    "wrong": sum(not r["rho_good"] for r in sub),
                    "block_failures": sum(r["block_failures"] for r in sub),
                    "fallbacks": sum(r["fallback_designs"] for r in sub),
                    "mean_solve_s": round(float(np.mean([r["solve_seconds"] for r in sub])), 2),
                }
            s = summary[st]
            se = s["FC_SE"]["mean_shots"]
            s["ratios"] = {
                "SE_over_CS_cvx": round(se / s["CS_DATA_cvx"]["mean_shots"], 3),
                "SE_over_CS_unc": round(se / s["CS_DATA_unc"]["mean_shots"], 3),
                "unc_over_cvx_DATA": round(s["CS_DATA_unc"]["mean_shots"] / s["CS_DATA_cvx"]["mean_shots"], 3),
                "SE_over_PRIOR_cvx": round(se / s["CS_PRIOR_cvx"]["mean_shots"], 3),
                "SE_over_PRIOR_unc": round(se / s["CS_PRIOR_unc"]["mean_shots"], 3),
                "unc_over_cvx_PRIOR": round(s["CS_PRIOR_unc"]["mean_shots"] / s["CS_PRIOR_cvx"]["mean_shots"], 3),
                "PRIOR_over_DATA_cvx": round(s["CS_PRIOR_cvx"]["mean_shots"] / s["CS_DATA_cvx"]["mean_shots"], 3),
                "PRIOR_over_DATA_unc": round(s["CS_PRIOR_unc"]["mean_shots"] / s["CS_DATA_unc"]["mean_shots"], 3),
            }
            print(f"[prpl_unc] {st}: {s['ratios']}", flush=True)
        payload["prpl_unc"] = {
            "wall_s": round(time.perf_counter() - t0, 2),
            "summary": summary,
            "trials": rows,
        }
        atomic_write_json(args.out, payload)

    payload["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(args.out, payload)
    print(f"ALL DONE in {payload['total_wall_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
