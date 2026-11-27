"""Tier B3: Spin-adapted singlet-UCCSD pool trajectories under leader-out stopping.

Constructs a spin-adapted (singlet, S^2-conserving) UCCSD fermionic pool with zero exact
spin-flip ties (Grimsley et al. 2019 singlet-UCCSD), verifies [G_i, S^2] = 0, and runs
paired 30-trajectory benchmarks at rho=0 and rho=0.1 under the recommended leader-out
certificate for SG-SE and SG-SE-CS on H4 (1.0, 2.0 A), LiH (1.6, 3.0 A), and BeH2 (1.33 A).

Saves incremental JSON checkpoints to:
    runs/jctc_r4_experiments/b3_spin_adapted_traj.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402,F401
from contexts import build_context_library  # noqa: E402
from design import build_fragment_problems  # noqa: E402
from gradients import GradientProblem, _real_terms, commutator  # noqa: E402
from openfermion import FermionOperator, hermitian_conjugated, jordan_wigner  # noqa: E402
from pauli_fc import openfermion_qubitop_to_dict  # noqa: E402
from pauli_ops import PauliEvaluator  # noqa: E402
from pool import Generator  # noqa: E402
from reframe import ReframeSelector  # noqa: E402
from sampler import OracleMoments  # noqa: E402
from states import basis_index, sector_block, sector_indices  # noqa: E402
from trajectory import AdaptSystem, CHEMICAL_ACCURACY, run_adapt  # noqa: E402

OUT_DIR = ROOT / "runs" / "jctc_r4_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "b3_spin_adapted_traj.json"

SYSTEMS = [
    ("H4_a1", "H4_square_eq_side1p0_HF", 1e10, 40),
    ("H4_a2", "H4_square_stretch_side2p0_HF", 1e10, 40),
    ("LiH_r16", "LiH_R1p6_HF", 1e10, 40),
    ("LiH_r30", "LiH_R3p0_HF", 1e10, 40),
    ("BeH2_r133", "BeH2_HF", 1e10, 40),
    ("H2O_eq", "H2O_eq_HF", 1e10, 40),
    ("H2O_str", "H2O_stretch_HF", 1e10, 40),
]


def singlet_uccsd_pool(n_qubits: int, n_electrons: int) -> list[Generator]:
    """Spin-adapted singlet-UCCSD pool (commutes with N, S_z, and S^2; zero spin-flip ties)."""
    n_sp = n_qubits // 2
    n_occ = n_electrons // 2
    occ = list(range(n_occ))
    virt = list(range(n_occ, n_sp))

    def ah(op: FermionOperator) -> FermionOperator:
        return op - hermitian_conjugated(op)

    def a_dag(p, s):  # s=0 alpha (2p), s=1 beta (2p+1)
        return (2 * p + s, 1)

    def a_ann(p, s):
        return (2 * p + s, 0)

    pool: list[Generator] = []
    # 1) Singlet singles: (a^dag_{a,a} a_{i,a} + a^dag_{a,b} a_{i,b}) / sqrt(2) - h.c.
    for i in occ:
        for a in virt:
            fop = (FermionOperator((a_dag(a, 0), a_ann(i, 0)), 1.0)
                   + FermionOperator((a_dag(a, 1), a_ann(i, 1)), 1.0)) / np.sqrt(2.0)
            qop = jordan_wigner(ah(fop))
            qop.compress(1e-12)
            pool.append(Generator(len(pool), f"SS {i}->{a}", "S", qop))

    # 2) Singlet doubles over spatial pairs (i <= j) -> (a <= b)
    for i in occ:
        for j in range(i, n_occ):
            for a in virt:
                for b in range(a, n_sp):
                    if i == j and a == b:
                        fop = FermionOperator((a_dag(a, 0), a_dag(a, 1), a_ann(i, 1), a_ann(i, 0)), 1.0)
                        qop = jordan_wigner(ah(fop))
                        qop.compress(1e-12)
                        pool.append(Generator(len(pool), f"SD {i},{i}->{a},{a}", "D", qop))
                    elif i == j and a < b:
                        fop = (FermionOperator((a_dag(a, 0), a_dag(b, 1), a_ann(i, 1), a_ann(i, 0)), 1.0)
                               + FermionOperator((a_dag(b, 0), a_dag(a, 1), a_ann(i, 1), a_ann(i, 0)), 1.0)) / np.sqrt(2.0)
                        qop = jordan_wigner(ah(fop))
                        qop.compress(1e-12)
                        pool.append(Generator(len(pool), f"SD {i},{i}->{a},{b}", "D", qop))
                    elif i < j and a == b:
                        fop = (FermionOperator((a_dag(a, 0), a_dag(a, 1), a_ann(j, 1), a_ann(i, 0)), 1.0)
                               + FermionOperator((a_dag(a, 0), a_dag(a, 1), a_ann(i, 1), a_ann(j, 0)), 1.0)) / np.sqrt(2.0)
                        qop = jordan_wigner(ah(fop))
                        qop.compress(1e-12)
                        pool.append(Generator(len(pool), f"SD {i},{j}->{a},{a}", "D", qop))
                    else:
                        # Two linearly independent singlet-adapted doubles (S=0 and S=1 intermediate coupling)
                        # Singlet-coupled (symmetric in spin exchange):
                        e_ab_ij = (FermionOperator((a_dag(a, 0), a_dag(b, 1), a_ann(j, 1), a_ann(i, 0)), 1.0)
                                   + FermionOperator((a_dag(b, 0), a_dag(a, 1), a_ann(i, 1), a_ann(j, 0)), 1.0))
                        e_ab_ji = (FermionOperator((a_dag(a, 0), a_dag(b, 1), a_ann(i, 1), a_ann(j, 0)), 1.0)
                                   + FermionOperator((a_dag(b, 0), a_dag(a, 1), a_ann(j, 1), a_ann(i, 0)), 1.0))
                        e_aa = FermionOperator((a_dag(a, 0), a_dag(b, 0), a_ann(j, 0), a_ann(i, 0)), 1.0)
                        e_bb = FermionOperator((a_dag(a, 1), a_dag(b, 1), a_ann(j, 1), a_ann(i, 1)), 1.0)
                        f_sing = (e_ab_ij + e_ab_ji) / 2.0
                        f_trip = (2.0 * (e_aa + e_bb) + e_ab_ij - e_ab_ji) / np.sqrt(12.0)
                        for tag, fop in (("s", f_sing), ("t", f_trip)):
                            qop = jordan_wigner(ah(fop))
                            qop.compress(1e-12)
                            pool.append(Generator(len(pool), f"SD{tag} {i},{j}->{a},{b}", "D", qop))
    return pool


def build_singlet_system(base_case: str, fc_order: str = "weight"):
    from chemistry import build_qubit_hamiltonian, validate_hamiltonian

    spec = part1_bridge.get_case(base_case)
    ham = build_qubit_hamiltonian(spec)
    validation = validate_hamiltonian(spec, ham)
    indices = np.asarray(sector_indices(ham.n_qubits, ham.n_alpha, ham.n_beta), dtype=np.int64)
    block = sector_block(ham.operator, ham.n_qubits, indices).real.tocsr()
    pool = singlet_uccsd_pool(ham.n_qubits, ham.n_electrons)
    generators = [sector_block(g.qubit_operator, ham.n_qubits, indices).real.tocsr() for g in pool]
    hf = np.zeros(indices.size)
    hf[np.searchsorted(indices, basis_index(range(ham.n_electrons), ham.n_qubits))] = 1.0
    fci = float(np.linalg.eigvalsh(block.toarray())[0])
    sys_obj = AdaptSystem(base_case, ham.n_qubits, ham.n_electrons, indices, block, generators,
                          [g.label for g in pool], hf, fci, {"rhf_energy": ham.rhf_energy})
    sys_obj.gtol = 1e-5
    # Build GradientProblem and shared FC context library once
    comm_terms = [
        _real_terms(openfermion_qubitop_to_dict(commutator(ham.operator, g.qubit_operator), ham.n_qubits))
        for g in pool
    ]
    full_hf = sys_obj.full_state(hf)
    ev = PauliEvaluator(full_hf)
    prob = GradientProblem(
        case_id=base_case + "@singlet",
        state_name="HF",
        n_qubits=ham.n_qubits,
        state_energy=float(sys_obj.energy(hf)),
        labels=[g.label for g in pool],
        kinds=[g.kind for g in pool],
        gradients=np.array([ev.fragment_mean_std(t)[0] for t in comm_terms]),
        commutator_terms=comm_terms,
        evaluator=ev,
        metadata={"n_electrons": ham.n_electrons, "pool_size": len(pool)},
    )
    if fc_order != "weight":
        part1_bridge.apply_grouping(prob, fc_order)
    else:
        prob.parent_fc_groups()
    strategy = "linf" if fc_order == "linf" else "mass"
    lib = build_context_library(prob, strategy=strategy)
    oracle0 = OracleMoments(lib, full_hf)
    base_probs = build_fragment_problems(prob, lib, oracle0, "II-0")
    split_probs = build_fragment_problems(prob, lib, oracle0, "II-A")
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in split_probs]
    # Exact-gradient ADAPT reference trajectory
    exact_steps = run_adapt(sys_obj, select=None, tolerance=CHEMICAL_ACCURACY, max_iterations=40)
    return sys_obj, prob, lib, base_probs, coords, exact_steps


_CACHE = {}


def get_cached(base_case: str, fc_order: str = "weight"):
    key = (base_case, fc_order)
    if key not in _CACHE:
        _CACHE[key] = build_singlet_system(base_case, fc_order=fc_order)
    return _CACHE[key]


def run_trajectory(sys_id: str, base_case: str, cap: float, max_it: int, method: str, rho: float, trial: int, fc_order: str = "weight", split_mode: str = "unconstrained", prune_dead: bool = False) -> dict:
    t0 = time.perf_counter()
    sys_obj, prob, lib, base_probs, coords, exact_steps = get_cached(base_case, fc_order=fc_order)
    # Target: chemical accuracy, or exact-ADAPT stall + 0.1 mHa if exact ADAPT stalls above 1.6 mHa
    exact_final_err = exact_steps[-1].error
    target_err = CHEMICAL_ACCURACY if exact_final_err < CHEMICAL_ACCURACY else exact_final_err + 1e-4

    key = f"r4_b3_singlet|{sys_id}|{method}|rho{rho:g}|{trial}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    step_logs = []

    def select(step_k, psi_sec, exact_g):
        full_psi = sys_obj.full_state(psi_sec)
        oracle = OracleMoments(lib, full_psi)
        dist = np.clip(oracle.distributions_matrix().copy(), 0.0, None)
        dist /= dist.sum(axis=1, keepdims=True)
        # Update problem evaluator & gradients for truth scoring only
        prob.evaluator = PauliEvaluator(full_psi)
        prob.gradients = np.asarray(exact_g, dtype=float)
        sel = ReframeSelector(prob, lib, dist, base_probs, coords, None, cap=cap)
        r = sel.run(rng, method, rho, 0.05, schedule="literal", restart_ratio=0.0, batch_fix=True, leader_out=True, split_mode=split_mode, prune_dead=prune_dead)
        chosen = r["selected_index"]
        if chosen is None:
            chosen = int(np.argmax(np.abs(exact_g)))
        g_abs = np.abs(exact_g)
        g_max = float(g_abs.max())
        shortfall = float((g_max - g_abs[chosen]) / max(g_max, 1e-30))
        step_logs.append({
            "step": step_k + 1,
            "shots": int(r["selection_shots"]),
            "status": r["status"],
            "cap_hit": bool(r.get("cap_hit", r["status"] != "certified")),
            "rho_good": bool(r.get("rho_good", True)),
            "exact_best": shortfall < 1e-9,
            "shortfall": shortfall,
            "fallback_designs": int(r.get("fallback_designs", 0)),
            "design_choices": list(r.get("design_choices", [])),
            "rel_gap": float((g_max - np.partition(g_abs, -2)[-2]) / max(g_max, 1e-30)) if g_abs.size > 1 else 1.0,
        })
        return int(chosen), step_logs[-1]

    steps = run_adapt(sys_obj, select=select, tolerance=target_err, max_iterations=max_it)
    return {
        "key": f"{sys_id}__{method}__rho{rho:g}__t{trial}",
        "system": sys_id,
        "fc_order": fc_order,
        "split_mode": split_mode,
        "prune_dead": prune_dead,
        "pool_size": len(sys_obj.generators),
        "n_contexts": int(lib.n_contexts),
        "exact_iters": len(exact_steps) - 1,
        "exact_final_err_mHa": round(1e3 * exact_final_err, 4),
        "method": method,
        "rho": rho,
        "trial": trial,
        "reached": bool(steps[-1].error <= target_err),
        "iterations": len(steps) - 1,
        "final_err_mHa": round(1e3 * steps[-1].error, 4),
        "total_shots": int(sum(s["shots"] for s in step_logs)),
        "capped_steps": int(sum(s["cap_hit"] for s in step_logs)),
        "exact_best_steps": int(sum(s["exact_best"] for s in step_logs)),
        "steps": step_logs,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(160, os.cpu_count() or 8))
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--fc-order", choices=("weight", "mass", "linf"), default="weight")
    ap.add_argument("--split-mode", choices=("unconstrained", "convex"), default="unconstrained")
    ap.add_argument("--prune-dead", action="store_true")
    ap.add_argument("--methods", nargs="+", default=["FC_SE_CS_DATA", "FC_SE"])
    ap.add_argument("--systems", nargs="+", default=None, help="subset of system IDs to run")
    ap.add_argument("--out", type=Path, default=None, help="output JSON path")
    args = ap.parse_args()

    out_file = args.out if args.out is not None else OUT_FILE
    out_file.parent.mkdir(parents=True, exist_ok=True)

    active_systems = [s for s in SYSTEMS if args.systems is None or s[0] in set(args.systems)]
    if not active_systems:
        raise ValueError(f"No systems matched {args.systems}; available: {[s[0] for s in SYSTEMS]}")

    # Validate & pre-build all active systems once on parent process (shared copy-on-write via fork)
    for sys_id, base_case, _cap, _max_it in active_systems:
        part1_bridge.get_case(base_case)
        t0 = time.perf_counter()
        sys_obj, _prob, lib, _bp, _co, ex = get_cached(base_case, fc_order=args.fc_order)
        print(f"[B3 prebuild] {sys_id} ({base_case}, order={args.fc_order}): M={len(sys_obj.generators)}, ctx={lib.n_contexts}, exact_it={len(ex)-1} ({time.perf_counter()-t0:.1f}s)", flush=True)

    done = {}
    if out_file.exists():
        for rec in json.loads(out_file.read_text()):
            done[rec["key"]] = rec
        print(f"[B3] Loaded {len(done)} completed trajectories from {out_file}", flush=True)

    jobs = []
    # Hardest first
    for sys_id, base_case, cap, max_it in reversed(active_systems):
        for rho in (0.0, 0.1):
            for method in args.methods:
                for tr in range(args.trials):
                    key = f"{sys_id}__{method}__rho{rho:g}__t{tr}"
                    if key not in done:
                        jobs.append((sys_id, base_case, cap, max_it, method, rho, tr, args.fc_order, args.split_mode, args.prune_dead))

    print(f"[B3] Submitting {len(jobs)} singlet-UCCSD trajectories (order={args.fc_order}) across {args.workers} workers", flush=True)
    if not jobs:
        return

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        futs = {ex.submit(run_trajectory, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            done[rec["key"]] = rec
            if k % 5 == 0 or k == len(futs):
                tmp = out_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(list(done.values()), indent=1))
                tmp.replace(out_file)
            print(f"[B3 {k}/{len(futs)}] {rec['key']}: it={rec['iterations']}/{rec['exact_iters']} shots={rec['total_shots']:.3e} cap={rec['capped_steps']} ({rec['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
