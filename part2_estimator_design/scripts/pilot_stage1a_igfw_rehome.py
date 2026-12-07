#!/usr/bin/env python3
"""Stage 1A Compute Pilots 1A (IG-SE-ALT / IG-SE-FW) and 2 (REHOME-n / REHOME-cov).

Pilot 1A (P0-1 baseline parity — per-gradient overlapping-group splitting):
  Runs IG_SE (baseline), IG_SE_ALT (closed-form shot-proportional convex splitting),
  and IG_SE_FW (alternating covariance-aware simplex Frank-Wolfe convex splitting)
  on the IDENTICAL Crawford coefficient-ordered per-gradient FC library
  (`individual_mass`), defaulting to per-gradient |a_{ij}|-ordered Clifford completion
  (`completion="arm_coeff"`, the exact single-gradient analog of SG's `fc_linf`
  completion in SI Sec. S2, with `completion="canonical"` also supported for direct
  bit-for-bit parity checks against `reframe_run.individual_setup`). Each gradient i
  is restricted strictly to its own private context slice C_i = [arm_start[i], arm_end[i])
  (zero cross-gradient sharing). Because private context slices are pairwise disjoint
  across gradients, Eq. (7)'s fixed-x shot allocation separates exactly by arm i
  to closed-form Neyman allocation n_alpha = (sum_{beta in C_i} sqrt(q_{i,beta}))
  * sqrt(q_{i,alpha}) / eps^2.

Pilot 2 (P0-2 Repair vs. Discovery — Round-1 active-set zero-splitting re-homing):
  Runs SG_SE (fixed x^0 baseline), REHOME_N (Round-1 dual-start alternating
  exact-allocation + max-n_alpha single-context re-homing, w in {0,1}), and
  REHOME_COV (Round-1 dual-start alternating exact-allocation + off-diagonal
  marginal-cost single-context re-homing, w in {0,1}) on the IDENTICAL pool l_inf
  shared FC library (`fc_linf`), with strictly zero splitting.

Both pilots enforce:
  - Single-thread BLAS/OpenMP/Rust locks (OMP/OPENBLAS/MKL/FLEXIBLAS/NUMEXPR/RAYON=1)
  - Exact GS-1.0 production settings (restart_ratio=0.0, batch_fix=True,
    prune_dead=True, floor=32, growth=2.0, delta=0.05, leader_out=False)
  - Parent-build + Linux fork COW sharing of read-only distribution tables (single
    in-place dist array with fail-loud negative-probability lower-bound guard)
  - Fail-loud numerical/simplex/zero-splitting/zero-leakage assertions and explicit
    fallback counters in every output JSONL record
  - Atomic temporary-file + os.replace writes to per-state summary & JSONL files
    (crash-safe and race-free across concurrent Slurm jobs)

Usage:
  cluster/localpy.sh scripts/pilot_stage1a_igfw_rehome.py --smoke
  python scripts/pilot_stage1a_igfw_rehome.py --pilot 1a --states BeH2_r133_ADAPT4 --settings strict rho010 --trials 30 --workers 30 --out runs/reframe_pd/pilot_s1a_igfw
  python scripts/pilot_stage1a_igfw_rehome.py --pilot 2  --states H2O_cas_eq_ADAPT10 --settings strict rho010 --trials 30 --workers 12 --out runs/reframe_pd/pilot_s1a_rehome
"""
from __future__ import annotations

import os

# Enforce single-thread BLAS/OpenMP/Rust locks before importing NumPy/SciPy.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "FLEXIBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402
import reframe_run  # noqa: E402
from allocation import allocate  # noqa: E402
from clifford import complete_generators, independent_subset, synthesise_measurement_circuit  # noqa: E402
from contexts import Context, ContextLibrary, library_labels  # noqa: E402
from design import FragmentProblem  # noqa: E402
from pilot_bk_rehome_regroup import _rehome_designs  # noqa: E402
from reframe import (  # noqa: E402
    CONFLICT_TOLERANCE,
    FIRST_CHECK,
    FLOOR,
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
from symplectic import commutes_with_all, masks_from_xz, pack, unpack, xz_from_labels  # noqa: E402

PILOT_1A_METHODS = ("IG_SE", "IG_SE_ALT", "IG_SE_FW")
PILOT_2_METHODS = ("SG_SE", "REHOME_N", "REHOME_COV")
COMPLETION_MODES = ("arm_coeff", "canonical")

PILOT_1A_DEFAULT_STATES = (
    "BeH2_r133_ADAPT2",
    "BeH2_r133_ADAPT4",
    "BeH2_r133_ADAPT7",
    "BeH2_r133_ADAPT9",
    "H2O_eq_ADAPT11",
    "H2O_str_ADAPT8",
    "H2O_cas_eq_ADAPT10",
    "H2O_cas_str_ADAPT10",
)

PILOT_2_DEFAULT_STATES = (
    "LiH_r16_ADAPT4",
    "LiH_r30_ADAPT5",
    "BeH2_r133_ADAPT4",
    "H2O_eq_ADAPT11",
    "H2O_str_ADAPT8",
    "H2O_cas_eq_ADAPT10",
    "H2O_cas_str_ADAPT10",
)

OUTER_MAX_ITERS = 15
OUTER_STALL_TOL = 1e-4
OUTER_STALL_STEPS = 2
FW_INNER_STEPS = 3
SIMPLEX_PRUNE_TOL = 1e-4
FUNDED_TOL = 1e-9
DEN_TOL = 1e-30
GAMMA_BREAK_TOL = 1e-12
FEASIBILITY_TOL = 1e-9
REL_COMPARE_TOL = 1e-12
PROB_NEG_TOL = -1e-10


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _atomic_write_text(path: Path, text: str) -> None:
    """Crash-safe atomic write via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_rewrite_jsonl(path: Path, records: list[dict]) -> None:
    """Atomically write complete JSONL file (sorted by trial index)."""
    ordered = sorted(records, key=lambda r: (int(r["trial"]), str(r["task_id"])))
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in ordered)
    _atomic_write_text(path, payload)


def _load_existing_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Corrupted JSONL line {line_no} in {path}: {exc}") from exc
    return out


def _cap_for_state(state_id: str, protocol: dict) -> float:
    entry = next(s for s in protocol["fixed_states"] if s["id"] == state_id)
    return 1e11 if "cas" in entry["system"].lower() else 1e10


def _paired_seed(protocol: dict, state_id: str, setting_id: str, trial: int, base_method: str = "FC_SE") -> tuple[int, str]:
    """Return paired SHA-256 seed identical to reframe_run.task_list for `base_method`."""
    stage = reframe_run.stage_of(state_id, protocol)
    key = "|".join(map(str, [protocol["protocol_version"], stage, state_id, "UCCSD", base_method, setting_id, trial]))
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return seed, key


def _task_id(base_key: str, method: str, grouping: str, completion: str = "") -> str:
    comp_tag = f"|comp_{completion}" if completion else ""
    full_key = f"{base_key}|pilot_s1a|{method}|{grouping}{comp_tag}|restart0|batch1|prune1"
    return hashlib.sha256(full_key.encode()).hexdigest()[:20]


def _assert_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Non-finite values detected in {name}")


def _sanitize_probability_row(row: np.ndarray, ctx_idx: int) -> np.ndarray:
    """Fail-loud probability validation and in-place normalization for one context row."""
    _assert_finite_array(f"prob_row[ctx={ctx_idx}]", row)
    min_p = float(row.min())
    if min_p < PROB_NEG_TOL:
        raise RuntimeError(f"Negative probability {min_p:.3e} < {PROB_NEG_TOL:.1e} in context {ctx_idx}")
    np.maximum(row, 0.0, out=row)
    total = float(row.sum())
    if total <= 0.0 or not math.isfinite(total):
        raise RuntimeError(f"Non-positive probability sum {total:.3e} in context {ctx_idx}")
    row /= total
    return row


def _build_distributions_inplace(library: ContextLibrary, state: np.ndarray) -> np.ndarray:
    """Build single (n_contexts, 2**n) probability table in-place without redundant OracleMoments copies."""
    state_c = np.asarray(state, dtype=complex)
    n_dim = 1 << library.n_qubits
    dist = np.empty((library.n_contexts, n_dim), dtype=np.float64)
    for alpha, ctx in enumerate(library.contexts):
        p_row = np.asarray(ctx.circuit.outcome_distribution(state_c), dtype=np.float64)
        _sanitize_probability_row(p_row, alpha)
        dist[alpha] = p_row
    return dist


def _verify_convex_design(
    arm: int,
    fragments: list[tuple[int, np.ndarray, np.ndarray]],
    targets: dict[int, float],
    *,
    zero_splitting: bool = False,
    allowed_ctx_range: tuple[int, int] | None = None,
) -> float:
    """Fail-loud mathematical guard for unbiasedness, convex bounds, zero-splitting, and zero-leakage."""
    recon: dict[int, float] = {}
    ctx_count: dict[int, int] = {}
    for a, paulis, x in fragments:
        _assert_finite_array(f"x[arm={arm},ctx={a}]", x)
        if allowed_ctx_range is not None:
            lo_a, hi_a = allowed_ctx_range
            if not (lo_a <= int(a) < hi_a):
                raise AssertionError(
                    f"Cross-gradient context leakage: arm {arm} used ctx {a} outside [{lo_a}, {hi_a})"
                )
        for pid, val in zip(paulis.tolist(), x.tolist()):
            val_f = float(val)
            if val_f == 0.0:
                continue
            tgt = float(targets.get(int(pid), 0.0))
            if tgt == 0.0:
                raise AssertionError(f"Nonzero ghost weight on zero-target Pauli {pid} in arm {arm}")
            ratio = val_f / tgt
            if ratio < -1e-9 or ratio > 1.0 + 1e-9:
                raise AssertionError(f"Convex simplex violation arm={arm}, pauli={pid}: x/a={ratio:.6g}")
            recon[int(pid)] = recon.get(int(pid), 0.0) + val_f
            ctx_count[int(pid)] = ctx_count.get(int(pid), 0) + 1
    max_tgt = max((abs(v) for v in targets.values()), default=1.0)
    tol = FEASIBILITY_TOL * max(1.0, max_tgt)
    l1_res = 0.0
    for pid, tgt in targets.items():
        if tgt == 0.0:
            continue
        diff = abs(tgt - recon.get(int(pid), 0.0))
        if diff > tol:
            raise AssertionError(f"Unbiasedness violation arm={arm}, pauli={pid}: |a-sum(x)|={diff:.3e} > {tol:.3e}")
        if zero_splitting and ctx_count.get(int(pid), 0) != 1:
            raise AssertionError(
                f"Zero-splitting violation arm={arm}, pauli={pid}: assigned to {ctx_count.get(int(pid), 0)} contexts"
            )
        l1_res += diff
    return float(l1_res)


def _prune_simplex_local(p: FragmentProblem, w_raw: np.ndarray, n_loc: np.ndarray) -> np.ndarray:
    """Identical simplex tail pruning (w < 1e-4) and renormalization as ReframeSelector._plan."""
    denom = np.bincount(p._pauli_of, weights=w_raw, minlength=p.pauli_ids.size)
    d_coord = denom[p._pauli_of]
    w_pruned = np.where((d_coord > 0.0) & (w_raw >= SIMPLEX_PRUNE_TOL * d_coord), w_raw, 0.0)
    denom2 = np.bincount(p._pauli_of, weights=w_pruned, minlength=p.pauli_ids.size)
    empty = np.flatnonzero((p.pauli_target != 0.0) & (denom2 <= 0.0))
    if empty.size:
        for pi in empty.tolist():
            coords = p.pauli_coords[pi]
            best_c = int(coords[int(np.argmax(n_loc[p.coord_block[coords]]))])
            w_pruned[best_c] = 1.0
        denom2 = np.bincount(p._pauli_of, weights=w_pruned, minlength=p.pauli_ids.size)
    d2 = denom2[p._pauli_of]
    safe = d2 > 0.0
    return np.where(safe, p.pauli_target[p._pauli_of] * w_pruned / np.where(safe, d2, 1.0), 0.0)


# ==============================================================================
# Pilot 1A: Per-Gradient Overlapping-Group Splitting (IG-SE, IG-SE-ALT, IG-SE-FW)
# ==============================================================================

def _build_arm_coeff_individual_library(problem) -> tuple[ContextLibrary, list, list]:
    """Build per-gradient FC library with per-arm |a_{ij}|-ordered Clifford completion.

    Exact single-gradient analog of SG's `fc_linf` completion (SI Sec. S2):
    for each arm i, private FC groups (Crawford |a_{ij}|-ordered) are completed to n
    commuting generators using arm i's own Pauli support sorted by decreasing |a_{ij}|
    (ties by library index). Each context's `members` are restricted strictly to arm i's
    support (zero cross-gradient sharing and minimal memory footprint).
    """
    arms = problem.individual_fc_groups()
    labels, n_required = library_labels(problem)
    n = problem.n_qubits
    x, z = xz_from_labels(labels)
    xmask, zmask = masks_from_xz(x, z)
    packed = pack(xmask, zmask, n)
    index = {label: pos for pos, label in enumerate(labels)}

    home = np.full(len(labels), -1, dtype=np.int64)
    contexts: list[Context] = []
    base = []
    coords = []
    ctx_idx = 0

    for terms, arm_groups in zip(problem.commutator_terms, arms):
        arm_pids_sorted = np.array(
            sorted(
                (index[p] for p in terms.keys()),
                key=lambda pid: (-abs(float(np.real(terms[labels[pid]]))), pid),
            ),
            dtype=np.int64,
        )
        pref_i = packed[arm_pids_sorted]
        arm_pids_asc = np.sort(arm_pids_sorted)
        arm_x = x[arm_pids_asc]
        arm_z = z[arm_pids_asc]
        arm_xm = xmask[arm_pids_asc]
        arm_zm = zmask[arm_pids_asc]

        ctx_ids, pointer, pauli_ids, x_vals = [], [0], [], []
        for group in arm_groups:
            home_members = np.sort(np.array([index[p] for p in group], dtype=np.int64))
            home[home_members] = ctx_idx
            vectors = packed[home_members]
            generators = [int(vectors[p]) for p in independent_subset(vectors)]
            parent_rank = len(generators)
            generators, from_lib = complete_generators(generators, n, pref_i)
            circuit = synthesise_measurement_circuit(generators, n)
            gx, gz = unpack(np.array(generators, dtype=np.int64), n)
            local_hits = np.flatnonzero(commutes_with_all(arm_xm, arm_zm, gx, gz))
            members = arm_pids_asc[local_hits]
            if not np.isin(home_members, members).all():
                raise AssertionError(f"Private context {ctx_idx} does not measure its own home members")
            member_zmask, member_sign = circuit.diagonal_images(arm_x[local_hits], arm_z[local_hits])
            contexts.append(
                Context(
                    index=ctx_idx,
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
            ids = np.array([index[p] for p in group], dtype=np.int64)
            coeff = np.array([float(np.real(terms[p])) for p in group], dtype=float)
            order = np.argsort(ids)
            ctx_ids.append(ctx_idx)
            ctx_idx += 1
            pauli_ids.extend(ids[order].tolist())
            x_vals.extend(coeff[order].tolist())
            pointer.append(len(x_vals))

        base.append(
            reframe_run._ArmFragments(
                np.array(x_vals, dtype=float),
                np.array(ctx_ids, dtype=np.int64),
                np.array(pointer, dtype=np.int64),
                np.array(pauli_ids, dtype=np.int64),
            )
        )
        coords.append((None, None, {index[p]: float(np.real(c)) for p, c in terms.items()}))

    library = ContextLibrary(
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
    return library, base, coords


def build_individual_overlapping(
    case: str,
    cap: float,
    *,
    completion: str = "arm_coeff",
) -> tuple[ReframeSelector, list[tuple[int, int]], list[FragmentProblem], dict]:
    """Build exact `individual_mass` IG library plus strictly private per-arm FragmentProblems."""
    if completion not in COMPLETION_MODES:
        raise ValueError(f"Unknown completion mode {completion!r}; expected one of {COMPLETION_MODES}")

    from step4_learned_designs import load_problem

    problem = load_problem(case)
    part1_bridge.apply_grouping(problem, "mass")
    if completion == "arm_coeff":
        library, base, coords = _build_arm_coeff_individual_library(problem)
        dist = _build_distributions_inplace(library, problem.evaluator.state)
    else:
        shared = reframe_run.individual_setup(problem)
        library, base, coords = shared["library"], shared["base"], shared["coords"]
        # Free OracleMoments immediately after extracting a single validated in-place dist array.
        dist = np.asarray(shared["oracle"].distributions_matrix(), dtype=np.float64)
        for alpha in range(dist.shape[0]):
            _sanitize_probability_row(dist[alpha], alpha)
        del shared
        gc.collect()

    selector = ReframeSelector(problem, library, dist, base, coords, None, cap=cap)

    # Identify disjoint private context ranges [arm_start, arm_end) and per-arm home map.
    arm_ranges: list[tuple[int, int]] = []
    arm_problems: list[FragmentProblem] = []
    identity = lambda a, p: np.eye(len(p))  # noqa: E731
    mult_sum = 0
    splittable_count = 0
    total_paulis = 0
    cursor = 0
    for i, base_frag in enumerate(base):
        n_arm_ctx = int(base_frag.ctx_ids.size)
        if n_arm_ctx == 0:
            arm_ranges.append((cursor, cursor))
            arm_problems.append(
                FragmentProblem(
                    i,
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    {},
                    np.full(library.n_library, -1, dtype=np.int64),
                    identity,
                )
            )
            continue
        c_start = int(base_frag.ctx_ids[0])
        c_end = int(base_frag.ctx_ids[-1]) + 1
        if c_start != cursor or (c_end - c_start) != n_arm_ctx:
            raise AssertionError(
                f"Non-contiguous private contexts for arm {i}: expected [{cursor}, {cursor + n_arm_ctx}), got [{c_start}, {c_end})"
            )
        cursor = c_end
        arm_ranges.append((c_start, c_end))

        home_i = np.full(library.n_library, -1, dtype=np.int64)
        for k, a in enumerate(base_frag.ctx_ids.tolist()):
            lo, hi = int(base_frag.ctx_ptr[k]), int(base_frag.ctx_ptr[k + 1])
            for pid in base_frag.coord_pauli[lo:hi].tolist():
                home_i[pid] = int(a)

        target_i = coords[i][2]
        target_set = set(target_i.keys())
        coord_ctx: list[int] = []
        coord_pauli: list[int] = []
        pauli_mult: dict[int, int] = {}
        for a in range(c_start, c_end):
            for pid in library.contexts[a].members.tolist():
                if pid in target_set:
                    coord_ctx.append(a)
                    coord_pauli.append(pid)
                    pauli_mult[pid] = pauli_mult.get(pid, 0) + 1
        for pid in target_set:
            if pauli_mult.get(pid, 0) < 1:
                raise AssertionError(f"Arm {i} Pauli {pid} not covered by any private context in [{c_start}, {c_end})")
            m_p = pauli_mult[pid]
            mult_sum += m_p
            total_paulis += 1
            if m_p > 1:
                splittable_count += 1

        fp = FragmentProblem(
            i,
            np.asarray(coord_ctx, dtype=np.int64),
            np.asarray(coord_pauli, dtype=np.int64),
            target_i,
            home_i,
            identity,
        )
        arm_problems.append(fp)

    if cursor != library.n_contexts:
        raise AssertionError(f"Arm ranges sum to {cursor}, expected {library.n_contexts}")

    meta = {
        "completion": completion,
        "n_arms": len(base),
        "n_contexts": library.n_contexts,
        "within_arm_mean_mult": float(mult_sum / max(total_paulis, 1)),
        "within_arm_frac_splittable": float(splittable_count / max(total_paulis, 1)),
    }
    return selector, arm_ranges, arm_problems, meta


def _disjoint_arm_neyman_allocate(q_frag: np.ndarray, epsilon: float) -> np.ndarray:
    """Exact closed-form Neyman allocation for one arm with disjoint private contexts.

    Solves min_{n >= 0} sum_k n_k  s.t.  sum_k q_k / n_k <= eps^2,
    giving n_k = (sum_j sqrt(q_j)) * sqrt(q_k) / eps^2 (exact by Cauchy-Schwarz).
    """
    _assert_finite_array("q_frag", q_frag)
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError(f"Invalid epsilon={epsilon}")
    q_pos = np.maximum(q_frag, 0.0)
    s = np.sqrt(q_pos)
    total_s = float(s.sum())
    if total_s <= 0.0:
        return np.zeros_like(q_pos)
    out = (total_s * s) / (epsilon * epsilon)
    _assert_finite_array("neyman_plan", out)
    return out


def _plan_ig_arm_fast(
    p: FragmentProblem,
    arm: int,
    arm_range: tuple[int, int],
    x0_frags: list[tuple[int, np.ndarray, np.ndarray]],
    targets: dict[int, float],
    epsilon: float,
    covariance: DesignCovariance,
    floor: int,
    use_fw: bool,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], np.ndarray, np.ndarray, int, str]:
    """Solve one arm's private-context splitting subproblem (exact per-arm ALT or FW).

    Returns (fragments, ctx_ids_active, shots_active, rounded_cost, choice) where
    choice in {"fixed", "optimized", "rejected_cost", "fixed_invalid"}.
    """
    fixed_ctx = np.array([a for a, _, _ in x0_frags], dtype=np.int64)
    q0 = np.array([max(float(x @ covariance(a, pids) @ x), 0.0) for a, pids, x in x0_frags], dtype=float)
    n0_local = _disjoint_arm_neyman_allocate(q0, epsilon)
    fixed_cost = int(np.maximum(floor, np.ceil(n0_local - 1e-9)).sum()) if fixed_ctx.size else 0

    if p.n_coordinates == 0 or p.ctx_ids.size <= 1:
        return x0_frags, fixed_ctx, n0_local, fixed_cost, "fixed"

    m_p = np.bincount(p._pauli_of, minlength=p.pauli_ids.size)
    if int(m_p.max(initial=0)) <= 1:
        return x0_frags, fixed_ctx, n0_local, fixed_cost, "fixed"

    p.update_blocks(covariance)
    n_local_ctx = int(p.ctx_ids.size)
    coord_lctx = p.coord_block

    def _eval_arm() -> tuple[np.ndarray, int, np.ndarray]:
        bx = p._block_matrix @ p.x
        _assert_finite_array("bx", bx)
        q_frag = np.maximum(np.add.reduceat(p.x * bx, p.ctx_ptr[:-1]), 0.0)
        n_loc = _disjoint_arm_neyman_allocate(q_frag, epsilon)
        used_mask = np.zeros(n_local_ctx, dtype=bool)
        if p.n_coordinates:
            nz = p.x != 0.0
            if nz.any():
                used_mask[coord_lctx[nz]] = True
        pos_mask = (n_loc > FUNDED_TOL) | used_mask
        c_round = int(np.maximum(floor, np.ceil(n_loc[pos_mask] - 1e-9)).sum()) if pos_mask.any() else 0
        return n_loc, c_round, bx

    best_cost = fixed_cost
    best_n_loc: np.ndarray | None = None
    best_x: np.ndarray | None = None
    m_p_f = m_p.astype(float)

    order = getattr(p, "_fw_order", None)
    if order is None:
        order = np.argsort(p._pauli_of, kind="stable")
        p._fw_order = order
        p._fw_pord = p._pauli_of[order]
        p._fw_starts = np.searchsorted(p._fw_pord, np.arange(p.pauli_ids.size))
    p_ord = p._fw_pord
    starts = p._fw_starts
    n_ord = order.size
    idx_seq = np.arange(n_ord, dtype=np.int64)
    tgt = p.pauli_target[p._pauli_of]

    for init_mode in ("home", "uniform"):
        if init_mode == "home":
            p.x = np.zeros(p.n_coordinates)
            p.x[p.reference] = p.pauli_target
        else:
            p.x = p.pauli_target[p._pauli_of] / m_p_f[p._pauli_of]
        n_cur, c_cur, bx_cur = _eval_arm()
        prev_cont: float | None = None
        stall = 0
        for _ in range(OUTER_MAX_ITERS):
            nz = p.x != 0.0
            if c_cur < best_cost and not (n_cur[coord_lctx[nz]] <= 0.0).any():
                best_cost, best_n_loc, best_x = c_cur, n_cur.copy(), p.x.copy()
            cont_cur = float(n_cur.sum())
            if prev_cont is not None and abs(cont_cur - prev_cont) <= OUTER_STALL_TOL * max(1.0, prev_cont):
                stall += 1
                if stall >= OUTER_STALL_STEPS:
                    break
            else:
                stall = 0
            prev_cont = cont_cur

            if not use_fw:
                w_raw = np.where(n_cur[coord_lctx] > FUNDED_TOL, n_cur[coord_lctx], 0.0)
                p.x = _prune_simplex_local(p, w_raw, n_cur)
            else:
                funded = n_cur[coord_lctx] > FUNDED_TOL
                inv_n = np.where(funded, 1.0 / np.where(funded, n_cur[coord_lctx], 1.0), 0.0)
                x_work = p.x.copy()
                bx_work = bx_cur.copy()
                for _ in range(FW_INNER_STEPS):
                    grad_w = np.where(funded, tgt * bx_work * inv_n, np.inf)
                    g_ord = grad_w[order]
                    g_min = np.minimum.reduceat(g_ord, starts)
                    is_min = g_ord == g_min[p_ord]
                    best_pos = np.minimum.reduceat(np.where(is_min, idx_seq, n_ord), starts)
                    finite_p = np.isfinite(g_min)
                    best_coords = order[np.minimum(best_pos, n_ord - 1)]
                    if not finite_p.all():
                        for pi in np.flatnonzero(~finite_p).tolist():
                            coords = p.pauli_coords[pi]
                            best_coords[pi] = int(coords[int(np.argmax(n_cur[coord_lctx[coords]]))])
                    v_x = np.zeros(p.n_coordinates, dtype=float)
                    v_x[best_coords] = p.pauli_target
                    d = v_x - x_work
                    bd = p._block_matrix @ d
                    num = float(np.sum((d * bx_work) * inv_n))
                    den = float(np.sum((d * bd) * inv_n))
                    gamma = float(np.clip(-num / den, 0.0, 1.0)) if den > DEN_TOL else 0.0
                    if gamma <= GAMMA_BREAK_TOL:
                        break
                    x_work = x_work + gamma * d
                    bx_work = bx_work + gamma * bd
                w_new = np.where(tgt != 0.0, np.clip(x_work / np.where(tgt != 0.0, tgt, 1.0), 0.0, 1.0), 0.0)
                p.x = _prune_simplex_local(p, w_new, n_cur)
            n_cur, c_cur, bx_cur = _eval_arm()
        nz = p.x != 0.0
        if c_cur < best_cost and not (n_cur[coord_lctx[nz]] <= 0.0).any():
            best_cost, best_n_loc, best_x = c_cur, n_cur.copy(), p.x.copy()

    if best_x is None or best_n_loc is None:
        return x0_frags, fixed_ctx, n0_local, fixed_cost, "rejected_cost"

    p.x = best_x
    if p.constraint_residual() > FEASIBILITY_TOL * max(1.0, float(np.abs(p.pauli_target).max(initial=1.0))):
        return x0_frags, fixed_ctx, n0_local, fixed_cost, "fixed_invalid"

    keep = p.x != 0.0
    ctx, pauli, x = p.coord_ctx[keep], p.coord_pauli[keep], p.x[keep]
    cand_frags: list[tuple[int, np.ndarray, np.ndarray]] = []
    for a in np.unique(ctx):
        chosen = ctx == a
        cand_frags.append((int(a), pauli[chosen].copy(), x[chosen].copy()))

    _verify_convex_design(arm, cand_frags, targets, zero_splitting=False, allowed_ctx_range=arm_range)

    pos_mask = (best_n_loc > FUNDED_TOL) | np.isin(p.ctx_ids, np.unique(ctx))
    active_ctx = p.ctx_ids[pos_mask]
    active_n = best_n_loc[pos_mask]
    if np.any(active_n <= 0.0):
        return x0_frags, fixed_ctx, n0_local, fixed_cost, "fixed_invalid"
    if best_cost < fixed_cost:
        return cand_frags, active_ctx, active_n, best_cost, "optimized"
    return x0_frags, fixed_ctx, n0_local, fixed_cost, "rejected_cost"


# ==============================================================================
# Pilot 2: Round-1 Active-Set Zero-Splitting Dynamic Re-Homing (REHOME_N / COV)
# ==============================================================================

def _plan_rehome_round1(
    selector: ReframeSelector,
    requested: list[int],
    epsilon: float,
    covariance: DesignCovariance,
    mode: str,  # "SG_SE", "REHOME_N", or "REHOME_COV"
    stats: dict,
) -> tuple[dict[int, list], np.ndarray, int, str]:
    """Round-1 active-set zero-splitting dynamic re-homing over identical shared M_alpha.

    Strict invariant: w_{i,alpha,j} in {0, 1}, sum_alpha w_{i,alpha,j} = 1 (zero splitting).
    Dual-start: (1) fixed home x^0, (2) greedy survivor-l_inf weighted set cover.
    """
    t0 = time.perf_counter()
    sig0 = np.zeros((len(requested), selector.n_contexts), dtype=float)
    for row, i in enumerate(requested):
        for a, pids, x in selector.x0[i]:
            sig0[row, a] = math.sqrt(max(float(x @ covariance(a, pids) @ x), 0.0))
    fixed_plan = allocate(sig0, epsilon)
    _assert_finite_array("fixed_plan", fixed_plan)
    fixed_used = {a for i in requested for a, _, _ in selector.x0[i]}
    fixed_cost = rounded_total(fixed_plan, selector.floor, fixed_used)
    stats["plan_seconds"] += time.perf_counter() - t0

    if mode == "SG_SE":
        return {i: selector.x0[i] for i in requested}, fixed_plan, fixed_cost, "fixed"

    t1 = time.perf_counter()
    ctx_of = selector.library.contexts_of()
    full_cov_cache: dict[int, np.ndarray] = {}

    def _cov_sub(alpha: int, pids: np.ndarray) -> np.ndarray:
        if alpha not in full_cov_cache:
            ctx_obj = selector.library.contexts[alpha]
            full_cov_cache[alpha] = covariance(alpha, ctx_obj.members)
        pos = selector.library.contexts[alpha].positions(pids)
        return full_cov_cache[alpha][np.ix_(pos, pos)]

    arm_items: list[tuple[int, list[tuple[int, float, np.ndarray]]]] = []
    for i in requested:
        items = []
        for pid, coeff in sorted(selector.targets[i].items()):
            c_f = float(coeff)
            if c_f == 0.0:
                continue
            cov_ctxs = ctx_of[int(pid)]
            if cov_ctxs.size == 0:
                raise AssertionError(f"Pauli {pid} in arm {i} has zero covering contexts")
            items.append((int(pid), c_f, cov_ctxs))
        arm_items.append((i, items))

    def _assign_to_designs(assign: dict[int, dict[int, int]]) -> dict[int, list]:
        out: dict[int, list] = {}
        for i, items in arm_items:
            by_ctx: dict[int, list[tuple[int, float]]] = {}
            a_map = assign[i]
            for pid, coeff, _ in items:
                a = a_map[pid]
                by_ctx.setdefault(a, []).append((pid, coeff))
            frags = []
            for a in sorted(by_ctx):
                pairs = by_ctx[a]
                frags.append(
                    (
                        int(a),
                        np.array([t[0] for t in pairs], dtype=np.int64),
                        np.array([t[1] for t in pairs], dtype=float),
                    )
                )
            out[i] = frags
        return out

    def _eval_designs(des: dict[int, list]) -> tuple[np.ndarray, int, set[int]]:
        sig = np.zeros((len(requested), selector.n_contexts), dtype=float)
        used: set[int] = set()
        for row, i in enumerate(requested):
            for a, pids, x in des[i]:
                q = max(float(x @ _cov_sub(a, pids) @ x), 0.0)
                sig[row, a] = math.sqrt(q)
                used.add(int(a))
        plan_cur = allocate(sig, epsilon)
        _assert_finite_array("rehome_plan", plan_cur)
        return plan_cur, rounded_total(plan_cur, selector.floor, used), used

    init_home = {i: {pid: int(selector.library.home[pid]) for pid, _, _ in items} for i, items in arm_items}
    setcover_designs = _rehome_designs(selector, requested)
    init_setcover: dict[int, dict[int, int]] = {}
    for i in requested:
        amap: dict[int, int] = {}
        for a, pids, _ in setcover_designs[i]:
            for pid in pids.tolist():
                amap[int(pid)] = int(a)
        init_setcover[i] = amap

    best_cost = fixed_cost
    best_plan: np.ndarray | None = None
    best_designs: dict[int, list] | None = None

    for init_assign in (init_home, init_setcover):
        cur_assign = {i: dict(amap) for i, amap in init_assign.items()}
        cur_des = _assign_to_designs(cur_assign)
        n_cur, c_cur, used_cur = _eval_designs(cur_des)
        prev_cont: float | None = None
        stall = 0
        for _ in range(OUTER_MAX_ITERS):
            if c_cur < best_cost and all(n_cur[a] > 0.0 for a in used_cur):
                best_cost, best_plan, best_designs = c_cur, n_cur.copy(), cur_des
            cont_cur = float(n_cur.sum())
            if prev_cont is not None and abs(cont_cur - prev_cont) <= OUTER_STALL_TOL * max(1.0, prev_cont):
                stall += 1
                if stall >= OUTER_STALL_STEPS:
                    break
            else:
                stall = 0
            prev_cont = cont_cur

            next_assign: dict[int, dict[int, int]] = {}
            if mode == "REHOME_N":
                for i, items in arm_items:
                    amap_new: dict[int, int] = {}
                    for pid, _, cov_ctxs in items:
                        if cov_ctxs.size == 1:
                            amap_new[pid] = int(cov_ctxs[0])
                            continue
                        n_vals = n_cur[cov_ctxs]
                        funded_mask = n_vals > FUNDED_TOL
                        if funded_mask.any():
                            f_ctxs = cov_ctxs[funded_mask]
                            f_vals = n_vals[funded_mask]
                            best_a = int(f_ctxs[int(np.argmax(f_vals))])
                        else:
                            best_a = int(cov_ctxs[int(np.argmax(n_vals))])
                        amap_new[pid] = best_a
                    next_assign[i] = amap_new
            elif mode == "REHOME_COV":
                for i, items in arm_items:
                    frag_map = {a: (pids, x) for a, pids, x in cur_des[i]}
                    cur_v = 0.0
                    for a, (pids, x) in frag_map.items():
                        if n_cur[a] > FUNDED_TOL:
                            cur_v += max(float(x @ _cov_sub(a, pids) @ x), 0.0) / float(n_cur[a])
                        else:
                            cur_v = math.inf
                    amap_old = cur_assign[i]
                    amap_cand: dict[int, int] = {}
                    cov_paulis_by_ctx: dict[int, list[int]] = {}
                    for pid, _, cov_ctxs in items:
                        for a in cov_ctxs.tolist():
                            if n_cur[a] > FUNDED_TOL:
                                cov_paulis_by_ctx.setdefault(int(a), []).append(pid)
                    sx_lookup: dict[tuple[int, int], tuple[float, float]] = {}
                    for a, cand_pids in cov_paulis_by_ctx.items():
                        u_pids = np.array(sorted(set(cand_pids)), dtype=np.int64)
                        sig_a = _cov_sub(a, u_pids)
                        x_full = np.zeros(u_pids.size, dtype=float)
                        if a in frag_map:
                            f_pids, f_x = frag_map[a]
                            pos = np.searchsorted(u_pids, f_pids)
                            x_full[pos] = f_x
                        sx_full = sig_a @ x_full
                        diag_a = np.diag(sig_a)
                        for idx_u, pid in enumerate(u_pids.tolist()):
                            sx_lookup[(a, pid)] = (float(sx_full[idx_u]), float(diag_a[idx_u]))

                    for pid, coeff, cov_ctxs in items:
                        if cov_ctxs.size == 1:
                            amap_cand[pid] = int(cov_ctxs[0])
                            continue
                        cur_a = amap_old[pid]
                        best_a = cur_a
                        best_score = math.inf
                        for a in cov_ctxs.tolist():
                            na = float(n_cur[a])
                            if na <= FUNDED_TOL:
                                continue
                            sx_val, d_val = sx_lookup[(a, pid)]
                            sx_other = sx_val - (coeff * d_val if a == cur_a else 0.0)
                            score = (coeff * coeff * d_val + 2.0 * coeff * sx_other) / na
                            # Scale-invariant relative comparison preserves (D, eps) -> (c*D, c*eps) invariance.
                            if (not math.isfinite(best_score)) or (
                                score < best_score - REL_COMPARE_TOL * max(abs(best_score), abs(score))
                            ):
                                best_score = score
                                best_a = int(a)
                        if not math.isfinite(best_score):
                            best_a = int(cov_ctxs[int(np.argmax(n_cur[cov_ctxs]))])
                        amap_cand[pid] = best_a

                    if amap_cand != amap_old:
                        cand_frags_map: dict[int, list[tuple[int, float]]] = {}
                        for pid, coeff, _ in items:
                            cand_frags_map.setdefault(amap_cand[pid], []).append((pid, coeff))
                        cand_v = 0.0
                        for a, pairs in cand_frags_map.items():
                            if n_cur[a] <= FUNDED_TOL:
                                cand_v = math.inf
                                break
                            p_arr = np.array([t[0] for t in pairs], dtype=np.int64)
                            x_arr = np.array([t[1] for t in pairs], dtype=float)
                            cand_v += max(float(x_arr @ _cov_sub(a, p_arr) @ x_arr), 0.0) / float(n_cur[a])
                        # Scale-invariant strict decrease guard against off-diagonal oscillation.
                        if math.isfinite(cand_v) and (
                            (not math.isfinite(cur_v)) or (cand_v < cur_v - REL_COMPARE_TOL * max(abs(cur_v), abs(cand_v)))
                        ):
                            next_assign[i] = amap_cand
                        else:
                            next_assign[i] = amap_old
                    else:
                        next_assign[i] = amap_old
            else:
                raise ValueError(f"Unknown Pilot 2 mode: {mode}")

            if next_assign == cur_assign:
                break
            cur_assign = next_assign
            cur_des = _assign_to_designs(cur_assign)
            n_cur, c_cur, used_cur = _eval_designs(cur_des)

        if c_cur < best_cost and all(n_cur[a] > 0.0 for a in used_cur):
            best_cost, best_plan, best_designs = c_cur, n_cur.copy(), cur_des

    stats["solve_seconds"] += time.perf_counter() - t1

    if best_designs is None or best_plan is None or best_cost >= fixed_cost:
        return {i: selector.x0[i] for i in requested}, fixed_plan, fixed_cost, "rejected_cost"

    for i in requested:
        _verify_convex_design(i, best_designs[i], selector.targets[i], zero_splitting=True, allowed_ctx_range=None)

    return best_designs, best_plan, best_cost, "optimized"


# ==============================================================================
# Unified Trial Runner (exact GS-1.0 production EB loop)
# ==============================================================================

def run_pilot_trial(
    selector: ReframeSelector,
    rng: np.random.Generator,
    method: str,
    rho: float,
    delta: float,
    *,
    arm_ranges: list[tuple[int, int]] | None = None,
    arm_problems: list[FragmentProblem] | None = None,
    floor: int = FLOOR,
    leader_out: bool = False,
) -> dict:
    """Execute one GS-1.0 production trial (restart_ratio=0, batch_fix=True, prune_dead=True)."""
    if method not in PILOT_1A_METHODS and method not in PILOT_2_METHODS:
        raise ValueError(f"Unknown pilot method: {method}")
    if floor < 2:
        raise ValueError(f"floor must be >= 2, got {floor}")
    is_pilot1a = method in PILOT_1A_METHODS
    if is_pilot1a and (arm_ranges is None or arm_problems is None):
        raise ValueError("Pilot 1A requires arm_ranges and arm_problems")

    started = time.perf_counter()
    selector.floor = int(floor)
    counts = Counts(selector.n_contexts)
    covariance = DesignCovariance(selector.library, counts, None)
    M = len(selector.candidates)
    A = selector.n_contexts
    truth_abs = np.abs(selector.truth)
    top = float(truth_abs[selector.candidates].max()) if M else 0.0
    maximizers = {i for i in selector.candidates if truth_abs[i] >= top - TIE_TOLERANCE}
    lo = {i: -float(selector.bound[i]) for i in selector.candidates}
    hi = {i: float(selector.bound[i]) for i in selector.candidates}
    survivors = list(selector.candidates)

    stats = {"plan_seconds": 0.0, "solve_seconds": 0.0, "sample_seconds": 0.0, "interval_seconds": 0.0}
    design_choices: list[str] = []
    block_shots: list[int] = []
    blocks_meta: list[dict] = []
    block_failures = 0
    history_failures = 0
    maximizer_eliminated = False
    checkpoints = 0
    invalid_designs = 0
    rejected_cost_designs = 0
    optimized_designs = 0
    cap_hit = False
    status: str | None = None
    selected_index: int | None = None
    shots_total = 0
    r = 1
    block = 0
    history_by_context: dict | None = None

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
        block += 1

        if is_pilot1a:
            assert arm_ranges is not None and arm_problems is not None
            designs = {}
            plan = np.zeros(selector.n_contexts, dtype=float)
            arm_choices: list[str] = []
            t_plan = time.perf_counter()
            if method == "IG_SE":
                for i in requested:
                    x0_i = selector.x0[i]
                    designs[i] = x0_i
                    q0 = np.array([max(float(x @ covariance(a, pids) @ x), 0.0) for a, pids, x in x0_i], dtype=float)
                    n0 = _disjoint_arm_neyman_allocate(q0, epsilon)
                    for (a, _, _), n_val in zip(x0_i, n0.tolist()):
                        plan[int(a)] = n_val
                stats["plan_seconds"] += time.perf_counter() - t_plan
                choice = "fixed"
            else:
                use_fw = method == "IG_SE_FW"
                for i in requested:
                    frags_i, ctx_i, n_i, _, c_i = _plan_ig_arm_fast(
                        arm_problems[i],
                        i,
                        arm_ranges[i],
                        selector.x0[i],
                        selector.targets[i],
                        epsilon,
                        covariance,
                        selector.floor,
                        use_fw,
                    )
                    designs[i] = frags_i
                    if ctx_i.size:
                        plan[ctx_i] = n_i
                    arm_choices.append(c_i)
                stats["solve_seconds"] += time.perf_counter() - t_plan
                n_inv = sum(1 for c in arm_choices if c == "fixed_invalid")
                n_opt = sum(1 for c in arm_choices if c == "optimized")
                invalid_designs += n_inv
                if n_inv:
                    choice = "fixed_invalid"
                elif n_opt:
                    choice = "optimized"
                    optimized_designs += 1
                else:
                    choice = "rejected_cost"
                    rejected_cost_designs += 1
            used_ctx = {a for frags in designs.values() for a, _, _ in frags}
            cost = rounded_total(plan, selector.floor, used_ctx)
        else:
            designs, plan, cost, choice = _plan_rehome_round1(selector, requested, epsilon, covariance, method, stats)
            if choice == "fixed_invalid":
                invalid_designs += 1
            elif choice == "optimized":
                optimized_designs += 1
            elif choice == "rejected_cost":
                rejected_cost_designs += 1
            used_ctx = {a for frags in designs.values() for a, _, _ in frags}

        design_choices.append(choice)
        active = np.array(sorted(set(np.flatnonzero(plan > FUNDED_TOL).tolist()) | used_ctx), dtype=np.int64)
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
        blocks_meta.append(
            {
                "round": r,
                "requested": len(requested),
                "survivors": len(survivors),
                "contexts": int(active.size),
                "plan_total": cost,
                "choice": choice,
                "base_total": int(q.sum()),
                "halvings": k,
            }
        )

        ell = 0
        stop_block = False
        while not stop_block:
            ell += 1
            add = q if ell == 1 else q * (2 ** (ell - 2))
            surv_set = set(survivors)
            eval_req = [i for i in requested if i in surv_set]
            if len(eval_req) != cached_live_count:
                live_by_context = selector._by_context({i: designs[i] for i in eval_req})
                cached_live_count = len(eval_req)
            sample_ctx = np.array(sorted(a for a in live_by_context if a in active_set), dtype=np.int64)
            increment = int(add[sample_ctx].sum())
            if shots_total + increment > selector.cap:
                status = "unresolved"
                cap_hit = True
                break
            t_samp = time.perf_counter()
            if sample_ctx.size:
                draws = rng.multinomial(add[sample_ctx], selector.dist[sample_ctx])
                counts.add(sample_ctx, draws)
                blk.add(sample_ctx, draws)
            stats["sample_seconds"] += time.perf_counter() - t_samp
            shots_total += increment
            block_total += increment
            checkpoints += 1

            t_ival = time.perf_counter()
            eta = (delta * 0.5) / (M * block * (block + 1) * ell * (ell + 1))
            moments = fragment_moments(blk, selector.library, live_by_context)
            conflict = False
            for i in eval_req:
                items = [(a, moments[(i, a)]) for a, _, _ in designs[i]]
                interval = bernstein_interval(
                    [m[1][0] for m in items],
                    [m[1][1] for m in items],
                    [m[1][2] for m in items],
                    [m[1][3] for m in items],
                    eta,
                    len(items),
                    0.0,
                    residuals[i],
                )
                if not (interval[0] - CONFLICT_TOLERANCE <= selector.truth[i] <= interval[1] + CONFLICT_TOLERANCE):
                    block_failures += 1
                lo[i], hi[i] = max(lo[i], interval[0]), min(hi[i], interval[1])
                if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                    conflict = True
                    break

            if not conflict:
                if history_by_context is None:
                    history_by_context = selector._by_context({i: selector.x0[i] for i in survivors})
                hist_moments = fragment_moments(counts, selector.library, history_by_context)
                zeta_base = (delta * 0.5) / (M * A)
                accum_lo = {i: 0.0 for i in survivors}
                accum_hi = {i: 0.0 for i in survivors}
                measured_l1 = {i: 0.0 for i in survivors}
                for (i, a), (n_h, m_h, s2_h, l1_h) in hist_moments.items():
                    flo, fhi = history_fragment(n_h, m_h, s2_h, l1_h, zeta_base)
                    accum_lo[i] += flo
                    accum_hi[i] += fhi
                    measured_l1[i] += l1_h
                for i in survivors:
                    unmeasured = float(selector.x0_l1_total[i]) - measured_l1[i]
                    hlo, hhi = accum_lo[i] - unmeasured, accum_hi[i] + unmeasured
                    if not (hlo - CONFLICT_TOLERANCE <= selector.truth[i] <= hhi + CONFLICT_TOLERANCE):
                        history_failures += 1
                    lo[i], hi[i] = max(lo[i], hlo), min(hi[i], hhi)
                    if lo[i] > hi[i] + CONFLICT_TOLERANCE:
                        conflict = True
                        break
            stats["interval_seconds"] += time.perf_counter() - t_ival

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
                if maximizers and not (set(new_survivors) & maximizers):
                    maximizer_eliminated = True
                survivors = new_survivors
                history_by_context = None
            decided = certificate()
            if decided is not None:
                status = "certified"
                selected_index = int(decided)
                stop_block = True
                break
            if all(halfwidth(i) <= threshold for i in eval_req if i in set(survivors)):
                stop_block = True
        block_shots.append(block_total)
        if status in ("unresolved", "interval_conflict"):
            break

    if status is None and decided is not None:
        status = "certified"
        selected_index = int(decided)
    if selected_index is None and survivors:
        selected_index = int(max(survivors, key=lambda i: (abs(0.5 * (lo[i] + hi[i])), -i)))
    sel_mag = float(truth_abs[selected_index]) if selected_index is not None else 0.0
    correct_exact = bool(selected_index in maximizers) if status == "certified" else False
    correct_rho = bool(sel_mag >= (1.0 - rho) * top - TIE_TOLERANCE) if status == "certified" else False
    wall = time.perf_counter() - started
    return {
        "status": status,
        "selected_index": selected_index,
        "selection_shots": int(shots_total),
        "cap_hit": bool(cap_hit),
        "correct_exact": correct_exact,
        "correct_rho": correct_rho,
        "block_failures": int(block_failures),
        "history_failures": int(history_failures),
        "maximizer_eliminated": bool(maximizer_eliminated),
        "checkpoints": int(checkpoints),
        "rounds_reached": int(r),
        "blocks_count": int(block),
        "block_shots": block_shots,
        "design_choices": design_choices,
        "fallback_designs": int(invalid_designs),
        "invalid_designs": int(invalid_designs),
        "rejected_cost_designs": int(rejected_cost_designs),
        "optimized_designs": int(optimized_designs),
        "wall_seconds": float(wall),
        "plan_seconds": float(stats["plan_seconds"]),
        "solve_seconds": float(stats["solve_seconds"]),
        "sample_seconds": float(stats["sample_seconds"]),
        "interval_seconds": float(stats["interval_seconds"]),
        "peak_rss_mb": _rss_mb(),
        "floor": int(floor),
        "leader_out": bool(leader_out),
        "restart_ratio": 0.0,
        "batch_fix": True,
        "prune_dead": True,
        "growth": 2.0,
        "schedule": "literal",
        "rho": float(rho),
        "delta": float(delta),
    }


# ==============================================================================
# Parent-build + Linux fork COW worker pool & CLI
# ==============================================================================

_WORKER_CTX: dict = {}


def _build_parent_context(pilot: str, case: str, cap: float, completion: str) -> None:
    """Build read-only state/library/distributions ONCE in parent so Linux fork workers share via COW."""
    _WORKER_CTX.clear()
    gc.collect()
    if pilot == "1a":
        selector, arm_ranges, arm_problems, meta = build_individual_overlapping(case, cap, completion=completion)
        _WORKER_CTX.update(
            pilot="1a",
            selector=selector,
            arm_ranges=arm_ranges,
            arm_problems=arm_problems,
            meta=meta,
            grouping="individual_mass",
            completion=completion,
        )
    elif pilot == "2":
        selector, _, _ = reframe_run.build(case, cap, grouping="fc_linf", need_prior=False)
        _WORKER_CTX.update(
            pilot="2",
            selector=selector,
            arm_ranges=None,
            arm_problems=None,
            meta={"n_arms": selector.n_arms, "n_contexts": selector.n_contexts},
            grouping="fc_linf",
            completion="",
        )
    else:
        raise ValueError(f"Unknown pilot: {pilot}")


def _run_one_task(task: dict) -> dict:
    rng = np.random.default_rng(int(task["seed"]))
    rec = run_pilot_trial(
        _WORKER_CTX["selector"],
        rng,
        task["method"],
        float(task["rho"]),
        float(task["delta"]),
        arm_ranges=_WORKER_CTX["arm_ranges"],
        arm_problems=_WORKER_CTX["arm_problems"],
        floor=int(task["floor"]),
        leader_out=bool(task["leader_out"]),
    )
    rec.update(
        task_id=task["task_id"],
        pilot=_WORKER_CTX["pilot"],
        state_id=task["state_id"],
        case=task["case"],
        setting_id=task["setting_id"],
        method=task["method"],
        grouping=_WORKER_CTX["grouping"],
        completion=_WORKER_CTX["completion"],
        trial=int(task["trial"]),
        seed=int(task["seed"]),
        library_meta=_WORKER_CTX["meta"],
    )
    return rec


def run_batch(
    pilot: str,
    states: list[str],
    methods: list[str],
    settings: list[str],
    trials: int,
    start: int,
    workers: int,
    out_dir: Path,
    *,
    resume: bool = True,
    leader_out: bool = False,
    completion: str = "arm_coeff",
) -> dict:
    protocol = json.loads(reframe_run.PROTOCOL.read_text(encoding="utf-8"))
    all_summary: dict[str, dict] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    for state_id in states:
        case = reframe_run.case_of(state_id, protocol)
        cap = _cap_for_state(state_id, protocol)
        grouping = "individual_mass" if pilot == "1a" else "fc_linf"
        comp_used = completion if pilot == "1a" else ""

        pending_by_file: dict[Path, list[dict]] = {}
        existing_by_file: dict[Path, list[dict]] = {}
        for setting_id in settings:
            rho = reframe_run.SETTINGS[setting_id]
            delta = reframe_run.DELTAS.get(setting_id, 0.05)
            for method in methods:
                out_file = out_dir / f"{state_id}__{method}__{setting_id}.jsonl"
                existing = _load_existing_jsonl(out_file) if resume else []
                done_ids = {r["task_id"] for r in existing}
                existing_by_file[out_file] = existing
                todo: list[dict] = []
                for trial in range(start, start + trials):
                    seed, base_key = _paired_seed(protocol, state_id, setting_id, trial, base_method="FC_SE")
                    tid = _task_id(base_key, method, grouping, comp_used)
                    if tid in done_ids:
                        continue
                    todo.append(
                        {
                            "task_id": tid,
                            "state_id": state_id,
                            "case": case,
                            "setting_id": setting_id,
                            "method": method,
                            "rho": rho,
                            "delta": delta,
                            "trial": trial,
                            "seed": seed,
                            "floor": FLOOR,
                            "leader_out": leader_out,
                            "out_file": str(out_file),
                        }
                    )
                if todo:
                    pending_by_file[out_file] = todo

        all_todo = [t for lst in pending_by_file.values() for t in lst]
        if all_todo:
            t_bld = time.perf_counter()
            _build_parent_context(pilot, case, cap, completion=completion)
            print(
                f"[pilot {pilot}] {state_id} ({case}): built parent context in {time.perf_counter() - t_bld:.1f}s "
                f"(meta={_WORKER_CTX['meta']}); running {len(all_todo)} trials with workers={workers}",
                flush=True,
            )
            if workers <= 1:
                for task in all_todo:
                    rec = _run_one_task(task)
                    f = Path(task["out_file"])
                    existing_by_file[f].append(rec)
                    _atomic_rewrite_jsonl(f, existing_by_file[f])
            else:
                # Linux fork inherits read-only _WORKER_CTX via COW (matching reframe_run.py).
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
                    fut_map = {pool.submit(_run_one_task, t): Path(t["out_file"]) for t in all_todo}
                    for fut in as_completed(fut_map):
                        rec = fut.result()  # fail loud on any worker exception
                        f = fut_map[fut]
                        existing_by_file[f].append(rec)
                        _atomic_rewrite_jsonl(f, existing_by_file[f])
            _WORKER_CTX.clear()
            gc.collect()

        # Write race-free per-state atomic summary (never clobbers concurrent Slurm jobs on other states).
        state_summary: dict[str, dict] = {}
        for setting_id in settings:
            for method in methods:
                f = out_dir / f"{state_id}__{method}__{setting_id}.jsonl"
                recs = existing_by_file[f]
                shots = [r["selection_shots"] for r in recs]
                cert = sum(1 for r in recs if r["status"] == "certified")
                wrong = sum(1 for r in recs if r["status"] == "certified" and not r["correct_rho"])
                inv = sum(int(r["invalid_designs"]) for r in recs)
                entry = {
                    "n": len(recs),
                    "certified": cert,
                    "wrong_rho": wrong,
                    "invalid_designs": inv,
                    "mean_shots": float(np.mean(shots)) if shots else 0.0,
                    "mean_wall_s": float(np.mean([r["wall_seconds"] for r in recs])) if recs else 0.0,
                    "max_rss_mb": float(max((r["peak_rss_mb"] for r in recs), default=0.0)),
                }
                key = f"{state_id}__{method}__{setting_id}"
                state_summary[key] = entry
                all_summary[key] = entry

        _atomic_write_text(
            out_dir / f"summary_pilot_{pilot}__{state_id}.json",
            json.dumps(state_summary, indent=2, sort_keys=True) + "\n",
        )

    return all_summary


def run_smoke() -> None:
    """Fast (<10 s) single-threaded local pre-flight smoke gate covering Pilot 1A, Pilot 2, all case keys & caches."""
    t0 = time.perf_counter()
    protocol = json.loads(reframe_run.PROTOCOL.read_text(encoding="utf-8"))

    for sid in list(PILOT_1A_DEFAULT_STATES) + list(PILOT_2_DEFAULT_STATES):
        case = reframe_run.case_of(sid, protocol)
        cap = _cap_for_state(sid, protocol)
        assert case and cap > 0.0, f"Invalid case/cap for {sid}"

    with tempfile.TemporaryDirectory(prefix="pilot_s1a_smoke_") as tmp:
        tmp_path = Path(tmp)
        s1a = run_batch(
            "1a",
            ["H4_a1_ADAPT3"],
            list(PILOT_1A_METHODS),
            ["strict", "rho010"],
            trials=2,
            start=0,
            workers=1,
            out_dir=tmp_path / "p1a",
            resume=True,
            completion="arm_coeff",
        )
        s2 = run_batch(
            "2",
            ["H4_a1_ADAPT3"],
            list(PILOT_2_METHODS),
            ["strict", "rho010"],
            trials=2,
            start=0,
            workers=1,
            out_dir=tmp_path / "p2",
            resume=True,
        )
        s2_again = run_batch(
            "2",
            ["H4_a1_ADAPT3"],
            list(PILOT_2_METHODS),
            ["strict", "rho010"],
            trials=2,
            start=0,
            workers=1,
            out_dir=tmp_path / "p2",
            resume=True,
        )
        assert s2 == s2_again, "Resume summary mismatch!"
        assert (tmp_path / "p1a" / "summary_pilot_1a__H4_a1_ADAPT3.json").exists()
        assert (tmp_path / "p2" / "summary_pilot_2__H4_a1_ADAPT3.json").exists()
        for tag, sm in (("1a", s1a), ("2", s2)):
            for k, v in sm.items():
                assert v["n"] == 2 and v["certified"] == 2 and v["wrong_rho"] == 0 and v["invalid_designs"] == 0, (
                    f"Smoke failure in pilot {tag} {k}: {v}"
                )
        sample_p1a = _load_existing_jsonl(tmp_path / "p1a" / "H4_a1_ADAPT3__IG_SE_FW__strict.jsonl")[0]
        sample_p2 = _load_existing_jsonl(tmp_path / "p2" / "H4_a1_ADAPT3__REHOME_N__strict.jsonl")[0]
        for rec in (sample_p1a, sample_p2):
            for req_key in ("fallback_designs", "invalid_designs", "rejected_cost_designs", "optimized_designs", "block_failures", "history_failures"):
                assert req_key in rec, f"Missing schema key {req_key}"

    elapsed = time.perf_counter() - t0
    print(f"[SMOKE PASS] Pilot 1A + Pilot 2 end-to-end verified in {elapsed:.2f}s (all {len(PILOT_1A_DEFAULT_STATES)}+{len(PILOT_2_DEFAULT_STATES)} target keys validated)")
    if elapsed >= 10.0:
        raise RuntimeError(f"Smoke gate exceeded 10s limit: {elapsed:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run fast (<10 s) local pre-flight smoke gate")
    ap.add_argument("--pilot", choices=("1a", "2"), help="Which pilot to execute (1a=IG-SE-FW/ALT, 2=REHOME-n/cov)")
    ap.add_argument("--states", nargs="+", default=None, help="State IDs from protocol.json")
    ap.add_argument("--methods", nargs="+", default=None, help="Override method subset")
    ap.add_argument("--settings", nargs="+", default=["strict", "rho010"], help="Setting IDs (strict, rho010)")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--leader-out", action="store_true", help="Use rival-only eq (11) stopping at rho>0")
    ap.add_argument("--completion", choices=COMPLETION_MODES, default="arm_coeff", help="Pilot 1A Clifford completion mode")
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
        return

    if args.pilot is None:
        ap.error("Specify --smoke or --pilot {1a,2}")

    if args.pilot == "1a":
        states = args.states or list(PILOT_1A_DEFAULT_STATES)
        methods = args.methods or list(PILOT_1A_METHODS)
        out_dir = args.out or (ROOT / "runs" / "reframe_pd" / "pilot_s1a_igfw")
    else:
        states = args.states or list(PILOT_2_DEFAULT_STATES)
        methods = args.methods or list(PILOT_2_METHODS)
        out_dir = args.out or (ROOT / "runs" / "reframe_pd" / "pilot_s1a_rehome")

    summary = run_batch(
        args.pilot,
        states,
        methods,
        args.settings,
        args.trials,
        args.start,
        args.workers,
        out_dir,
        resume=not args.no_resume,
        leader_out=args.leader_out,
        completion=args.completion,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
