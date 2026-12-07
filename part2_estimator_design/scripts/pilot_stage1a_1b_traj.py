#!/usr/bin/env python3
"""Stage 1A Compute Pilot 1B: 40-Step CAS & STO-3G Trajectories for IG-SE and IG-SE-FW.

Runs complete ADAPT-VQE trajectories using per-gradient overlapping-group splitting
(IG_SE, IG_SE_ALT, IG_SE_FW) on the IDENTICAL Crawford |a_{ij}|-ordered per-gradient
FC library (`individual_mass`, default `completion="arm_coeff"`, zero cross-gradient
sharing), matching `reframe_traj_run.py` / `traj_cas` protocol parameters identically:
  - Active-space CAS(8e,8o): max_generators=40, selection_cap=1e11, trajectory_cap=1e13,
    rho=0.1, delta=0.05, leader_out=False (self-bounded rule), gtol=1e-5.
  - STO-3G: max_generators=60, selection_cap=1e10, trajectory_cap=1e12, gtol=1e-5.

Engineering & Stage 0 safety invariants:
  - Single-thread BLAS/OpenMP/Rust locks (OMP/OPENBLAS/MKL/FLEXIBLAS/NUMEXPR/RAYON=1)
  - Builds the state-independent `individual_mass` FC library, arm ranges, and
    FragmentProblems ONCE at step 0, reusing a single pre-allocated `(n_contexts, 2**n)`
    `dist` buffer updated in-place at each step (zero redundant 20 GB copies on CAS)
  - Fail-loud negative-probability lower-bound guard (`PROB_NEG_TOL = -1e-10`)
  - Explicit BFGS convergence/failure logging (`bfgs_failures`) + non-finite guard
  - Zero-shot budget-exhaustion guard (terminates cleanly with `ended="budget"` whenever
    remaining trajectory budget cannot afford the initial checkpoint batch)
  - Atomic per-step checkpoint (`mkstemp` + `fsync` + `os.replace`) storing selected
    generators, step diagnostics, and RNG state for exact deterministic `--resume`
    across Slurm `--requeue` restarts
  - Race-free per-(system, method, setting) atomic JSONL and summary JSON outputs

Usage:
  cluster/localpy.sh scripts/pilot_stage1a_1b_traj.py --smoke
  python scripts/pilot_stage1a_1b_traj.py --system H2O_cas_str --methods IG_SE_FW --setting rho010 --trials 1 --out runs/reframe_pd/pilot_s1a_1b_traj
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
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402
import pilot_stage1a_igfw_rehome as pilot1a  # noqa: E402
import reframe_traj_run  # noqa: E402
from design import FragmentProblem  # noqa: E402
from reframe import FLOOR, TIE_TOLERANCE, ReframeSelector  # noqa: E402
from trajectory import CHEMICAL_ACCURACY, AdaptSystem, problem_at, run_adapt  # noqa: E402

PILOT_1B_METHODS = pilot1a.PILOT_1A_METHODS  # ("IG_SE", "IG_SE_ALT", "IG_SE_FW")
MIN_REMAINING_SHOTS = 4096
BFGS_MAXITER = 2000


class _BudgetExhausted(Exception):
    """Raised when remaining trajectory shot budget cannot fund another selection."""


def _limits_for_system(
    system_id: str,
    protocol: dict,
    *,
    max_generators: int | None = None,
    selection_cap: float | None = None,
    trajectory_cap: float | None = None,
) -> tuple[int, float, float]:
    """Exact protocol horizon and shot caps matching `reframe_traj_run.py`."""
    if system_id not in reframe_traj_run.BASE_CASE:
        raise ValueError(f"Unknown system_id={system_id!r}; expected one of {sorted(reframe_traj_run.BASE_CASE)}")
    if system_id.startswith("H2O_cas"):
        mg = max_generators if max_generators is not None else int(protocol["active_space_horizon"]["max_generators"])
        sc = selection_cap if selection_cap is not None else float(protocol["caps"]["selection_active_space"])
        tc = trajectory_cap if trajectory_cap is not None else float(protocol["caps"]["trajectory_active_space"])
    else:
        mg = max_generators if max_generators is not None else int(protocol["trajectories"]["max_generators"])
        sc = selection_cap if selection_cap is not None else float(protocol["caps"]["selection_sto3g"])
        tc = trajectory_cap if trajectory_cap is not None else float(protocol["caps"]["trajectory_sto3g"])
    return mg, sc, tc


def _paired_traj_seed(protocol: dict, system_id: str, setting_id: str, trial: int, base_method: str = "FC_SE") -> tuple[int, str]:
    """Return exact paired trajectory SHA-256 seed matching `reframe_traj_run.tasks_for` for `base_method`."""
    key = "|".join(map(str, [protocol["protocol_version"], "trajectory", system_id, "UCCSD", base_method, setting_id, trial]))
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "big"), key


def _traj_task_id(
    base_key: str,
    method: str,
    completion: str,
    leader_out: bool,
    max_generators: int,
    selection_cap: float,
    trajectory_cap: float,
    gtol: float,
) -> str:
    full_key = (
        f"{base_key}|pilot_1b|{method}|comp_{completion}|lo{int(leader_out)}"
        f"|mg{max_generators}|sc{selection_cap:.6g}|tc{trajectory_cap:.6g}|gtol{gtol:.6g}|prune1"
    )
    return hashlib.sha256(full_key.encode()).hexdigest()[:20]


def _serialize_rng_state(state: dict) -> dict:
    """Convert NumPy PCG64 bit-generator state dict into pure JSON-safe primitives."""
    def _conv(obj):
        if isinstance(obj, dict):
            return {str(k): _conv(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_conv(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    return _conv(state)


def _load_checkpoint(ckpt_path: Path) -> list[dict]:
    """Fail-loud atomic checkpoint loader (corrupted checkpoint raises RuntimeError)."""
    if not ckpt_path.exists():
        return []
    try:
        payload = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupted checkpoint file {ckpt_path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("steps"), list):
        raise RuntimeError(f"Malformed checkpoint structure in {ckpt_path}")
    return payload["steps"]


def _save_checkpoint(ckpt_path: Path, steps: list[dict]) -> None:
    """Atomically persist all completed trajectory steps via temp file + fsync + os.replace."""
    pilot1a._atomic_write_text(ckpt_path, json.dumps({"steps": steps}, sort_keys=True) + "\n")


class IGStudy:
    """State-independent individual-gradient library & FragmentProblems reused across all trajectory steps."""

    def __init__(
        self,
        system_id: str,
        selection_cap: float,
        trajectory_cap: float,
        max_generators: int,
        gtol: float,
        *,
        completion: str = "arm_coeff",
        leader_out: bool = False,
        compute_exact: bool = True,
        protocol_version: str = "GS-1.0",
    ) -> None:
        if completion not in pilot1a.COMPLETION_MODES:
            raise ValueError(f"Unknown completion={completion!r}")
        self.system_id = system_id
        self.case = reframe_traj_run.BASE_CASE[system_id]
        self.selection_cap = float(selection_cap)
        self.trajectory_cap = float(trajectory_cap)
        self.max_generators = int(max_generators)
        self.gtol = float(gtol)
        self.completion = completion
        self.leader_out = bool(leader_out)
        self.protocol_version = str(protocol_version)

        self.system = AdaptSystem.build(self.case)
        self.system.gtol = self.gtol
        self._bfgs_records: list[dict] = []
        self._install_logged_bfgs()

        problem = self.system.problem
        part1_bridge.apply_grouping(problem, "mass")

        if completion == "arm_coeff":
            self.library, self.base, self.coords = pilot1a._build_arm_coeff_individual_library(problem)
        else:
            from contexts import build_context_library

            arms = problem.individual_fc_groups()
            groups = [list(g) for arm in arms for g in arm]
            self.library = build_context_library(problem, "canonical", groups=groups)
            idx = {lbl: k for k, lbl in enumerate(self.library.labels)}
            self.base, self.coords = [], []
            ctx_idx = 0
            for terms, arm_groups in zip(problem.commutator_terms, arms):
                ctx_ids, ptr, pids, x_vals = [], [0], [], []
                for group in arm_groups:
                    ids = np.array([idx[p] for p in group], dtype=np.int64)
                    coeff = np.array([float(np.real(terms[p])) for p in group], dtype=float)
                    order = np.argsort(ids)
                    ctx_ids.append(ctx_idx)
                    ctx_idx += 1
                    pids.extend(ids[order].tolist())
                    x_vals.extend(coeff[order].tolist())
                    ptr.append(len(x_vals))
                self.base.append(
                    pilot1a.reframe_run._ArmFragments(
                        np.array(x_vals, dtype=float),
                        np.array(ctx_ids, dtype=np.int64),
                        np.array(ptr, dtype=np.int64),
                        np.array(pids, dtype=np.int64),
                    )
                )
                self.coords.append((None, None, {idx[p]: float(np.real(c)) for p, c in terms.items()}))

        # Build disjoint private arm ranges and FragmentProblems ONCE (state-independent).
        self.arm_ranges: list[tuple[int, int]] = []
        self.arm_problems: list[FragmentProblem] = []
        identity = lambda a, p: np.eye(len(p))  # noqa: E731
        mult_sum = 0
        splittable = 0
        total_paulis = 0
        cursor = 0
        for i, base_frag in enumerate(self.base):
            n_arm_ctx = int(base_frag.ctx_ids.size)
            if n_arm_ctx == 0:
                self.arm_ranges.append((cursor, cursor))
                self.arm_problems.append(
                    FragmentProblem(
                        i,
                        np.empty(0, dtype=np.int64),
                        np.empty(0, dtype=np.int64),
                        {},
                        np.full(self.library.n_library, -1, dtype=np.int64),
                        identity,
                    )
                )
                continue
            c_start = int(base_frag.ctx_ids[0])
            c_end = int(base_frag.ctx_ids[-1]) + 1
            if c_start != cursor or (c_end - c_start) != n_arm_ctx:
                raise AssertionError(f"Non-contiguous private contexts for arm {i}")
            cursor = c_end
            self.arm_ranges.append((c_start, c_end))

            home_i = np.full(self.library.n_library, -1, dtype=np.int64)
            for k, a in enumerate(base_frag.ctx_ids.tolist()):
                lo_p, hi_p = int(base_frag.ctx_ptr[k]), int(base_frag.ctx_ptr[k + 1])
                for pid in base_frag.coord_pauli[lo_p:hi_p].tolist():
                    home_i[pid] = int(a)

            target_i = self.coords[i][2]
            target_set = set(target_i.keys())
            coord_ctx: list[int] = []
            coord_pauli: list[int] = []
            pauli_mult: dict[int, int] = {}
            for a in range(c_start, c_end):
                for pid in self.library.contexts[a].members.tolist():
                    if pid in target_set:
                        coord_ctx.append(a)
                        coord_pauli.append(pid)
                        pauli_mult[pid] = pauli_mult.get(pid, 0) + 1
            for pid in target_set:
                if pauli_mult.get(pid, 0) < 1:
                    raise AssertionError(f"Arm {i} Pauli {pid} not covered by private contexts [{c_start}, {c_end})")
                m_p = pauli_mult[pid]
                mult_sum += m_p
                total_paulis += 1
                if m_p > 1:
                    splittable += 1

            self.arm_problems.append(
                FragmentProblem(
                    i,
                    np.asarray(coord_ctx, dtype=np.int64),
                    np.asarray(coord_pauli, dtype=np.int64),
                    target_i,
                    home_i,
                    identity,
                )
            )

        if cursor != self.library.n_contexts:
            raise AssertionError(f"Arm ranges sum to {cursor}, expected {self.library.n_contexts}")

        self.library_meta = {
            "completion": completion,
            "n_arms": len(self.base),
            "n_contexts": self.library.n_contexts,
            "within_arm_mean_mult": float(mult_sum / max(total_paulis, 1)),
            "within_arm_frac_splittable": float(splittable / max(total_paulis, 1)),
        }

        # Pre-allocate ONE reusable (n_contexts, 2**n) probability buffer updated in-place each step.
        n_dim = 1 << self.library.n_qubits
        self._dist_buf = np.empty((self.library.n_contexts, n_dim), dtype=np.float64)

        if compute_exact:
            self._bfgs_records.clear()
            self.exact = run_adapt(self.system, tolerance=CHEMICAL_ACCURACY, max_iterations=self.max_generators)
            self.exact_iterations = len(self.exact) - 1
            self.exact_energy_errors = [float(s.error) for s in self.exact]
            self.exact_bfgs_failures = sum(0 if r["success"] else 1 for r in self._bfgs_records)
            self._bfgs_records.clear()
        else:
            self.exact = []
            self.exact_iterations = -1
            self.exact_energy_errors = []
            self.exact_bfgs_failures = 0

    def _install_logged_bfgs(self) -> None:
        """Wrap AdaptSystem.optimise to fail-loud on non-finite output and log BFGS convergence status."""
        sys_obj = self.system
        log_buf = self._bfgs_records

        def _logged_optimise(ops: list[int], start: np.ndarray) -> tuple[np.ndarray, float]:
            result = minimize(
                sys_obj._energy_and_gradient,
                start,
                args=(ops,),
                jac=True,
                method="BFGS",
                options={"gtol": float(getattr(sys_obj, "gtol", 1e-5)), "maxiter": BFGS_MAXITER},
            )
            x_opt = np.asarray(result.x, dtype=float)
            fun_opt = float(result.fun)
            if not np.all(np.isfinite(x_opt)) or not math.isfinite(fun_opt):
                raise RuntimeError(f"Non-finite BFGS output (status={result.status}, message={result.message})")
            grad_inf = float(np.max(np.abs(result.jac))) if getattr(result, "jac", None) is not None and len(result.jac) else 0.0
            sys_obj.last_evaluations = int(result.nfev)
            log_buf.append(
                {
                    "n_params": len(ops),
                    "success": bool(result.success),
                    "status": int(result.status),
                    "nit": int(result.nit),
                    "nfev": int(result.nfev),
                    "grad_inf": grad_inf,
                    "message": str(result.message),
                }
            )
            return x_opt, fun_opt

        sys_obj.optimise = _logged_optimise

    def _update_distributions_inplace(self, full_state: np.ndarray) -> np.ndarray:
        state_c = np.asarray(full_state, dtype=complex)
        for alpha, ctx in enumerate(self.library.contexts):
            p_row = np.asarray(ctx.circuit.outcome_distribution(state_c), dtype=np.float64)
            pilot1a._sanitize_probability_row(p_row, alpha)
            self._dist_buf[alpha] = p_row
        return self._dist_buf

    def run_trajectory(self, task: dict, ckpt_path: Path | None) -> dict:
        method = str(task["method"])
        if method not in PILOT_1B_METHODS:
            raise ValueError(f"Unknown Pilot 1B method {method!r}")
        rho = float(task["rho"])
        delta = float(task["delta"])
        rng = np.random.default_rng(int(task["seed"]))
        replay = _load_checkpoint(ckpt_path) if ckpt_path is not None else []
        persisted_steps: list[dict] = list(replay)
        selections: list[dict] = []
        total_shots = 0
        self._bfgs_records.clear()
        traj_started = time.perf_counter()

        def select(k: int, psi: np.ndarray, exact_gradients: np.ndarray):
            nonlocal total_shots
            if k < len(replay):
                entry = replay[k]
                if int(entry["k"]) != k:
                    raise RuntimeError(f"Checkpoint step mismatch at k={k}: found k={entry['k']}")
                info = entry["info"]
                selections.append(info)
                total_shots += int(info["shots"])
                return int(entry["selected"]), info

            if replay and k == len(replay):
                rng.bit_generator.state = replay[-1]["rng"]

            remaining = self.trajectory_cap - float(total_shots)
            if remaining <= MIN_REMAINING_SHOTS:
                raise _BudgetExhausted

            step_t0 = time.perf_counter()
            full_state = self.system.full_state(psi)
            t_dist0 = time.perf_counter()
            dist = self._update_distributions_inplace(full_state)
            dist_seconds = time.perf_counter() - t_dist0

            prob_k = problem_at(
                self.system.problem,
                full_state,
                f"{self.case}_step{k}",
                energy=self.system.energy(psi),
                sector_gradients=exact_gradients,
            )
            step_cap = min(self.selection_cap, remaining)
            selector = ReframeSelector(
                prob_k,
                self.library,
                dist,
                self.base,
                self.coords,
                None,
                cap=step_cap,
            )
            res = pilot1a.run_pilot_trial(
                selector,
                rng,
                method,
                rho,
                delta,
                arm_ranges=self.arm_ranges,
                arm_problems=self.arm_problems,
                floor=FLOOR,
                leader_out=self.leader_out,
            )
            # If remaining trajectory budget could not even fund the initial batch (0 shots taken),
            # terminate cleanly as trajectory budget exhaustion rather than looping on 0-shot fallbacks.
            if res["cap_hit"] and int(res["selection_shots"]) == 0 and remaining < self.selection_cap:
                raise _BudgetExhausted

            chosen = res["selected_index"]
            fallback_sel = chosen is None
            if fallback_sel:
                chosen = int(np.argmax(np.abs(exact_gradients)))
            absg = np.abs(exact_gradients)
            max_g = float(absg.max()) if absg.size else 0.0
            sel_mag = float(absg[int(chosen)]) if absg.size else 0.0
            # Match reframe_traj_run.py / src/reframe.py: exact_best and rho_good evaluate the
            # appended generator `chosen` (even on cap-hit midpoint steps), while certified_*
            # separately records strictly certified accuracy.
            exact_best_appended = bool(sel_mag >= max_g - TIE_TOLERANCE) if max_g > 0.0 else True
            rho_good_appended = bool(sel_mag >= (1.0 - rho) * max_g - TIE_TOLERANCE) if max_g > 0.0 else True

            info = {
                "iteration": int(k),
                "selected": int(chosen),
                "selected_label": self.system.labels[int(chosen)],
                "status": res["status"],
                "shots": int(res["selection_shots"]),
                "exact_best": exact_best_appended,
                "rho_good": rho_good_appended,
                "certified_exact_best": bool(res["correct_exact"]),
                "certified_rho_good": bool(res["correct_rho"]),
                "shortfall": float(1.0 - sel_mag / max_g) if max_g > 0.0 else 0.0,
                "n_blocks": int(res["blocks_count"]),
                "rounds": int(res["rounds_reached"]),
                "block_failures": int(res["block_failures"]),
                "history_failures": int(res["history_failures"]),
                "interval_conflict": bool(res["status"] == "interval_conflict"),
                "cap_hit": bool(res["cap_hit"]),
                "fallback": bool(fallback_sel),
                "fallback_designs": int(res["fallback_designs"]),
                "invalid_designs": int(res["invalid_designs"]),
                "rejected_cost_designs": int(res["rejected_cost_designs"]),
                "optimized_designs": int(res["optimized_designs"]),
                "design_choices": list(res["design_choices"]),
                "max_abs_gradient": max_g,
                "dist_seconds": round(dist_seconds, 2),
                "solve_seconds": round(float(res["solve_seconds"]), 2),
                "seconds": round(time.perf_counter() - step_t0, 2),
                "peak_rss_mb": round(float(res["peak_rss_mb"]), 1),
            }
            selections.append(info)
            total_shots += int(info["shots"])
            persisted_steps.append(
                {
                    "k": int(k),
                    "selected": int(chosen),
                    "info": info,
                    "rng": _serialize_rng_state(rng.bit_generator.state),
                }
            )
            if ckpt_path is not None:
                _save_checkpoint(ckpt_path, persisted_steps)
            print(
                f"[pilot 1b] {self.system_id} {method} trial={task['trial']} step={k + 1}/{self.max_generators} "
                f"shots={info['shots']:,} cum={total_shots:,} status={info['status']} "
                f"dist={info['dist_seconds']:.1f}s step={info['seconds']:.1f}s rss={info['peak_rss_mb']:.0f}MB",
                flush=True,
            )
            return int(chosen), info

        ended = "reached"
        try:
            steps = run_adapt(self.system, select, tolerance=CHEMICAL_ACCURACY, max_iterations=self.max_generators)
            last = steps[-1]
            if last.error >= CHEMICAL_ACCURACY:
                ended = "max_generators" if (len(steps) - 1) >= self.max_generators else "stalled"
            energy_errors = [float(s.error) for s in steps]
        except _BudgetExhausted:
            ended = "budget"
            energy_errors = []

        bfgs_log = list(self._bfgs_records)
        bfgs_failures = sum(0 if b["success"] else 1 for b in bfgs_log)
        for s, b in zip(selections, bfgs_log):
            s["bfgs_success"] = bool(b["success"])
            s["bfgs_status"] = int(b["status"])
            s["bfgs_nit"] = int(b["nit"])
            s["bfgs_grad_inf"] = float(b["grad_inf"])

        cum = np.cumsum([s["shots"] for s in selections], dtype=np.int64) if selections else np.zeros(0, dtype=np.int64)
        for s, c in zip(selections, cum.tolist()):
            s["cumulative_shots"] = int(c)

        if ckpt_path is not None and ended != "budget":
            ckpt_path.unlink(missing_ok=True)

        return {
            "task_id": task["task_id"],
            "protocol_version": self.protocol_version,
            "pilot": "1b",
            "system_id": self.system_id,
            "case": self.case,
            "method": method,
            "setting_id": task["setting_id"],
            "grouping": "individual_mass",
            "completion": self.completion,
            "rho": rho,
            "delta": delta,
            "trial": int(task["trial"]),
            "seed": int(task["seed"]),
            "leader_out": self.leader_out,
            "restart_ratio": 0.0,
            "batch_fix": True,
            "prune_dead": True,
            "growth": 2.0,
            "floor": FLOOR,
            "gtol": self.gtol,
            "max_generators": self.max_generators,
            "selection_cap": self.selection_cap,
            "trajectory_cap": self.trajectory_cap,
            "ended": ended,
            "reached": ended == "reached",
            "iterations": len(selections),
            "final_error": energy_errors[-1] if energy_errors else None,
            "total_shots": int(total_shots),
            "exact_adapt_iterations": self.exact_iterations,
            "exact_energy_errors": self.exact_energy_errors,
            "energy_errors": energy_errors,
            "selections": selections,
            "cap_hits": sum(int(s["cap_hit"]) for s in selections),
            "fallback_selections": sum(int(s["fallback"]) for s in selections),
            "invalid_designs": sum(int(s["invalid_designs"]) for s in selections),
            "fallback_designs": sum(int(s["fallback_designs"]) for s in selections),
            "interval_conflicts": sum(int(s.get("interval_conflict", s["status"] == "interval_conflict")) for s in selections),
            "bfgs_failures": int(bfgs_failures),
            "block_failures": sum(int(s["block_failures"]) for s in selections),
            "history_failures": sum(int(s["history_failures"]) for s in selections),
            "exact_best_count": sum(int(s["exact_best"]) for s in selections),
            "rho_good_count": sum(int(s["rho_good"]) for s in selections),
            "wall_seconds": round(time.perf_counter() - traj_started, 2),
            "peak_rss_mb": round(pilot1a._rss_mb(), 1),
            "library_meta": self.library_meta,
        }


def run_pilot1b_batch(
    system_id: str,
    methods: list[str],
    setting_id: str,
    trials: int,
    start: int,
    out_dir: Path,
    *,
    completion: str = "arm_coeff",
    leader_out: bool = False,
    resume: bool = True,
    max_generators: int | None = None,
    selection_cap: float | None = None,
    trajectory_cap: float | None = None,
    gtol: float | None = None,
    compute_exact: bool = True,
) -> dict:
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))
    mg, sc, tc = _limits_for_system(
        system_id, protocol, max_generators=max_generators, selection_cap=selection_cap, trajectory_cap=trajectory_cap
    )
    opt_gtol = float(gtol) if gtol is not None else float(protocol["optimizer"]["gtol"])
    rho, delta = reframe_traj_run.SETTINGS[setting_id]

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    study: IGStudy | None = None

    for method in methods:
        out_file = out_dir / f"{system_id}__{method}__{setting_id}.jsonl"
        existing = pilot1a._load_existing_jsonl(out_file) if resume else []
        done_ids = {r["task_id"] for r in existing}
        todo: list[dict] = []
        for trial in range(start, start + trials):
            seed, base_key = _paired_traj_seed(protocol, system_id, setting_id, trial, base_method="FC_SE")
            tid = _traj_task_id(base_key, method, completion, leader_out, mg, sc, tc, opt_gtol)
            if tid in done_ids:
                continue
            todo.append(
                {
                    "task_id": tid,
                    "system_id": system_id,
                    "method": method,
                    "setting_id": setting_id,
                    "rho": rho,
                    "delta": delta,
                    "trial": trial,
                    "seed": seed,
                }
            )
        if todo:
            if study is None:
                t0 = time.perf_counter()
                study = IGStudy(
                    system_id,
                    sc,
                    tc,
                    mg,
                    opt_gtol,
                    completion=completion,
                    leader_out=leader_out,
                    compute_exact=compute_exact,
                    protocol_version=protocol["protocol_version"],
                )
                print(
                    f"[pilot 1b] Built IGStudy for {system_id} in {time.perf_counter() - t0:.1f}s "
                    f"(meta={study.library_meta})",
                    flush=True,
                )
            for task in todo:
                ckpt = (out_dir / "ckpt" / f"{task['task_id']}.json") if resume else None
                rec = study.run_trajectory(task, ckpt)
                existing.append(rec)
                pilot1a._atomic_rewrite_jsonl(out_file, existing)

        shots = [int(r["total_shots"]) for r in existing]
        entry = {
            "n": len(existing),
            "ended_counts": {k: sum(1 for r in existing if r["ended"] == k) for k in sorted({r["ended"] for r in existing})},
            "mean_shots": float(np.mean(shots)) if shots else 0.0,
            "mean_iterations": float(np.mean([r["iterations"] for r in existing])) if existing else 0.0,
            "mean_final_error": float(np.mean([r["final_error"] for r in existing if r["final_error"] is not None])) if any(r["final_error"] is not None for r in existing) else None,
            "cap_hits": sum(int(r["cap_hits"]) for r in existing),
            "fallback_selections": sum(int(r["fallback_selections"]) for r in existing),
            "invalid_designs": sum(int(r["invalid_designs"]) for r in existing),
            "fallback_designs": sum(int(r["fallback_designs"]) for r in existing),
            "interval_conflicts": sum(int(r["interval_conflicts"]) for r in existing),
            "bfgs_failures": sum(int(r["bfgs_failures"]) for r in existing),
            "block_failures": sum(int(r["block_failures"]) for r in existing),
            "history_failures": sum(int(r["history_failures"]) for r in existing),
            "mean_wall_s": float(np.mean([r["wall_seconds"] for r in existing])) if existing else 0.0,
        }
        key = f"{system_id}__{method}__{setting_id}"
        summary[key] = entry
        pilot1a._atomic_write_text(
            out_dir / f"summary_pilot_1b__{key}.json",
            json.dumps({key: entry}, indent=2, sort_keys=True) + "\n",
        )

    del study
    gc.collect()
    return summary


def run_smoke() -> None:
    """Fast (<10 s) single-threaded local pre-flight smoke gate for Pilot 1B covering all 9 systems & 3 methods."""
    t0 = time.perf_counter()
    protocol = json.loads(reframe_traj_run.PROTOCOL.read_text(encoding="utf-8"))

    # 1. Verify exact protocol limits for ALL 9 BASE_CASE systems
    for sid in sorted(reframe_traj_run.BASE_CASE):
        mg, sc, tc = _limits_for_system(sid, protocol)
        if sid.startswith("H2O_cas"):
            assert (mg, sc, tc) == (40, 1e11, 1e13), f"Unexpected CAS limits for {sid}: {(mg, sc, tc)}"
        else:
            assert (mg, sc, tc) == (60, 1e10, 1e12), f"Unexpected STO-3G limits for {sid}: {(mg, sc, tc)}"

    # 2. Run 1-step H4_a1 trajectory end-to-end across ALL 3 methods (IG_SE, IG_SE_ALT, IG_SE_FW) + resume & schema checks
    with tempfile.TemporaryDirectory(prefix="pilot_1b_smoke_") as tmp:
        out = Path(tmp)
        sm = run_pilot1b_batch(
            "H4_a1",
            list(PILOT_1B_METHODS),
            "rho010",
            trials=1,
            start=0,
            out_dir=out,
            completion="arm_coeff",
            leader_out=False,
            resume=True,
            max_generators=1,
            compute_exact=False,
        )
        sm_again = run_pilot1b_batch(
            "H4_a1",
            list(PILOT_1B_METHODS),
            "rho010",
            trials=1,
            start=0,
            out_dir=out,
            completion="arm_coeff",
            leader_out=False,
            resume=True,
            max_generators=1,
            compute_exact=False,
        )
        assert sm == sm_again, "Pilot 1B resume idempotency failed"
        req_keys = (
            "protocol_version",
            "cap_hits",
            "fallback_selections",
            "invalid_designs",
            "fallback_designs",
            "interval_conflicts",
            "bfgs_failures",
            "block_failures",
            "history_failures",
        )
        for m in PILOT_1B_METHODS:
            k = f"H4_a1__{m}__rho010"
            assert sm[k]["n"] == 1 and sm[k]["invalid_designs"] == 0 and sm[k]["bfgs_failures"] == 0
            assert sm[k]["interval_conflicts"] == 0 and sm[k]["mean_iterations"] == 1.0
            assert (out / f"summary_pilot_1b__{k}.json").exists()
            rec = pilot1a._load_existing_jsonl(out / f"{k}.jsonl")[0]
            for rk in req_keys:
                assert rk in rec, f"Missing JSONL schema key {rk} in {k}"

    elapsed = time.perf_counter() - t0
    print(f"[SMOKE PASS] Pilot 1B end-to-end verified in {elapsed:.2f}s (all {len(reframe_traj_run.BASE_CASE)} systems & 3 methods)")
    if elapsed >= 10.0:
        raise RuntimeError(f"Pilot 1B smoke gate exceeded 10s limit: {elapsed:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="Run fast (<10 s) local pre-flight smoke gate")
    ap.add_argument("--system", choices=list(reframe_traj_run.BASE_CASE), default="H2O_cas_str")
    ap.add_argument("--methods", nargs="+", choices=list(PILOT_1B_METHODS), default=["IG_SE", "IG_SE_FW"])
    ap.add_argument("--setting", choices=list(reframe_traj_run.SETTINGS), default="rho010")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--completion", choices=pilot1a.COMPLETION_MODES, default="arm_coeff")
    ap.add_argument("--leader-out", action="store_true", help="Use rival-only eq (11) stopping (STO-3G traj_lo)")
    ap.add_argument("--max-generators", type=int, default=None)
    ap.add_argument("--selection-cap", type=float, default=None)
    ap.add_argument("--trajectory-cap", type=float, default=None)
    ap.add_argument("--gtol", type=float, default=None)
    ap.add_argument("--skip-exact", action="store_true", help="Skip re-running exact ADAPT reference (already archived)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "reframe_pd" / "pilot_s1a_1b_traj")
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
        return

    summary = run_pilot1b_batch(
        args.system,
        args.methods,
        args.setting,
        args.trials,
        args.start,
        args.out,
        completion=args.completion,
        leader_out=args.leader_out,
        resume=not args.no_resume,
        max_generators=args.max_generators,
        selection_cap=args.selection_cap,
        trajectory_cap=args.trajectory_cap,
        gtol=args.gtol,
        compute_exact=not args.skip_exact,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
