"""Tier B4: Low-overlap multireference benchmark + discrepancy-adaptive shrinkage nu.

Tests SG-SE, SG-SE-CS (data-only, nu=0), SG-SE-CS+prior (fixed nu=32), and
SG-SE-CS+prior-adapt (discrepancy-adaptive nu_alpha shrinking automatically when measured
covariances disagree with the classical prior) across:
  1. Stretched N2 CAS(6e,6o) (12 qubits, STO-3G, R=2.2 A triple-bond dissociation):
     exact-ADAPT snapshots at late steps where K_m = m+1 sparse replay has low overlap (<0.9)
     and CISD/FCI-like strong multireference character.
  2. Existing strongly correlated CISD stress states (H4 1.0 CISD, H4 2.0 CISD, H2O str CISD)
     where the HF prior has low overlap and previously cost up to 3.2x more.
  3. High-overlap positive controls (BeH2 ADAPT 9, H2O eq ADAPT 11) confirming that
     adaptive nu preserves the classical prior speedup when the surrogate is accurate.

Saves incremental JSON checkpoints to:
    runs/jctc_r4_experiments/b4_multiref_nu.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
from classical_prior import sparse_state, sparse_state_for_case  # noqa: E402
from contexts import build_context_library  # noqa: E402
from design import build_fragment_problems  # noqa: E402
from gradients import GradientProblem, _real_terms, commutator  # noqa: E402
from openfermion import InteractionOperator, get_fermion_operator, jordan_wigner  # noqa: E402
from pauli_fc import openfermion_qubitop_to_dict  # noqa: E402
from pauli_ops import PauliEvaluator  # noqa: E402
from pool import uccsd_pool  # noqa: E402
from reframe import Counts, DesignCovariance, LAMBDA, NU, ReframeSelector  # noqa: E402
from sampler import OracleMoments, pauli_covariance  # noqa: E402
from states import basis_index, hartree_fock_state, sector_block, sector_indices  # noqa: E402
from trajectory import AdaptSystem, CHEMICAL_ACCURACY, run_adapt  # noqa: E402

OUT_DIR = ROOT / "runs" / "jctc_r4_experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = OUT_DIR / "b4_multiref_nu.json"


class AdaptiveDesignCovariance(DesignCovariance):
    """Discrepancy-adaptive prior shrinkage: nu_eff = nu / (1 + (D_alpha / tau)^2).

    Before two samples (n < 2), uses the prior; once n >= 2, compares the measured covariance
    empirical against the classical prior covariance via normalized Frobenius discrepancy:
        D_alpha = ||empirical - Sigma^c||_F / max(||empirical||_F, sqrt(k)),
    adjusted for finite-sample sampling noise floor min(0.5, 1.5 * sqrt(k / n)):
        D_excess = max(0, D_alpha - min(0.5, 1.5 * sqrt(k / n))),
        nu_eff = nu / (1.0 + (D_excess / tau)^2)  (tau = 0.15).
    When the surrogate is accurate (D_excess ~ 0), nu_eff ~ nu=32; when the surrogate is
    strongly mismatched (low overlap), nu_eff -> 0 smoothly and recovers data-only behavior.
    """

    def __init__(self, library, counts: Counts, prior, nu: float = NU, lam: float = LAMBDA, tau: float = 0.15) -> None:
        super().__init__(library, counts, prior, nu=nu, lam=lam, exact=False)
        self.tau = tau
        self._global_nu_cache = None

    def _effective_nu(self, alpha: int, paulis: np.ndarray, empirical: np.ndarray, prior_cov: np.ndarray, n: int) -> float:
        k = len(paulis)
        diff_f = float(np.linalg.norm(empirical - prior_cov, "fro"))
        base_f = max(float(np.linalg.norm(empirical, "fro")), math.sqrt(k))
        d_rel = diff_f / base_f
        # Expected finite-sample Frobenius fluctuation of sample cov on k bounded +-1 vars is O(sqrt(k/n))
        noise_floor = min(0.5, 1.5 * math.sqrt(k / max(n, 2)))
        d_excess = max(0.0, d_rel - noise_floor)
        return self.nu / (1.0 + (d_excess / self.tau) ** 2)

    def __call__(self, alpha: int, paulis: np.ndarray) -> np.ndarray:
        k = len(paulis)
        n = int(self.counts.n[alpha])
        context = self.library.contexts[alpha]
        if n < 2:
            sigma = self.prior.covariance(alpha, paulis)
        else:
            positions = context.positions(paulis)
            zmask, sign = context.member_zmask[positions], context.member_sign[positions]
            empirical = pauli_covariance(self.counts.group_means(alpha), zmask, sign) * n / (n - 1.0)
            prior_cov = self.prior.covariance(alpha, paulis)
            nu_eff = self._effective_nu(alpha, paulis, empirical, prior_cov, n)
            sigma = (nu_eff * prior_cov + n * empirical) / (nu_eff + n)
        sigma = 0.5 * (sigma + sigma.T)
        return sigma + self.lam * np.eye(k)


def run_with_adaptive_prior(
    sel: ReframeSelector,
    rng: np.random.Generator,
    rho: float,
    delta: float,
    tau: float = 0.15,
    split_mode: str = "unconstrained",
    prune_dead: bool = False,
) -> dict:
    """Run SG-SE-CS+prior with AdaptiveDesignCovariance replacing DesignCovariance."""
    import reframe as rf_mod

    orig_cls = rf_mod.DesignCovariance

    def _factory(library, counts, prior, nu=NU, lam=LAMBDA, exact=False):
        if prior is not None and not exact:
            return AdaptiveDesignCovariance(library, counts, prior, nu=nu, lam=lam, tau=tau)
        return orig_cls(library, counts, prior, nu=nu, lam=lam, exact=exact)

    rf_mod.DesignCovariance = _factory
    try:
        return sel.run(
            rng, "FC_SE_CS", rho, delta, schedule="literal", restart_ratio=0.0,
            batch_fix=True, split_mode=split_mode, prune_dead=prune_dead,
        )
    finally:
        rf_mod.DesignCovariance = orig_cls


def build_n2_cas6e6o_snapshots(r_ang: float = 2.2) -> dict:
    """Build stretched N2 STO-3G CAS(6e,6o) (12 qubits) and extract low-overlap multireference snapshots."""
    from pyscf import ao2mo, gto, mcscf, scf
    import scipy.sparse.linalg as spla

    mol = gto.M(atom=[("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, r_ang))], basis="sto-3g", symmetry=False, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    # Active space: 6 valence electrons in 6 valence p orbitals (frozen 1s/2s core: orbitals 0..3; active: 4..9)
    mc = mcscf.CASCI(mf, 6, 6)
    e_cas = float(mc.kernel()[0])
    h1_eff, e_core = mc.get_h1eff()
    h2_eff = ao2mo.restore(1, mc.get_h2eff(), 6)

    n_sp = 6
    n_q = 12
    n_elec = 6
    h1 = np.zeros((n_q, n_q))
    h2 = np.zeros((n_q,) * 4)
    for p in range(n_sp):
        for q in range(n_sp):
            if abs(h1_eff[p, q]) >= 1e-14:
                for s in (0, 1):
                    h1[2 * p + s, 2 * q + s] = h1_eff[p, q]
    eri_p = h2_eff.transpose(0, 2, 3, 1)
    for p in range(n_sp):
        for q in range(n_sp):
            for r in range(n_sp):
                for s in range(n_sp):
                    v = eri_p[p, q, r, s]
                    if abs(v) >= 1e-14:
                        for sa in (0, 1):
                            for sb in (0, 1):
                                h2[2 * p + sa, 2 * q + sb, 2 * r + sb, 2 * s + sa] = 0.5 * v
    qham = jordan_wigner(get_fermion_operator(InteractionOperator(float(e_core), h1, h2)))
    qham.compress(1e-12)
    indices = np.asarray(sector_indices(n_q, 3, 3), dtype=np.int64)
    block = sector_block(qham, n_q, indices).real.tocsr()
    pool = uccsd_pool(n_q, n_elec)
    gens = [sector_block(g.qubit_operator, n_q, indices).real.tocsr() for g in pool]
    hf = np.zeros(indices.size)
    hf_bits = basis_index(range(n_elec), n_q)
    hf[np.searchsorted(indices, hf_bits)] = 1.0
    e_fci = float(np.linalg.eigvalsh(block.toarray())[0])

    sys_obj = AdaptSystem(f"N2_cas6e6o_r{r_ang}", n_q, n_elec, indices, block, gens, [g.label for g in pool], hf, e_fci, {})
    sys_obj.gtol = 1e-6
    steps = run_adapt(sys_obj, select=None, tolerance=CHEMICAL_ACCURACY, max_iterations=25)

    # Build shared FC library once
    comm_terms = [
        _real_terms(openfermion_qubitop_to_dict(commutator(qham, g.qubit_operator), n_q))
        for g in pool
    ]

    # Find untied snapshots with genuine low classical-replay overlap (plus FCI/CISD proxy)
    snaps = {}
    for st in steps:
        m = st.iteration
        if m < 4:
            continue
        g_abs = np.abs(st.gradients)
        g_sorted = np.sort(g_abs)[::-1]
        if g_sorted[0] < 1e-3:
            continue
        rel_gap = float((g_sorted[0] - g_sorted[1]) / g_sorted[0])
        if rel_gap < 0.04:
            continue
        psi_sec = sys_obj.state(st.ops, st.params)
        full_psi = sys_obj.full_state(psi_sec)
        c_sec = sparse_state(gens, st.ops, st.params, hf, keep=min(m + 1, indices.size))
        ov = float(abs(np.vdot(c_sec, psi_sec)) ** 2)
        c_full = sys_obj.full_state(c_sec)
        snaps[f"N2_r{r_ang}_ADAPT{m}"] = {
            "m": m, "rel_gap": rel_gap, "g1": float(g_sorted[0]), "overlap": ov,
            "gradients": st.gradients.copy(), "energy": float(st.energy),
            "ops": list(st.ops), "params": st.params.tolist(), "full_psi": full_psi,
            "sparse_full": c_full, "hf_weight": float(abs(full_psi[hf_bits]) ** 2),
        }
    return {
        "n_q": n_q, "n_elec": n_elec, "pool": pool,
        "comm_terms": comm_terms, "e_fci": e_fci, "e_cas": e_cas,
        "snaps": snaps, "n_steps": len(steps) - 1,
    }


def _build_n2_selector(n2_data, snap_key: str, cap: float = 1e10, fc_order: str = "weight"):
    snap = n2_data["snaps"][snap_key]
    ev = PauliEvaluator(snap["full_psi"])
    pool = n2_data["pool"]
    prob = GradientProblem(
        case_id=snap_key,
        state_name=snap_key,
        n_qubits=n2_data["n_q"],
        state_energy=snap["energy"],
        labels=[g.label for g in pool],
        kinds=[g.kind for g in pool],
        gradients=snap["gradients"],
        commutator_terms=n2_data["comm_terms"],
        evaluator=ev,
        metadata={"n_electrons": n2_data["n_elec"], "pool_size": len(pool)},
    )
    if fc_order != "weight":
        part1_bridge.apply_grouping(prob, fc_order)
    else:
        prob.parent_fc_groups()
    strategy = "linf" if fc_order == "linf" else "mass"
    lib = build_context_library(prob, strategy=strategy)
    oracle = OracleMoments(lib, snap["full_psi"])
    dist = np.clip(oracle.distributions_matrix().copy(), 0.0, None)
    dist /= dist.sum(axis=1, keepdims=True)
    base = build_fragment_problems(prob, lib, oracle, "II-0")
    split = build_fragment_problems(prob, lib, oracle, "II-A")
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in split]
    prior = OracleMoments(lib, snap["sparse_full"])
    sel = ReframeSelector(prob, lib, dist, base, coords, prior, cap=cap)
    return sel, snap["overlap"], snap["rel_gap"], snap["hf_weight"]


EXISTING_CASES = [
    # Low-overlap strongly correlated CISD stress states (HF prior)
    "H4_a1_CISD",
    "H4_a2_CISD",
    "H2O_str_CISD",
    # High-overlap positive controls (ensuring adaptive-nu preserves good prior speedups)
    "BeH2_r133_ADAPT9",
    "H2O_eq_ADAPT11",
]


def run_existing_chunk(state_id: str, variant: str, start: int, count: int, fc_order: str = "weight", split_mode: str = "unconstrained", prune_dead: bool = False) -> dict:
    from step4_learned_designs import setup as s4_setup

    t0 = time.perf_counter()
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    need_prior = variant in ("prior_fixed", "prior_adapt")
    strategy = "linf" if fc_order == "linf" else "mass"
    problem, library, oracle, hf_prior, base, coords = s4_setup(case, strategy, fc_order)
    dist = np.clip(oracle.distributions_matrix().copy(), 0.0, None)
    dist /= dist.sum(axis=1, keepdims=True)
    ov = None
    if need_prior:
        psi = problem.evaluator.state
        if case.endswith("_CISD"):
            sp_vec = hartree_fock_state(problem.n_qubits, problem.metadata["n_electrons"])
            prior = hf_prior
        else:
            sp_vec, _ = sparse_state_for_case(case)
            prior = OracleMoments(library, sp_vec)
        ov = float(abs(np.vdot(sp_vec, psi)) ** 2)
    else:
        prior = None
    sel = ReframeSelector(problem, library, dist, base, coords, prior, cap=1e10)
    method_tok = {"se": "FC_SE", "alt": "FC_SE_ALT", "cs_data": "FC_SE_CS_DATA", "prior_fixed": "FC_SE_CS", "prior_adapt": "FC_SE_CS"}[variant]
    tasks = reframe_run.task_list(protocol, "x", state_id, method_tok, count, start, setting_id="strict", restart_ratio=0.0, batch_fix=True, split_mode=split_mode, prune_dead=prune_dead)
    shots, cert, wrong, miss = [], 0, 0, 0
    for t in tasks:
        rng = np.random.default_rng(t["seed"])
        if variant == "prior_adapt":
            r = run_with_adaptive_prior(sel, rng, 0.0, 0.05, tau=0.15, split_mode=split_mode, prune_dead=prune_dead)
        else:
            r = sel.run(rng, method_tok, 0.0, 0.05, schedule="literal", restart_ratio=0.0, batch_fix=True, split_mode=split_mode, prune_dead=prune_dead)
        shots.append(int(r["selection_shots"]))
        cert += int(r["status"] == "certified")
        wrong += int(r["status"] == "certified" and not r["rho_good"])
        miss += int((r["block_failures"] + r["history_failures"]) > 0)
    return {
        "key": f"{state_id}__{variant}__{start}_{count}",
        "state_id": state_id, "variant": variant, "start": start, "count": count,
        "fc_order": fc_order, "split_mode": split_mode, "prune_dead": prune_dead,
        "overlap": ov, "shots": shots, "cert": cert, "wrong": wrong, "miss": miss,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


_N2_CACHE = None


def run_n2_chunk(cache_path: str, snap_key: str, variant: str, start: int, count: int, fc_order: str = "weight", split_mode: str = "unconstrained", prune_dead: bool = False) -> dict:
    import pickle

    global _N2_CACHE
    t0 = time.perf_counter()
    if _N2_CACHE is None:
        with open(cache_path, "rb") as fh:
            _N2_CACHE = pickle.load(fh)
    sel, ov, rel_gap, hf_w = _build_n2_selector(_N2_CACHE, snap_key, cap=1e10, fc_order=fc_order)
    method_tok = {"se": "FC_SE", "alt": "FC_SE_ALT", "cs_data": "FC_SE_CS_DATA", "prior_fixed": "FC_SE_CS", "prior_adapt": "FC_SE_CS"}[variant]
    shots, cert, wrong, miss = [], 0, 0, 0
    for tr in range(start, start + count):
        key = f"r4_b4_n2|{snap_key}|{method_tok}|strict|{tr}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        if variant == "prior_adapt":
            r = run_with_adaptive_prior(sel, rng, 0.0, 0.05, tau=0.15, split_mode=split_mode, prune_dead=prune_dead)
        else:
            r = sel.run(rng, method_tok, 0.0, 0.05, schedule="literal", restart_ratio=0.0, batch_fix=True, split_mode=split_mode, prune_dead=prune_dead)
        shots.append(int(r["selection_shots"]))
        cert += int(r["status"] == "certified")
        wrong += int(r["status"] == "certified" and not r["rho_good"])
        miss += int((r["block_failures"] + r["history_failures"]) > 0)
    return {
        "key": f"{snap_key}__{variant}__{start}_{count}",
        "state_id": snap_key, "variant": variant, "start": start, "count": count,
        "fc_order": fc_order, "split_mode": split_mode, "prune_dead": prune_dead,
        "overlap": ov, "rel_gap": rel_gap, "hf_weight": hf_w,
        "shots": shots, "cert": cert, "wrong": wrong, "miss": miss,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(128, os.cpu_count() or 8))
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--fc-order", choices=("weight", "mass", "linf"), default="weight")
    ap.add_argument("--split-mode", choices=("unconstrained", "convex"), default="unconstrained")
    ap.add_argument("--prune-dead", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out_file = args.out if args.out is not None else OUT_FILE
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out_file.exists():
        for rec in json.loads(out_file.read_text()):
            done[rec["key"]] = rec
        print(f"[B4] Loaded {len(done)} completed chunks from {out_file}", flush=True)

    # Build or load deterministic stretched N2 CAS(6e,6o) snapshot cache once on main process
    import pickle

    n2_r = 2.2
    n2_cache = OUT_DIR / "b4_n2_cache.pkl"
    n2_cache.parent.mkdir(parents=True, exist_ok=True)
    if n2_cache.exists():
        with open(n2_cache, "rb") as fh:
            n2_data = pickle.load(fh)
        print(f"[B4] Loaded deterministic N2 cache from {n2_cache}", flush=True)
    else:
        print(f"[B4] Building stretched N2 CAS(6e,6o) at R={n2_r} A...", flush=True)
        n2_data = build_n2_cas6e6o_snapshots(n2_r)
        with open(n2_cache, "wb") as fh:
            pickle.dump(n2_data, fh)
    n2_snaps = sorted(n2_data["snaps"].items(), key=lambda kv: kv[1]["overlap"])
    for k, v in n2_snaps:
        print(f"  N2 candidate {k}: m={v['m']} overlap={v['overlap']:.4f} hf_w={v['hf_weight']:.4f} gap={100*v['rel_gap']:.1f}% g1={v['g1']:.4f}", flush=True)
    # Pick 3 lowest-overlap untied N2 snapshots (overlap < 0.90)
    chosen_n2 = [k for k, _ in n2_snaps[:3]]
    print(f"[B4] Selected N2 snapshots: {chosen_n2}", flush=True)

    jobs = []
    variants = ("se", "alt", "cs_data", "prior_fixed", "prior_adapt")
    for st in EXISTING_CASES:
        ch = 3 if st.startswith(("BeH2", "H2O")) else 5
        for v in variants:
            for s0 in range(0, args.trials, ch):
                cnt = min(ch, args.trials - s0)
                key = f"{st}__{v}__{s0}_{cnt}"
                if key not in done:
                    jobs.append(("existing", st, v, s0, cnt))
    for sk in chosen_n2:
        for v in variants:
            for s0 in range(0, args.trials, 5):
                cnt = min(5, args.trials - s0)
                key = f"{sk}__{v}__{s0}_{cnt}"
                if key not in done:
                    jobs.append(("n2", sk, v, s0, cnt))

    print(f"[B4] Submitting {len(jobs)} chunks across {args.workers} workers (order={args.fc_order}, split={args.split_mode}, prune_dead={args.prune_dead})", flush=True)
    if not jobs:
        return

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for j in jobs:
            if j[0] == "existing":
                futs[ex.submit(run_existing_chunk, j[1], j[2], j[3], j[4], args.fc_order, args.split_mode, args.prune_dead)] = j
            else:
                futs[ex.submit(run_n2_chunk, str(n2_cache), j[1], j[2], j[3], j[4], args.fc_order, args.split_mode, args.prune_dead)] = j
        for k, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            done[rec["key"]] = rec
            if k % 4 == 0 or k == len(futs):
                tmp = out_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(list(done.values()), indent=1))
                tmp.replace(out_file)
            print(f"[B4 {k}/{len(futs)}] {rec['key']}: ov={rec.get('overlap')} mean={np.mean(rec['shots']):.3e} cert={rec['cert']}/{rec['count']} ({rec['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
