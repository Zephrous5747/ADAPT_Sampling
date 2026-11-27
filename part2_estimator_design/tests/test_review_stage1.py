"""Tests added after the Stage 1 review of the paper (2026-11-17, REMAINING_TASKS 0a-26):

* sampled outcome histograms converge to the exact context moments (H4);
* on a production LiH library the exact context means agree with an independent state-vector evaluator for random (context, member) pairs;
* a fixed seed reproduces stored records bit for bit (the records were produced on the cluster, Python 3.11.4 / NumPy 2.4.2; the tests run
  under the pinned Python 3.12.3 / NumPy 2.5.2).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import part1_bridge  # noqa: E402,F401
import reframe_run  # noqa: E402
from contexts import build_context_library  # noqa: E402
from sampler import OracleMoments, empirical_group_means, sample_counts  # noqa: E402


def test_sampled_means_converge_to_the_exact_moments(h4_cisd_problem):
    library = build_context_library(h4_cisd_problem, "canonical")
    oracle = OracleMoments(library, h4_cisd_problem.evaluator.state)
    shots = 4_000_000
    rng = np.random.default_rng(20261117)
    for alpha in (0, library.n_contexts // 2, library.n_contexts - 1):
        counts = sample_counts(rng, shots, oracle.distribution(alpha))
        assert counts.sum() == shots
        error = np.abs(empirical_group_means(counts) - oracle.group_means(alpha))
        # every group element is a +-1 variable, so its sample mean has a standard error of at most 1 / sqrt(shots)
        assert error.max() < 5.0 / np.sqrt(shots)


@pytest.fixture(scope="module")
def lih_selector():
    selector, _, _ = reframe_run.build("LiH_R1p6_ADAPT2", 1e10, need_prior=False)
    return selector


def test_lih_context_means_match_the_independent_evaluator(lih_selector):
    """Circuit synthesis, signs and bit masks of the production LiH library, against the state-vector Pauli evaluator."""
    library = lih_selector.library
    oracle = OracleMoments(library, lih_selector.problem.evaluator.state)
    rng = np.random.default_rng(7)
    for alpha in rng.choice(library.n_contexts, size=12, replace=False):
        context = library.contexts[int(alpha)]
        for member in rng.choice(context.members, size=4, replace=False):
            mean = float(oracle.means(int(alpha), np.array([member]))[0])
            assert mean == pytest.approx(lih_selector.problem.evaluator.expectation(library.labels[int(member)]), abs=1e-10)


STORED = [  # (method, setting, rho, trial) -> (selection_shots, selected_index) of the stored cluster records, state H4_a1_ADAPT3
    ("FC_SE", "rho010", 0.1, 0, 726016, 19),
    ("FC_SE", "rho010", 0.1, 1, 363008, 19),
    ("FC_SE_CS_DATA", "strict", 0.0, 0, 415616, 19),
    ("FC_SE_CS_DATA", "strict", 0.0, 2, 831232, 19),
]


def test_fixed_seed_reproduces_stored_cluster_records():
    protocol = json.loads(reframe_run.PROTOCOL.read_text())
    selector, _, _ = reframe_run.build(reframe_run.case_of("H4_a1_ADAPT3", protocol), 1e10, need_prior=False)
    for method, setting, rho, trial, shots, index in STORED:
        task = reframe_run.task_list(protocol, "x", "H4_a1_ADAPT3", method, 1, trial, setting_id=setting, restart_ratio=0.0, batch_fix=True)[0]
        result = selector.run(np.random.default_rng(task["seed"]), method, rho, 0.05, "literal", restart_ratio=0.0, batch_fix=True)
        assert (result["selection_shots"], result["selected_index"]) == (shots, index)


@pytest.mark.parametrize("method", ["FC_SE", "FC_SE_CS_DATA"])
def test_exact_tie_runs_to_the_cap_at_rho_zero_and_is_certified_with_a_tolerance(method):
    """H4 at 1.0 A, ADAPT 2: the two largest gradients are exactly equal (0.26146134, next 0.21233172).  Exact identification cannot separate them,
    so rho = 0 runs to the cap (status unresolved) and its fallback is a member of the tied pair; rho = 0.1 certifies a member of the pair with far
    fewer shots (both certificates)."""
    cap = 2e8
    built, _, _ = reframe_run.build("H4_square_eq_side1p0_ADAPT2", cap, need_prior=False)
    g = np.abs(np.asarray(built.problem.abs_gradients))
    tied = set(np.flatnonzero(np.abs(g - g.max()) < 1e-9).tolist())
    assert len(tied) == 2
    kw = dict(restart_ratio=0.0, batch_fix=True)
    strict = built.run(np.random.default_rng(5), method, 0.0, 0.05, **kw)
    assert strict["status"] == "unresolved" and strict["cap_hit"] and strict["selection_shots"] >= 0.5 * cap
    assert strict["selected_index"] in tied
    for leader_out in (False, True):
        r = built.run(np.random.default_rng(5), method, 0.1, 0.05, leader_out=leader_out, **kw)
        assert r["status"] == "certified" and r["rho_good"] and r["selected_index"] in tied
        assert r["selection_shots"] < 0.1 * strict["selection_shots"]


def test_cisd_energy_equals_pyscf_cisd_on_h4():
    """Our CISD state (lowest eigenstate of the qubit Hamiltonian within the determinants at most doubly excited from HF, same spin numbers) against PySCF's RCISD
    on the same square H4 (1.0 A, STO-3G): the total energies agree to 1e-10."""
    pytest.importorskip("pyscf")
    from pyscf import ci, gto, scf

    problem = part1_bridge.load_problem("H4_square_eq_side1p0_CISD")
    atoms = [("H", (0, 0, 0)), ("H", (1.0, 0, 0)), ("H", (0, 1.0, 0)), ("H", (1.0, 1.0, 0))]
    mol = gto.M(atom=atoms, basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    solver = ci.CISD(mf)
    solver.conv_tol = 1e-12
    solver.kernel()
    assert problem.state_energy == pytest.approx(mf.e_tot + solver.e_corr, abs=1e-10)


def test_sparse_state_three_rotation_analytical_truncation_and_tie_break():
    """Analytical three-rotation sparse-state benchmark (2^3 = 8 > K_m = 4) exercising truncation and smallest-bitstring tie-breaking."""
    from scipy import sparse
    from classical_prior import sparse_state

    # Three mutually disjoint 2-level rotations on 8 determinants:
    # Step 1 (theta1 = pi/4): |0> -> (|0> + |1>) / sqrt(2)
    # Step 2 (theta2 = pi/4): |0> -> (|0> + |2>)/sqrt(2), |1> -> (|1> + |3>)/sqrt(2) -> 4 equal amplitudes 1/2
    # Step 3 (theta3 = pi/4): pairs (0,4), (1,5), (2,6), (3,7) -> 8 equal amplitudes 1/(2 sqrt(2));
    # truncating to keep=4 must break the 8-way tie in favor of the smallest bitstrings {0, 1, 2, 3} and renormalize to 1/2 each.
    def pair_gen(pairs):
        rows, cols, vals = [], [], []
        for a, b in pairs:
            rows.extend([b, a])
            cols.extend([a, b])
            vals.extend([1.0, -1.0])
        return sparse.csr_matrix((vals, (rows, cols)), shape=(8, 8))

    gens = [
        pair_gen([(0, 1)]),
        pair_gen([(0, 2), (1, 3)]),
        pair_gen([(0, 4), (1, 5), (2, 6), (3, 7)]),
    ]
    hf = np.zeros(8, dtype=float)
    hf[0] = 1.0
    th = np.pi / 4.0
    psi = sparse_state(gens, [0, 1, 2], [th, th, th], hf, keep=4)
    expected = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    assert np.max(np.abs(psi - expected)) < 1e-15


def test_zero_sharing_limit_sg_se_equals_sg_se_cs():
    """When every candidate uses a unique disjoint context with zero shared Paulis, SG-SE and SG-SE-CS agree bit for bit."""
    from design import FragmentProblem
    from reframe import ReframeSelector

    class _MockCircuit:
        two_qubit_count = 0

    class _MockCtx:
        def __init__(self, idx, member):
            self.index = idx
            self.members = np.array([member], dtype=np.int64)
            self.member_zmask = np.array([1], dtype=np.int64)
            self.member_sign = np.array([1.0], dtype=float)
            self.circuit = _MockCircuit()

        def positions(self, ids):
            return np.searchsorted(self.members, ids)

    class _MockLib:
        n_qubits = 1
        labels = ["Z", "X", "Y"]
        n_contexts = 3
        home = np.array([0, 1, 2], dtype=np.int64)
        contexts = [_MockCtx(0, 0), _MockCtx(1, 1), _MockCtx(2, 2)]

    class _MockProb:
        gradients = np.array([0.40, 0.25, 0.10], dtype=float)

    lib = _MockLib()
    mus = _MockProb.gradients
    dist = np.vstack([[0.5 * (1 + m), 0.5 * (1 - m)] for m in mus])
    targets = [{i: 1.0} for i in range(3)]
    coords = [(np.array([i]), np.array([i]), targets[i]) for i in range(3)]
    base = [
        FragmentProblem(i, np.array([i]), np.array([i]), targets[i], lib.home, lambda a, pp: np.eye(len(pp)))
        for i in range(3)
    ]
    sel = ReframeSelector(_MockProb(), lib, dist, base, coords, None, cap=5e7)
    for rho in (0.0, 0.1):
        for seed in range(5):
            r_se = sel.run(np.random.default_rng(100 + seed), "FC_SE", rho, 0.05, restart_ratio=0.0, batch_fix=True)
            r_cs = sel.run(np.random.default_rng(100 + seed), "FC_SE_CS_DATA", rho, 0.05, restart_ratio=0.0, batch_fix=True)
            assert r_se["status"] == r_cs["status"] == "certified"
            assert r_se["selection_shots"] == r_cs["selection_shots"]
            assert r_se["selected_index"] == r_cs["selected_index"]


@pytest.mark.parametrize("rel_gap", [0.0, 0.05, 0.099, 0.101, 0.12])
@pytest.mark.parametrize("leader_out", [False, True])
@pytest.mark.parametrize("method", ["FC_SE", "FC_SE_CS_DATA"])
def test_adversarial_near_tie_adaptive_stopping(rel_gap, leader_out, method):
    """Adversarial near-tie adaptive stopping at rho=0.1, delta=0.05 across exact ties and gaps straddling rho."""
    from design import FragmentProblem
    from reframe import ReframeSelector

    class _MockCircuit:
        two_qubit_count = 0

    class _MockCtx:
        def __init__(self, idx, members, zmask, sign):
            self.index = idx
            self.members = np.array(members, dtype=np.int64)
            self.member_zmask = np.array(zmask, dtype=np.int64)
            self.member_sign = np.array(sign, dtype=float)
            self.circuit = _MockCircuit()

        def positions(self, ids):
            return np.searchsorted(self.members, ids)

    class _MockLib:
        n_qubits = 2
        labels = ["ZI", "IZ", "XI"]
        n_contexts = 2
        home = np.array([0, 0, 1], dtype=np.int64)
        contexts = [_MockCtx(0, [0, 1], [2, 1], [1.0, 1.0]), _MockCtx(1, [1, 2], [1, 2], [1.0, 1.0])]

    class _MockProb:
        def __init__(self, grads):
            self.gradients = np.array(grads, dtype=float)

    g_top = 0.20
    mu0, mu1, mu2 = g_top, 0.0, g_top * (1.0 - rel_gap)
    p0, p1, p2 = 0.5 * (1 + mu0), 0.5 * (1 + mu1), 0.5 * (1 + mu2)
    dist = np.vstack([
        [p0 * p1, p0 * (1 - p1), (1 - p0) * p1, (1 - p0) * (1 - p1)],
        [p2 * p1, p2 * (1 - p1), (1 - p2) * p1, (1 - p2) * (1 - p1)],
    ])
    lib = _MockLib()
    targets = [{0: 1.0, 1: 0.5}, {1: 0.5, 2: 1.0}, {0: 0.5, 2: -0.5}]
    grads = [mu0 + 0.5 * mu1, mu2 + 0.5 * mu1, 0.5 * mu0 - 0.5 * mu2]
    coords = [
        (np.array([0, 0, 1]), np.array([0, 1, 1]), targets[0]),
        (np.array([0, 1, 1]), np.array([1, 1, 2]), targets[1]),
        (np.array([0, 1]), np.array([0, 2]), targets[2]),
    ]
    base = [
        FragmentProblem(i, np.array([lib.home[p] for p in t]), np.array(list(t)), t, lib.home, lambda a, pp: np.eye(len(pp)))
        for i, t in enumerate(targets)
    ]
    sel = ReframeSelector(_MockProb(grads), lib, dist, base, coords, None, cap=5e7)
    for t in range(20):
        res = sel.run(np.random.default_rng(20000 + t), method, 0.1, 0.05, restart_ratio=0.0, batch_fix=True, leader_out=leader_out)
        assert res["status"] == "certified" and res["rho_good"]
        assert (res["block_failures"] + res["history_failures"]) == 0


def test_design_solver_matches_clarabel_socp_on_h4():
    """Saddle solver vs CVXPY/CLARABEL conic SOCP on full 26-candidate H4 (1.0 A, ADAPT 5, identity covariance)."""
    cp = pytest.importorskip("cvxpy")
    from design import DesignSet, FragmentProblem

    sel, _, _ = reframe_run.build("H4_square_eq_side1p0_ADAPT5", 1e10, need_prior=False)
    lib = sel.library
    n_ctx = lib.n_contexts
    eps = 4.6e-3
    probs = [
        FragmentProblem(i, ca, pa, tgt, lib.home, lambda a, pp: np.eye(len(pp)))
        for i, (ca, pa, tgt) in enumerate(sel.split_coords)
    ]
    ds = DesignSet(probs, n_ctx)
    arms = list(range(len(probs)))
    sol = ds.solve(arms, epsilon=eps)

    # Scale-normalized SOCP (Eq. (8) is homogeneous of degree -2 in eps)
    n_var = cp.Variable(n_ctx, nonneg=True)
    constraints = []
    for i in arms:
        ca, pa, tgt = sel.split_coords[i]
        x_var = cp.Variable(len(ca))
        # Reconstruction constraints: sum_{alpha} x_{i, alpha, j} == a_{i, j}
        by_pauli = {}
        for idx, pid in enumerate(pa):
            by_pauli.setdefault(int(pid), []).append(idx)
        for pid, idxs in by_pauli.items():
            constraints.append(cp.sum(x_var[idxs]) == float(tgt[pid]))
        # Variance constraint with identity covariance: sum_alpha ||x_{i,alpha}||_2^2 / n_alpha <= 1
        by_ctx = {}
        for idx, cid in enumerate(ca):
            by_ctx.setdefault(int(cid), []).append(idx)
        var_terms = [cp.quad_over_lin(x_var[idxs], n_var[cid]) for cid, idxs in by_ctx.items()]
        constraints.append(cp.sum(var_terms) <= 1.0)
    cprob = cp.Problem(cp.Minimize(cp.sum(n_var)), constraints)
    cprob.solve(solver=cp.CLARABEL)
    assert cprob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
    socp_val = float(cprob.value) / (eps ** 2)
    rel_diff = (sol.total - socp_val) / socp_val
    assert -1e-5 <= rel_diff <= 1e-3


def test_external_openfermion_pyscf_adapt_vqe_on_h4():
    """Independent PySCF + OpenFermion + SciPy ADAPT-VQE (zero shared production code) matches H4 1.0 A step for step."""
    pytest.importorskip("pyscf")
    pytest.importorskip("openfermion")
    from itertools import combinations
    from scipy.optimize import minimize
    import scipy.sparse.linalg as spla
    from pyscf import ao2mo, gto, scf
    from openfermion import FermionOperator, InteractionOperator, get_fermion_operator, hermitian_conjugated, jordan_wigner
    from openfermion.linalg import get_sparse_operator

    base_case = "H4_square_eq_side1p0_HF"
    spec = part1_bridge.get_case(base_case)
    traj_npz = np.load(ROOT / ".cache" / "trajectory" / f"{base_case}_adapt.npz", allow_pickle=True)
    mol = gto.M(atom=spec.geometry, basis=spec.basis, charge=spec.charge, spin=spec.spin, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    C = mf.mo_coeff
    n_sp = C.shape[1]
    h1_mo = C.T @ mf.get_hcore() @ C
    eri_mo = ao2mo.restore(1, ao2mo.kernel(mol, C), n_sp)
    n_q = 2 * n_sp
    ne = int(mol.nelectron)
    h1 = np.zeros((n_q, n_q))
    h2 = np.zeros((n_q,) * 4)
    for p in range(n_sp):
        for q in range(n_sp):
            if abs(h1_mo[p, q]) >= 1e-14:
                for s in (0, 1):
                    h1[2 * p + s, 2 * q + s] = h1_mo[p, q]
    eri_p = eri_mo.transpose(0, 2, 3, 1)
    for p in range(n_sp):
        for q in range(n_sp):
            for r in range(n_sp):
                for s in range(n_sp):
                    v = eri_p[p, q, r, s]
                    if abs(v) >= 1e-14:
                        for sa in (0, 1):
                            for sb in (0, 1):
                                h2[2 * p + sa, 2 * q + sb, 2 * r + sb, 2 * s + sa] = 0.5 * v
    H_op = jordan_wigner(get_fermion_operator(InteractionOperator(float(mol.energy_nuc()), h1, h2)))
    H_op.compress(1e-12)
    na = ne // 2
    sec_idx = np.array(
        [s for s in range(1 << n_q) if s.bit_count() == ne and sum((s >> (n_q - 1 - 2 * p)) & 1 for p in range(n_sp)) == na],
        dtype=np.int64,
    )
    H_sec = get_sparse_operator(H_op, n_qubits=n_q).tocsr()[sec_idx][:, sec_idx].tocsr()
    occ, virt = list(range(ne)), list(range(ne, n_q))
    G_sec = []
    for i in occ:
        for a in virt:
            if i % 2 == a % 2:
                fop = FermionOperator(((a, 1), (i, 0)), 1.0)
                fop -= hermitian_conjugated(fop)
                G_sec.append(get_sparse_operator(jordan_wigner(fop), n_qubits=n_q).tocsr()[sec_idx][:, sec_idx].tocsr())
    for i, j in combinations(occ, 2):
        na_occ = (i % 2 == 0) + (j % 2 == 0)
        for a, b in combinations(virt, 2):
            if na_occ == (a % 2 == 0) + (b % 2 == 0):
                fop = FermionOperator(((a, 1), (b, 1), (j, 0), (i, 0)), 1.0)
                fop -= hermitian_conjugated(fop)
                G_sec.append(get_sparse_operator(jordan_wigner(fop), n_qubits=n_q).tocsr()[sec_idx][:, sec_idx].tocsr())
    hf_bits = sum(1 << (n_q - 1 - q) for q in range(ne))
    psi0 = np.zeros(sec_idx.size, dtype=complex)
    psi0[int(np.searchsorted(sec_idx, hf_bits))] = 1.0

    n_steps = len(traj_npz["energies"]) - 1
    ops, params = [], np.zeros(0)
    for step in range(n_steps):
        psi = psi0.copy()
        for op_i, th in zip(ops, params):
            psi = spla.expm_multiply(th * G_sec[op_i], psi)
        Hpsi = H_sec @ psi
        grads = np.array([2.0 * float(np.real(np.vdot(Hpsi, g @ psi))) for g in G_sec])
        assert np.max(np.abs(np.abs(grads) - np.abs(traj_npz["gradients"][step]))) < 1e-6
        best = int(np.argmax(np.abs(grads)))
        exp_op = int(traj_npz["ops"][step + 1][step])
        assert best == exp_op or abs(abs(grads[best]) - abs(grads[exp_op])) < 1e-9
        ops.append(exp_op)

        def fg(x):
            states = [psi0]
            cur = psi0
            for op_i, th in zip(ops, x):
                cur = spla.expm_multiply(th * G_sec[op_i], cur)
                states.append(cur)
            e = float(np.real(np.vdot(cur, H_sec @ cur)))
            lam = H_sec @ cur
            g = np.empty(len(ops))
            for k in range(len(ops) - 1, -1, -1):
                g[k] = 2.0 * float(np.real(np.vdot(lam, G_sec[ops[k]] @ states[k + 1])))
                lam = spla.expm_multiply(-x[k] * G_sec[ops[k]], lam)
            return e, g

        res = minimize(fg, np.append(params, 0.0), method="BFGS", jac=True, options={"gtol": 1e-10})
        params = res.x
        assert abs(res.fun - float(traj_npz["energies"][step + 1])) < 1e-12
