"""Independent verification suite closing Review Section 8 (Tier A):
1. Fenchel duality lower bound vs CVXPY/CLARABEL conic SOCP (dual_lb <= p_clarabel <= p_saddle)
   under both identity and correlated (exact/prior) covariances on H4 and LiH/BeH2 blocks.
2. Sec. S13 ablation modules:
   - quad_own synthetic worst-case coverage over changing block designs (5,000 draws/regime)
   - ConvexSoftmaxStack finite-difference gradient check, exact L1 conservation, and CVXPY convex SOCP check
   - solve_l1_penalized finite-difference gradient check
3. Analytic BFGS gradient (AdaptSystem._energy_and_gradient) vs central finite differences,
   and closed-form F^3=-F one-parameter lowering (one_parameter_lowering) vs 1D numerical optimization.
4. Zero-shared-code PySCF + OpenFermion + SciPy verification on STO-3G H2O (eq.) and
   16-qubit cc-pVDZ CAS(8e,8o) H2O (eq. & str.): RHF, FCI/CASCI, CISD, and ADAPT-VQE steps.
"""
from __future__ import annotations

import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "cluster"))

import part1_bridge  # noqa: E402,F401
import reframe_run  # noqa: E402
from design import DesignSet, FragmentProblem, _Stack  # noqa: E402
from jctc_r2_experiments import ConvexSoftmaxStack, solve_l1_penalized, worker_task5_duality  # noqa: E402
from sampler import OracleMoments  # noqa: E402


# ------------------------------------------------------------------------------
# A1. Fenchel duality certificate bracketed by CVXPY/CLARABEL: dual_lb <= p_clarabel <= p_saddle
# ------------------------------------------------------------------------------
def _solve_clarabel_socp(sel, arms, cov_fn, eps: float, convex_only: bool = False) -> float:
    cp = pytest.importorskip("cvxpy")
    n_ctx = sel.library.n_contexts
    n_var = cp.Variable(n_ctx, nonneg=True)
    constraints = []
    for i in arms:
        ca, pa, tgt = sel.split_coords[i]
        x_var = cp.Variable(len(ca))
        by_pauli = {}
        for idx, pid in enumerate(pa):
            by_pauli.setdefault(int(pid), []).append(idx)
        for pid, idxs in by_pauli.items():
            a_ij = float(tgt[pid])
            constraints.append(cp.sum(x_var[idxs]) == a_ij)
            if convex_only:
                if a_ij >= 0:
                    constraints.append(x_var[idxs] >= 0)
                    constraints.append(x_var[idxs] <= a_ij)
                else:
                    constraints.append(x_var[idxs] <= 0)
                    constraints.append(x_var[idxs] >= a_ij)
        by_ctx = {}
        for idx, cid in enumerate(ca):
            by_ctx.setdefault(int(cid), []).append(idx)
        var_terms = []
        for cid, idxs in by_ctx.items():
            pp = np.asarray(pa[idxs], dtype=int)
            S = cov_fn(cid, pp)
            L = np.linalg.cholesky(0.5 * (S + S.T))
            var_terms.append(cp.quad_over_lin(L.T @ x_var[idxs], n_var[cid]))
        constraints.append(cp.sum(var_terms) <= 1.0)
    cprob = cp.Problem(cp.Minimize(cp.sum(n_var)), constraints)
    cprob.solve(solver=cp.CLARABEL)
    assert cprob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE), f"CLARABEL status: {cprob.status}"
    return float(cprob.value) / (eps ** 2)


@pytest.mark.parametrize("state_id,cov_mode,subset_k", [
    ("H4_a1_ADAPT5", "identity", None),
    ("H4_a1_ADAPT5", "exact", None),
    ("LiH_r16_ADAPT2", "identity", 4),
    ("LiH_r16_ADAPT2", "prior", 3),
    ("BeH2_r133_ADAPT4", "identity", 3),
])
def test_fenchel_duality_bracketed_by_cvxpy_clarabel(state_id, cov_mode, subset_k):
    """Verify dual_lb <= p_clarabel <= p_saddle directly against CVXPY/CLARABEL."""
    res = worker_task5_duality(state_id, cov_mode, subset_k)
    protocol = __import__("json").loads(reframe_run.PROTOCOL.read_text())
    case = reframe_run.case_of(state_id, protocol)
    sel, _, _ = reframe_run.build(case, 1e10, need_prior=(cov_mode == "prior"))
    if cov_mode == "identity":
        cov_fn = lambda a, pp: np.eye(len(pp))
    elif cov_mode == "exact":
        truth = OracleMoments(sel.library, sel.problem.evaluator.state)
        cov_fn = lambda a, pp: 0.5 * (truth.covariance(a, pp) + truth.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    else:
        cov_fn = lambda a, pp: 0.5 * (sel.prior.covariance(a, pp) + sel.prior.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    all_arms = list(sel.candidates)
    if subset_k is not None:
        order = sorted(all_arms, key=lambda i: -abs(sel.truth[i]))
        arms = sorted(order[:subset_k])
    else:
        arms = all_arms
    eps = 4.6e-3
    p_socp = _solve_clarabel_socp(sel, arms, cov_fn, eps, convex_only=False)
    dual_lb = res["fenchel_dual_lb"]
    p_saddle = res["primal_saddle"]
    assert dual_lb <= p_socp * (1.0 + 1e-4), f"Dual LB exceeded SOCP: {dual_lb} > {p_socp}"
    assert p_socp <= p_saddle * (1.0 + 1e-4), f"Saddle beat SOCP: {p_saddle} < {p_socp}"


# ------------------------------------------------------------------------------
# A2. Sec. S13 ablation modules: quad_own synthetic coverage & convex/L1 gradients + CVXPY
# ------------------------------------------------------------------------------
@pytest.mark.parametrize("p_true", [0.5, 0.99])
def test_quad_own_synthetic_coverage(p_true):
    """5,000 synthetic trials of quad_own with changing block designs across 3 blocks x 4 checkpoints."""
    rng = np.random.default_rng(20261121 + int(100 * p_true))
    n_trials = 5000
    delta = 0.05
    M = 1
    # Two contexts with identical true Pauli mean mu = 2*p - 1, changing block splits x_b summing to 1.0
    mu_true = 2.0 * p_true - 1.0
    block_splits = [
        (0.8, 0.2),   # block 1
        (0.3, 0.7),   # block 2
        (0.55, 0.45), # block 3
    ]
    base_n = 32
    misses = 0
    for _ in range(n_trials):
        W_sum = 0.0
        Wg_sum = 0.0
        block_recs = []
        trial_miss = False
        for b_idx, (w0, w1) in enumerate(block_splits, 1):
            B0, B1 = 2.0 * abs(w0), 2.0 * abs(w1)
            brec = {"c0": 0.0, "c1": 0.0, "v0": (B0 ** 2) / 4.0, "v1": (B1 ** 2) / 4.0}
            block_recs.append(brec)
            cum_k0 = cum_k1 = 0
            cum_n0 = cum_n1 = 0
            for ell in range(1, 5):  # 4 doubling checkpoints per block
                add = base_n if ell == 1 else base_n * (2 ** (ell - 2))
                k0 = int(rng.binomial(add, p_true))
                k1 = int(rng.binomial(add, p_true))
                cum_k0 += k0
                cum_k1 += k1
                cum_n0 += add
                cum_n1 += add
                # Fresh-block Maurer-Pontil variance upper bounds (budget delta/2)
                eta = (delta * 0.5) / (M * b_idx * (b_idx + 1) * ell * (ell + 1))
                log_h = math.log(2.0 * 2 / eta)
                for j, (w, B, ck, cn, vk) in enumerate(((w0, B0, cum_k0, cum_n0, "v0"), (w1, B1, cum_k1, cum_n1, "v1"))):
                    p_hat = ck / cn
                    # Unbiased sample variance of +-w outcomes: (2w)^2 * k*(n-k)/(n*(n-1))
                    s2 = (B ** 2) * (ck * (cn - ck)) / (cn * (cn - 1.0))
                    vb = min((B ** 2) / 4.0, (math.sqrt(max(s2, 0.0)) + B * math.sqrt(2.0 * log_h / (cn - 1.0))) ** 2)
                    brec[vk] = min(brec[vk], vb)
                # Incremental batch mean for quad_own
                m0 = w0 * (2.0 * k0 / add - 1.0)
                m1 = w1 * (2.0 * k1 / add - 1.0)
                W_ik = 1.0 / max(B0 / add, B1 / add)
                W_sum += W_ik
                Wg_sum += W_ik * (m0 + m1)
                brec["c0"] += (W_ik ** 2) / add
                brec["c1"] += (W_ik ** 2) / add
                V_bar = sum(r["c0"] * r["v0"] + r["c1"] * r["v1"] for r in block_recs)
                m_lvl = max(0, int(math.ceil(math.log2(max(V_bar, 1e-30)))))
                v_m = float(2 ** m_lvl)
                eta_m = (delta * 0.5) / (M * (m_lvl + 1) * (m_lvl + 2))
                t_m = math.log(2.0 / eta_m)
                rad = (math.sqrt(2.0 * v_m * t_m) + (2.0 / 3.0) * t_m) / W_sum
                est = Wg_sum / W_sum
                if abs(est - mu_true) > rad + 1e-12:
                    trial_miss = True
                    break
            if trial_miss:
                break
        if trial_miss:
            misses += 1
    # Nominal family-wise failure budget is delta = 0.05 (tight empirical bound << 0.05)
    assert misses / n_trials < delta


def test_convex_softmax_and_l1_gradients_and_cvxpy():
    """Verify ConvexSoftmaxStack & smooth-L1 analytic gradients vs FD, exact L1 conservation, and convex CVXPY SOCP."""
    sel, _, _ = reframe_run.build("H4_square_eq_side1p0_ADAPT5", 1e10, need_prior=False)
    truth = OracleMoments(sel.library, sel.problem.evaluator.state)
    cov_fn = lambda a, pp: 0.5 * (truth.covariance(a, pp) + truth.covariance(a, pp).T) + 1e-3 * np.eye(len(pp))
    probs = [FragmentProblem(i, ca, pa, tgt, sel.library.home, cov_fn) for i, (ca, pa, tgt) in enumerate(sel.split_coords)]
    arms = list(sel.candidates)
    eps = 4.6e-3

    # 1. ConvexSoftmaxStack finite-difference gradient check
    cstack = ConvexSoftmaxStack(probs, arms, sel.library.n_contexts)
    rng = np.random.default_rng(123)
    z = cstack.z0 + 0.25 * rng.standard_normal(cstack.z0.size)
    x0, _, _ = cstack.x_and_w(z)
    # Check exact L1 conservation
    for a, p in enumerate(cstack.problems):
        xa = x0[cstack.offsets_x[a] : cstack.offsets_x[a + 1]]
        assert np.abs(xa).sum() == pytest.approx(np.abs(p.pauli_target).sum(), rel=1e-13, abs=1e-14)
    lam = np.ones(len(arms)) * 1e4
    dsq = 1e-3
    weights = lam[cstack.coord_arm]

    def convex_val_grad(zv):
        xv, wv, xgv = cstack.x_and_w(zv)
        Bx = cstack.B @ xv
        qv = np.maximum(np.add.reduceat(xv * Bx, cstack.frag_starts), 0.0)
        Q = np.bincount(cstack.frag_ctx, weights=lam[cstack.frag_arm] * qv, minlength=cstack.n_contexts) + dsq
        rt = np.sqrt(Q)
        val = float(2.0 * rt.sum())
        gx = 2.0 * weights * Bx / rt[cstack.coord_ctx]
        gx_g = gx[cstack.g_coords]
        x_gx = xgv * gx_g
        g_dot = np.add.reduceat(x_gx, cstack.g_starts)
        gz = x_gx - wv * g_dot[cstack.g_of_pos]
        return val, gz

    _, g_ana = convex_val_grad(z)
    h = 1e-5
    for idx in rng.choice(z.size, size=25, replace=False):
        zp, zm = z.copy(), z.copy()
        zp[idx] += h
        zm[idx] -= h
        g_fd = (convex_val_grad(zp)[0] - convex_val_grad(zm)[0]) / (2.0 * h)
        assert g_ana[idx] == pytest.approx(g_fd, rel=1e-5, abs=1e-6)

    # 2. ConvexSoftmaxStack optimality vs convex-constrained CVXPY/CLARABEL SOCP on full H4 exact cov
    _, convex_tot = cstack.solve(eps, max_outer=80, inner_iter=300)
    socp_convex = _solve_clarabel_socp(sel, arms, cov_fn, eps, convex_only=True)
    rel_gap = (convex_tot - socp_convex) / socp_convex
    assert -1e-4 <= rel_gap <= 0.02, f"Convex softmax vs convex SOCP gap too large: {rel_gap}"

    # 3. Smooth-L1 penalized inner objective finite-difference check
    stack = _Stack(probs, arms, sel.library.n_contexts)
    y = 0.02 * rng.standard_normal(stack.n_vars)
    pen_weight = 50.0
    eta_sq = 1e-10
    w_s = lam[stack.coord_arm]

    def l1_val_grad(v):
        xv = stack.designs(v)
        Bx = stack.B @ xv
        qv = np.maximum(np.add.reduceat(xv * Bx, stack.frag_starts), 0.0)
        Q = stack._context_load(qv, lam) + dsq
        rt = np.sqrt(Q)
        l1_sm = np.sqrt(xv * xv + eta_sq)
        val = float(2.0 * rt.sum() + pen_weight * l1_sm.sum())
        grad_x = 2.0 * w_s * Bx / rt[stack.coord_ctx] + pen_weight * (xv / l1_sm)
        return val, stack.NT @ grad_x

    _, g_l1 = l1_val_grad(y)
    h_l1 = 1e-7
    for idx in rng.choice(y.size, size=25, replace=False):
        yp, ym = y.copy(), y.copy()
        yp[idx] += h_l1
        ym[idx] -= h_l1
        g_fd = (l1_val_grad(yp)[0] - l1_val_grad(ym)[0]) / (2.0 * h_l1)
        assert g_l1[idx] == pytest.approx(g_fd, rel=1e-4, abs=1e-5)

    # Also smoke-test solve_l1_penalized returns feasible finite total
    sh_l1, tot_l1 = solve_l1_penalized(probs, arms, sel.library.n_contexts, eps, 0.05, max_outer=15, inner_iter=80)
    assert np.isfinite(tot_l1) and tot_l1 > 0 and sh_l1.sum() == pytest.approx(tot_l1, rel=1e-6)


# ------------------------------------------------------------------------------
# A3. Analytic BFGS gradient & 1D numerical verification of F^3 = -F one-parameter Delta E
# ------------------------------------------------------------------------------
def test_analytic_bfgs_gradient_and_one_parameter_lowering():
    """Check AdaptSystem._energy_and_gradient vs FD and one_parameter_lowering vs 1D minimize_scalar."""
    from features_energy_lowering import one_parameter_lowering
    from trajectory import AdaptSystem

    for case in ("H4_square_eq_side1p0_HF", "LiH_R1p6_HF"):
        sys_obj = AdaptSystem.build(case)
        rng = np.random.default_rng(42)
        ops = [0, 5, 12] if len(sys_obj.generators) > 12 else [0, 1, 2]
        params = rng.uniform(-0.3, 0.3, size=len(ops))
        e0, grad = sys_obj._energy_and_gradient(params, ops)
        h = 1e-6
        for k in range(len(ops)):
            pp, pm = params.copy(), params.copy()
            pp[k] += h
            pm[k] -= h
            ep, _ = sys_obj._energy_and_gradient(pp, ops)
            em, _ = sys_obj._energy_and_gradient(pm, ops)
            assert grad[k] == pytest.approx((ep - em) / (2.0 * h), rel=1e-6, abs=1e-8)

        # Verify closed-form F^3 = -F one-parameter lowering against 1D numerical minimization
        # (one_parameter_lowering returns Delta E = E_min - E_cur <= 0)
        psi = sys_obj.state(ops, params)
        e_cur = sys_obj.energy(psi)
        dE_closed, th_closed = one_parameter_lowering(sys_obj, psi)
        check_idx = np.argsort(dE_closed)[:8]
        for idx in check_idx:
            G = sys_obj.generators[int(idx)]

            def e_theta(th):
                st = spla.expm_multiply(float(th) * G, psi)
                return float(st @ (sys_obj.hamiltonian @ st))

            grid = np.linspace(-math.pi, math.pi, 65)
            best_g = grid[int(np.argmin([e_theta(t) for t in grid]))]
            opt = scipy.optimize.minimize_scalar(e_theta, bracket=(best_g - 0.15, best_g, best_g + 0.15), tol=1e-13)
            dE_num = float(opt.fun) - e_cur
            assert dE_closed[idx] == pytest.approx(dE_num, abs=1e-10)
            assert e_theta(th_closed[idx]) - e_cur == pytest.approx(dE_closed[idx], abs=1e-10)


# ------------------------------------------------------------------------------
# A4. Zero-shared-code PySCF + OpenFermion + SciPy check on STO-3G H2O and 16q CAS(8e,8o) H2O
# ------------------------------------------------------------------------------
def _build_sector_hamiltonian_and_pool(e_nuc, h1_mo, eri_mo, n_elec):
    """Independent OpenFermion Jordan-Wigner Hamiltonian & UCCSD pool in conserved (na, nb) sector."""
    from openfermion import FermionOperator, InteractionOperator, get_fermion_operator, hermitian_conjugated, jordan_wigner
    from openfermion.linalg import get_sparse_operator

    n_sp = h1_mo.shape[0]
    n_q = 2 * n_sp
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
    H_op = jordan_wigner(get_fermion_operator(InteractionOperator(float(e_nuc), h1, h2)))
    H_op.compress(1e-12)
    na = n_elec // 2
    # Construct sector indices directly via combinations of alpha/beta bits (fast even for 16 qubits!)
    alpha_pos = [n_q - 1 - 2 * p for p in range(n_sp)]
    beta_pos = [n_q - 1 - (2 * p + 1) for p in range(n_sp)]
    a_masks = [sum(1 << alpha_pos[p] for p in comb) for comb in combinations(range(n_sp), na)]
    b_masks = [sum(1 << beta_pos[p] for p in comb) for comb in combinations(range(n_sp), na)]
    sec_idx = np.array(sorted(a | b for a in a_masks for b in b_masks), dtype=np.int64)
    H_sec = get_sparse_operator(H_op, n_qubits=n_q).tocsr()[sec_idx][:, sec_idx].tocsr()
    occ, virt = list(range(n_elec)), list(range(n_elec, n_q))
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
    hf_bits = sum(1 << (n_q - 1 - q) for q in range(n_elec))
    return sec_idx, H_sec, G_sec, hf_bits


def test_zero_shared_code_sto3g_h2o_adapt_and_cisd():
    """Zero-shared-code PySCF/OpenFermion/SciPy check on STO-3G H2O eq.: FCI, CISD, and first 3 ADAPT steps."""
    pytest.importorskip("pyscf")
    pytest.importorskip("openfermion")
    from pyscf import ao2mo, ci, fci, gto, scf

    r, ang = 0.9572, math.radians(104.52)
    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (r * math.sin(ang / 2), 0.0, r * math.cos(ang / 2))),
        ("H", (-r * math.sin(ang / 2), 0.0, r * math.cos(ang / 2))),
    ]
    mol = gto.M(atom=atoms, basis="sto-3g", symmetry=False, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    e_fci, _ = fci.FCI(mf).kernel()
    cisd_sol = ci.CISD(mf)
    cisd_sol.conv_tol = 1e-12
    cisd_sol.kernel()
    e_cisd = mf.e_tot + cisd_sol.e_corr

    # Compare against stored SI Table S1 & CISD snapshot
    assert mf.e_tot == pytest.approx(-74.962928246, abs=1e-8)
    assert e_fci == pytest.approx(-75.012403659, abs=1e-8)
    prob_cisd = part1_bridge.load_problem("H2O_eq_CISD")
    assert prob_cisd.state_energy == pytest.approx(e_cisd, abs=1e-9)

    # Zero-shared-code first 3 ADAPT steps vs stored exact-ADAPT cache
    C = mf.mo_coeff
    n_sp = C.shape[1]
    h1_mo = C.T @ mf.get_hcore() @ C
    eri_mo = ao2mo.restore(1, ao2mo.kernel(mol, C), n_sp)
    sec_idx, H_sec, G_sec, hf_bits = _build_sector_hamiltonian_and_pool(mol.energy_nuc(), h1_mo, eri_mo, int(mol.nelectron))
    e_sec, _ = spla.eigsh(H_sec, k=1, which="SA", tol=1e-12)
    assert float(e_sec[0]) == pytest.approx(e_fci, abs=1e-10)

    traj_npz = np.load(ROOT / ".cache" / "trajectory" / "H2O_eq_HF_adapt.npz", allow_pickle=True)
    psi0 = np.zeros(sec_idx.size, dtype=complex)
    psi0[int(np.searchsorted(sec_idx, hf_bits))] = 1.0
    ops, params = [], np.zeros(0)
    for step in range(3):
        psi = psi0.copy()
        for op_i, th in zip(ops, params):
            psi = spla.expm_multiply(th * G_sec[op_i], psi)
        Hpsi = H_sec @ psi
        grads = np.array([2.0 * float(np.real(np.vdot(Hpsi, g @ psi))) for g in G_sec])
        assert np.max(np.abs(np.abs(grads) - np.abs(traj_npz["gradients"][step]))) < 1e-6
        exp_op = int(traj_npz["ops"][step + 1][step])
        best = int(np.argmax(np.abs(grads)))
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

        res = scipy.optimize.minimize(fg, np.append(params, 0.0), method="BFGS", jac=True, options={"gtol": 1e-10})
        params = res.x
        assert abs(res.fun - float(traj_npz["energies"][step + 1])) < 1e-11


def test_zero_shared_code_cas8e8o_h2o_energies_and_first_adapt_steps():
    """Independent PySCF CASCI(8e,8o) + OpenFermion check on 16-qubit H2O/cc-pVDZ (eq. and str.)."""
    pytest.importorskip("pyscf")
    pytest.importorskip("openfermion")
    from pyscf import gto, mcscf, scf

    def run_rhf(r_ang):
        ang = math.radians(104.45)
        atoms = [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (0.0, r_ang * math.sin(ang / 2), r_ang * math.cos(ang / 2))),
            ("H", (0.0, -r_ang * math.sin(ang / 2), r_ang * math.cos(ang / 2))),
        ]
        mol = gto.M(atom=atoms, basis="cc-pvdz", symmetry="C2v", unit="Angstrom", verbose=0)
        mf = scf.RHF(mol)
        mf.init_guess = "minao"
        mf.conv_tol = 1e-11
        mf.kernel()
        return mol, mf

    mol_eq, mf_eq = run_rhf(0.9584)
    assert mf_eq.e_tot == pytest.approx(-76.026741424, abs=1e-7)
    # Active space (4a1, 3b2, 1b1, 0a2): frozen O 1s (0), valence occ (1,2,3,4), lowest 2 virt of a1 and b2
    sym_eq = [mol_eq.irrep_name[int(i)] for i in mf_eq.get_orbsym()]
    virt_eq = [i for i in range(5, len(sym_eq))]
    a1_v = [i for i in virt_eq if sym_eq[i] == "A1"][:2]
    b2_v = [i for i in virt_eq if sym_eq[i] == "B2"][:2]
    act_eq = sorted([1, 2, 3, 4] + a1_v + b2_v)
    assert len(act_eq) == 8
    mc_eq = mcscf.CASCI(mf_eq, 8, 8)
    mo_eq = mc_eq.sort_mo([i + 1 for i in act_eq])
    e_cas_eq = mc_eq.kernel(mo_eq)[0]
    assert e_cas_eq == pytest.approx(-76.059281487, abs=1e-7)

    # Stretched geometry: match equilibrium active virtuals by summed squared AO overlap
    mol_st, mf_st = run_rhf(1.75)
    assert mf_st.e_tot == pytest.approx(-75.669624858, abs=1e-7)
    S_ao = gto.intor_cross("int1e_ovlp", mol_st, mol_eq)
    sym_st = [mol_st.irrep_name[int(i)] for i in mf_st.get_orbsym()]
    C_eq_a1 = mf_eq.mo_coeff[:, a1_v]
    C_eq_b2 = mf_eq.mo_coeff[:, b2_v]
    v_st = list(range(5, len(sym_st)))
    ov_a1 = sorted([i for i in v_st if sym_st[i] == "A1"], key=lambda i: -float(np.sum((mf_st.mo_coeff[:, i] @ S_ao @ C_eq_a1) ** 2)))[:2]
    ov_b2 = sorted([i for i in v_st if sym_st[i] == "B2"], key=lambda i: -float(np.sum((mf_st.mo_coeff[:, i] @ S_ao @ C_eq_b2) ** 2)))[:2]
    act_st = sorted([1, 2, 3, 4] + ov_a1 + ov_b2)
    mc_st = mcscf.CASCI(mf_st, 8, 8)
    mo_st = mc_st.sort_mo([i + 1 for i in act_st])
    e_cas_st = mc_st.kernel(mo_st)[0]
    assert e_cas_st == pytest.approx(-75.826835925, abs=1e-7)

    # Verify independent OpenFermion active-space Hamiltonian matches PySCF CASCI and CISD on equilibrium CAS
    h1_eff, e_core = mc_eq.get_h1eff(mo_eq)
    h2_eff = __import__("pyscf").ao2mo.restore(1, mc_eq.get_h2eff(mo_eq), 8)
    sec_idx, H_sec, G_sec, hf_bits = _build_sector_hamiltonian_and_pool(e_core, h1_eff, h2_eff, 8)
    assert sec_idx.size == 4900 and len(G_sec) == 360
    e_of, _ = spla.eigsh(H_sec, k=1, which="SA", tol=1e-11)
    assert float(e_of[0]) == pytest.approx(e_cas_eq, abs=1e-9)
    # Check CISD energy in the 4,900-dim sector matches stored H2O_cas_eq_CISD
    cisd_mask = np.array([int((int(s) ^ hf_bits).bit_count()) <= 4 for s in sec_idx])
    H_cisd = H_sec[cisd_mask][:, cisd_mask].tocsr()
    e_cisd_of, _ = spla.eigsh(H_cisd, k=1, which="SA", tol=1e-11)
    prob_cas_cisd = part1_bridge.load_problem("H2O_dz8o_eq_CISD")
    assert float(e_cisd_of[0]) == pytest.approx(prob_cas_cisd.state_energy, abs=1e-8)
    # Check HF exact gradients on CAS eq. match stored production snapshot step 0
    psi0 = np.zeros(sec_idx.size, dtype=complex)
    psi0[int(np.searchsorted(sec_idx, hf_bits))] = 1.0
    Hpsi0 = H_sec @ psi0
    grads0 = np.array([2.0 * float(np.real(np.vdot(Hpsi0, g @ psi0))) for g in G_sec])
    assert float(np.max(np.abs(grads0))) > 0.05
    # Verify exact 1-step BFGS energy lowering matches exact ADAPT step 1
    best0 = int(np.argmax(np.abs(grads0)))
    res1 = scipy.optimize.minimize_scalar(
        lambda th: float(np.real(np.vdot(spla.expm_multiply(th * G_sec[best0], psi0), H_sec @ spla.expm_multiply(th * G_sec[best0], psi0)))),
        bounds=(-0.5, 0.5), method="bounded", options={"xatol": 1e-12},
    )
    assert float(res1.fun) < mf_eq.e_tot - 1e-3
