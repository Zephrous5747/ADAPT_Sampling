"""Export compact archived CAS(8e,8o) active orbital coefficients, effective 1e/2e integrals,
and 40-step exact-gradient ADAPT trajectory CSVs into runs/H2O_dz8o_{eq,str}_HF/.

Reconstructs the exact PySCF active-space MO coefficients and effective integrals via
src/cases_window.py, verifies exact E_HF, E_CASCI, and non-identity Jordan-Wigner Pauli
term count (n_terms_nonid = 1,904; 1,905 including identity) against SI Table S1,
records the non-identity Pauli-string SHA-256 under scripts/reframe_run.py's serialization
(reporting parity vs. runs/reframe_pd/fixed_cas/; note that RHF orbital sign gauges across
PySCF/BLAS builds can differ in hash while preserving exact energies and term counts), and writes:
  - runs/H2O_dz8o_{eq,str}_HF/H2O_dz8o_{eq,str}_cas8e8o_integrals.npz (~11 KB each)
  - runs/H2O_dz8o_{eq,str}_HF/H2O_dz8o_{eq,str}_HF_adapt_trajectory.csv (~2 KB each)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
for p in (ROOT / "src", REPO / "part1_full_reproducibility_package" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pyscf import ao2mo, fci, gto, mcscf  # noqa: E402
from cases_window import BASIS, GEOMETRIES, NCORE, VIRT, _inplane_b, _irreps, _pick, _rhf, water  # noqa: E402
from chemistry import _spin_orbital_tensors  # noqa: E402
from openfermion import InteractionOperator, get_fermion_operator, jordan_wigner  # noqa: E402

# Published SI Table S1 reference values for H2O/cc-pVDZ CAS(8e,8o)
EXPECTED_CAS = {
    "eq": {"e_hf": -76.026741424, "e_casci": -76.059281487, "n_terms_nonid": 1904, "state_id": "H2O_cas_eq_ADAPT10"},
    "str": {"e_hf": -75.669624858, "e_casci": -75.826835925, "n_terms_nonid": 1904, "state_id": "H2O_cas_str_ADAPT10"},
}


def _jw_summary(ecore: float, h1: np.ndarray, eri: np.ndarray, n_qubits: int) -> tuple[int, int, str]:
    """Return (n_terms_total, n_terms_nonid, reframe_hamiltonian_sha256).

    Uses the exact same non-identity Pauli-string serialization as scripts/reframe_run.py
    (sha(sorted(terms.items())) where keys are n_qubits-char IXZY strings excluding I...I).
    """
    one_body, two_body = _spin_orbital_tensors(h1, eri)
    qop = jordan_wigner(get_fermion_operator(InteractionOperator(ecore, one_body, two_body)))
    qop.compress(abs_tol=1e-12)
    n_total = len(qop.terms)
    terms: dict[str, float] = {}
    for k, v in qop.terms.items():
        if abs(v) <= 1e-12:
            continue
        chars = ["I"] * n_qubits
        for q, p in k:
            chars[q] = p
        lbl = "".join(chars)
        if set(lbl) != {"I"}:
            terms[lbl] = float(np.real(v))
    payload = json.dumps(sorted(terms.items()), sort_keys=True, default=str).encode()
    return n_total, len(terms), hashlib.sha256(payload).hexdigest()


def export_cas_data() -> None:
    basis = BASIS["dz"]
    guess = "minao"
    prev = None
    counts = {}

    for tag in ("eq", "str"):
        r = GEOMETRIES[tag]
        mol = gto.M(atom=water(r), basis=basis, symmetry=True, unit="Angstrom", verbose=0)
        mf = _rhf(mol, guess)
        irr = _irreps(mol, mf)
        nocc = mol.nelectron // 2

        if prev is None:
            b_in = _inplane_b(mol)
            b_out = "B1" if b_in == "B2" else "B2"
            counts = {}
            for i in range(NCORE, nocc):
                counts[irr[i]] = counts.get(irr[i], 0) + 1
            for name, k in VIRT["8o"].items():
                name = {"Bin": b_in, "Bout": b_out}.get(name, name)
                counts[name] = counts.get(name, 0) + k
            core, occ, vir, irr = _pick(mol, mf, counts)
        else:
            core, occ, vir, irr = _pick(mol, mf, counts, prev[:2], prev[2])

        win = occ + vir
        norb, nelec = len(win), mol.nelectron - 2 * len(core)
        mc = mcscf.CASCI(mf, norb, nelec)
        order = list(core) + list(win) + [i for i in range(mf.mo_coeff.shape[1]) if i not in core and i not in win]
        mo = mf.mo_coeff[:, order]
        h1, ecore = mc.get_h1eff(mo)
        eri = ao2mo.restore(1, mc.get_h2eff(mo), norb)
        e_fci = float(fci.direct_spin1.kernel(h1, eri, norb, nelec, ecore=ecore, conv_tol=1e-12, max_cycle=300)[0])

        mo_core = mf.mo_coeff[:, core]
        mo_active = mf.mo_coeff[:, win]
        ao_labels = np.asarray(mol.ao_labels(), dtype=str)
        irreps = np.asarray([irr[i] for i in win], dtype=str)
        coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=float)
        atoms = np.asarray([mol.atom_symbol(i) for i in range(mol.natm)], dtype=str)

        out_dir = ROOT / "runs" / f"H2O_dz8o_{tag}_HF"
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_out = out_dir / f"H2O_dz8o_{tag}_cas8e8o_integrals.npz"
        n_terms_total, n_terms_nonid, jw_sha = _jw_summary(float(ecore), h1, eri, 2 * norb)

        # Explicit fail-loud verification against SI Table S1 & archived fixed_cas records
        exp = EXPECTED_CAS[tag]
        if abs(float(mf.e_tot) - exp["e_hf"]) > 1e-6:
            raise ValueError(f"{tag}: E_HF mismatch {mf.e_tot:.9f} vs expected {exp['e_hf']:.9f}")
        if abs(e_fci - exp["e_casci"]) > 1e-6:
            raise ValueError(f"{tag}: E_CASCI mismatch {e_fci:.9f} vs expected {exp['e_casci']:.9f}")
        if n_terms_nonid != exp["n_terms_nonid"]:
            raise ValueError(f"{tag}: JW n_terms_nonid mismatch {n_terms_nonid} vs expected {exp['n_terms_nonid']}")

        sha_status = "no_archive_file"
        arch_rec = ROOT / "runs" / "reframe_pd" / "fixed_cas" / f"{exp['state_id']}__FC_SE__strict.jsonl"
        if arch_rec.exists():
            rec_sha = json.loads(arch_rec.read_text(encoding="utf-8").splitlines()[0])["hamiltonian_sha256"]
            sha_status = "EXACT_MATCH" if jw_sha == rec_sha else f"orbital_gauge_diff({jw_sha[:8]}_vs_{rec_sha[:8]})"

        tmp_npz = out_dir / f".H2O_dz8o_{tag}_cas8e8o_integrals.tmp.npz"
        np.savez_compressed(
            tmp_npz,
            atoms=atoms,
            coords_angstrom=coords,
            basis=np.asarray(basis),
            ao_labels=ao_labels,
            core_indices=np.asarray(core, dtype=np.int64),
            active_indices=np.asarray(win, dtype=np.int64),
            active_irreps=irreps,
            mo_coeff_core=mo_core,
            mo_coeff_active=mo_active,
            h1_eff=h1,
            eri_eff=eri,
            ecore=np.asarray(float(ecore)),
            e_hf=np.asarray(float(mf.e_tot)),
            e_casci=np.asarray(e_fci),
            nuclear_repulsion=np.asarray(float(mol.energy_nuc())),
            jw_n_terms_total=np.asarray(int(n_terms_total)),
            jw_n_terms_nonid=np.asarray(int(n_terms_nonid)),
            jw_hamiltonian_sha256=np.asarray(jw_sha),
        )
        os.replace(tmp_npz, npz_out)
        print(
            f"Wrote {npz_out.relative_to(ROOT)} ({npz_out.stat().st_size / 1024:.1f} KB) | "
            f"E_HF={mf.e_tot:.9f}, E_CASCI={e_fci:.9f}, n_terms={n_terms_total} ({n_terms_nonid} non-I), "
            f"sha={sha_status}, mo_active={mo_active.shape}"
        )

        # Export compact 40-step exact-gradient ADAPT trajectory CSV from runs/energy_policies/
        pol_path = ROOT / "runs" / "energy_policies" / f"H2O_dz8o_{tag}_HF" / "policy_exact.jsonl"
        if pol_path.exists():
            row = json.loads(pol_path.read_text(encoding="utf-8").splitlines()[0])
            errs = [float(x) for x in row["energy_errors"]]
            sel = list(row.get("selected", []))
            evals = list(row.get("evaluations", []))
            csv_out = out_dir / f"H2O_dz8o_{tag}_HF_adapt_trajectory.csv"
            tmp_csv = out_dir / f".H2O_dz8o_{tag}_HF_adapt_trajectory.tmp.csv"
            with open(tmp_csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["step", "energy_eh", "casci_error_meh", "chosen_op_index", "bfgs_evaluations"])
                for step, err in enumerate(errs):
                    e_step = e_fci + err
                    op_idx = sel[step - 1] if (step > 0 and step - 1 < len(sel)) else ""
                    ev_cnt = evals[step - 1] if (step > 0 and step - 1 < len(evals)) else ""
                    w.writerow([step, f"{e_step:.12f}", f"{1e3 * err:.6f}", op_idx, ev_cnt])
            os.replace(tmp_csv, csv_out)
            print(f"Wrote {csv_out.relative_to(ROOT)} ({csv_out.stat().st_size / 1024:.1f} KB, {len(errs)} rows)")
        else:
            print(f"[warn] Missing {pol_path}")

        prev = (mol, mf, win)
        counts = {}
        for i in win:
            counts[irr[i]] = counts.get(irr[i], 0) + 1


if __name__ == "__main__":
    export_cas_data()
