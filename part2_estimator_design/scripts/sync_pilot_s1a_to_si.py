#!/usr/bin/env python3
"""Generate SI LaTeX table bodies from Stage 1A Compute Pilots 1A, 1B, and 2 JSONLs.

Outputs:
  - reports/generated/gs_ig_fw_body.tex        (Pilot 1A: IG-SE vs IG-SE-ALT vs IG-SE-FW vs SG-SE-CS)
  - reports/generated/gs_rehome_zero_body.tex  (Pilot 2: SG-SE vs REHOME_N vs REHOME_COV vs SG-SE-CS)
Also prints verified Pilot 1B rows for Table S12 (tab:gstrajcas) and audit checks.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "part2_estimator_design" / "runs" / "reframe_pd"
GEN = REPO / "reports" / "generated"

STATE_LABEL = {
    "LiH_r16_ADAPT4": r"LiH 1.6 A4",
    "LiH_r30_ADAPT5": r"LiH 3.0 A5",
    "BeH2_r133_ADAPT2": r"BeH$_2$ A2",
    "BeH2_r133_ADAPT4": r"BeH$_2$ A4",
    "BeH2_r133_ADAPT7": r"BeH$_2$ A7",
    "BeH2_r133_ADAPT9": r"BeH$_2$ A9",
    "H2O_eq_ADAPT11": r"H$_2$O eq.\ A11",
    "H2O_str_ADAPT8": r"H$_2$O str.\ A8",
    "H2O_cas_eq_ADAPT10": r"CAS eq.\ A10",
    "H2O_cas_str_ADAPT10": r"CAS str.\ A10",
}

P1A_STATES = [
    "BeH2_r133_ADAPT2", "BeH2_r133_ADAPT4", "BeH2_r133_ADAPT7", "BeH2_r133_ADAPT9",
    "H2O_eq_ADAPT11", "H2O_str_ADAPT8", "H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10",
]
P2_STATES = [
    "LiH_r16_ADAPT4", "LiH_r30_ADAPT5", "BeH2_r133_ADAPT4",
    "H2O_eq_ADAPT11", "H2O_str_ADAPT8", "H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10",
]


def load_jsonl(p: Path) -> list[dict]:
    recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert recs, f"Empty or missing JSONL: {p}"
    return recs


def prod_shots(state: str, method: str, setting: str) -> np.ndarray:
    sub = "fixed_cas" if "cas" in state else "fixed_core"
    recs = load_jsonl(RUNS / sub / f"{state}__{method}__{setting}.jsonl")
    return np.array([r["selection_shots"] for r in recs], dtype=float)


def fmt_sci(x: float) -> str:
    s = f"{x:.2e}"
    mant, exp = s.split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def boot_ratio_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10_000) -> tuple[float, float, float]:
    """Unpaired 10,000-resample percentile bootstrap matching SI Sec. S7 convention."""
    rng = np.random.default_rng(seed)
    pt = float(a.mean() / b.mean())
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    vals = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return pt, float(lo), float(hi)


def build_pilot1a() -> None:
    lines: list[str] = []
    tot_trials = 0
    for idx_s, setting in enumerate(("strict", "rho010")):
        rho_lbl = "0" if setting == "strict" else "0.1"
        if idx_s > 0:
            lines.append(r"\midrule")
        ig_fw_ratios, fw_cs_ratios, fw_pr_ratios = [], [], []
        sum_ig = sum_alt = sum_fw = sum_cs = sum_pr = 0.0
        for j, st in enumerate(P1A_STATES):
            ig_r = load_jsonl(RUNS / "pilot_s1a_igfw" / f"{st}__IG_SE__{setting}.jsonl")
            alt_r = load_jsonl(RUNS / "pilot_s1a_igfw" / f"{st}__IG_SE_ALT__{setting}.jsonl")
            fw_r = load_jsonl(RUNS / "pilot_s1a_igfw" / f"{st}__IG_SE_FW__{setting}.jsonl")
            for r in ig_r + alt_r + fw_r:
                assert r["status"] == "certified", f"Uncertified in {st} {setting}"
                assert r["correct_rho"], f"Wrong rho selection in {st} {setting}"
                assert int(r.get("invalid_designs", 0)) == 0
                assert int(r.get("block_failures", 0)) == 0 and int(r.get("history_failures", 0)) == 0
            tot_trials += len(ig_r) + len(alt_r) + len(fw_r)

            a_ig = np.array([r["selection_shots"] for r in ig_r], dtype=float)
            a_alt = np.array([r["selection_shots"] for r in alt_r], dtype=float)
            a_fw = np.array([r["selection_shots"] for r in fw_r], dtype=float)
            a_cs = prod_shots(st, "FC_SE_CS_DATA", setting)
            a_pr = prod_shots(st, "FC_SE_CS", setting)

            r_ig_fw = float(a_ig.mean() / a_fw.mean())
            pt_cs, lo_cs, hi_cs = boot_ratio_ci(a_fw, a_cs, seed=20261207 + idx_s * 100 + j)
            r_fw_pr = float(a_fw.mean() / a_pr.mean())

            ig_fw_ratios.append(r_ig_fw)
            fw_cs_ratios.append(pt_cs)
            fw_pr_ratios.append(r_fw_pr)
            sum_ig += float(a_ig.mean())
            sum_alt += float(a_alt.mean())
            sum_fw += float(a_fw.mean())
            sum_cs += float(a_cs.mean())
            sum_pr += float(a_pr.mean())

            lines.append(
                f"{STATE_LABEL[st]} & {rho_lbl} & {fmt_sci(a_ig.mean())} & {fmt_sci(a_alt.mean())} & "
                f"{fmt_sci(a_fw.mean())} & {r_ig_fw:.2f}$\\times$ & "
                f"{pt_cs:.2f}$\\times$ [{lo_cs:.2f}, {hi_cs:.2f}] & {r_fw_pr:.2f}$\\times$ \\\\"
            )
        lines.append(r"\midrule")
        lines.append(
            f"8-state median & {rho_lbl} & -- & -- & -- & {np.median(ig_fw_ratios):.2f}$\\times$ & "
            f"{np.median(fw_cs_ratios):.2f}$\\times$ ({min(fw_cs_ratios):.2f}--{max(fw_cs_ratios):.2f}) & "
            f"{np.median(fw_pr_ratios):.2f}$\\times$ \\\\"
        )
        lines.append(
            f"8-state shot-wt. & {rho_lbl} & -- & -- & -- & {sum_ig/sum_fw:.2f}$\\times$ & "
            f"{sum_fw/sum_cs:.2f}$\\times$ & {sum_fw/sum_pr:.2f}$\\times$ \\\\"
        )
    lines.append(r"\bottomrule")
    out = GEN / "gs_ig_fw_body.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({tot_trials} verified trials, 100% certified, 0 wrong, 0 misses, 0 invalid)")


def build_pilot2() -> None:
    lines: list[str] = []
    tot_trials = 0
    for idx_s, setting in enumerate(("strict", "rho010")):
        rho_lbl = "0" if setting == "strict" else "0.1"
        if idx_s > 0:
            lines.append(r"\midrule")
        sg_rc_ratios, rc_cs_ratios, log_repairs = [], [], []
        for j, st in enumerate(P2_STATES):
            sg_r = load_jsonl(RUNS / "pilot_s1a_rehome" / f"{st}__SG_SE__{setting}.jsonl")
            rn_r = load_jsonl(RUNS / "pilot_s1a_rehome" / f"{st}__REHOME_N__{setting}.jsonl")
            rc_r = load_jsonl(RUNS / "pilot_s1a_rehome" / f"{st}__REHOME_COV__{setting}.jsonl")
            for r in sg_r + rn_r + rc_r:
                assert r["status"] == "certified", f"Uncertified in {st} {setting}"
                assert r["correct_rho"], f"Wrong rho selection in {st} {setting}"
                assert int(r.get("invalid_designs", 0)) == 0
                assert int(r.get("block_failures", 0)) == 0 and int(r.get("history_failures", 0)) == 0
            tot_trials += len(sg_r) + len(rn_r) + len(rc_r)

            a_sg = np.array([r["selection_shots"] for r in sg_r], dtype=float)
            a_rn = np.array([r["selection_shots"] for r in rn_r], dtype=float)
            a_rc = np.array([r["selection_shots"] for r in rc_r], dtype=float)
            a_cs = prod_shots(st, "FC_SE_CS_DATA", setting)

            r_sg_rc = float(a_sg.mean() / a_rc.mean())
            pt_cs, lo_cs, hi_cs = boot_ratio_ci(a_rc, a_cs, seed=20261307 + idx_s * 100 + j)
            sg_cs = float(a_sg.mean() / a_cs.mean())
            log_rep = 100.0 * np.log(r_sg_rc) / np.log(sg_cs)

            sg_rc_ratios.append(r_sg_rc)
            rc_cs_ratios.append(pt_cs)
            log_repairs.append(log_rep)

            lines.append(
                f"{STATE_LABEL[st]} & {rho_lbl} & {fmt_sci(a_sg.mean())} & {fmt_sci(a_rn.mean())} & "
                f"{fmt_sci(a_rc.mean())} & {r_sg_rc:.2f}$\\times$ & "
                f"{pt_cs:.2f}$\\times$ [{lo_cs:.2f}, {hi_cs:.2f}] & {log_rep:.0f}\\% \\\\"
            )
        lines.append(r"\midrule")
        lines.append(
            f"7-state median & {rho_lbl} & -- & -- & -- & {np.median(sg_rc_ratios):.2f}$\\times$ & "
            f"{np.median(rc_cs_ratios):.2f}$\\times$ ({min(rc_cs_ratios):.2f}--{max(rc_cs_ratios):.2f}) & "
            f"{np.median(log_repairs):.0f}\\% \\\\"
        )
    lines.append(r"\bottomrule")
    out = GEN / "gs_rehome_zero_body.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({tot_trials} verified trials, 100% certified, 0 wrong, 0 misses, 0 invalid)")


def print_pilot1b_rows() -> None:
    full = load_jsonl(RUNS / "traj_cas" / "H2O_cas_str__FC_FULL__rho010.jsonl")[0]["total_shots"]
    se = load_jsonl(RUNS / "traj_cas" / "H2O_cas_str__FC_SE__rho010.jsonl")[0]["total_shots"]
    cs = load_jsonl(RUNS / "traj_cas" / "H2O_cas_str__FC_SE_CS_DATA__rho010.jsonl")[0]["total_shots"]
    print("\n=== Pilot 1B Table S12 rows ===")
    for label, fn in [("IG-SE", "H2O_cas_str__IG_SE__rho010.jsonl"), ("IG-SE-FW", "H2O_cas_str__IG_SE_FW__rho010.jsonl")]:
        r = load_jsonl(RUNS / "pilot_s1a_1b_traj" / fn)[0]
        sel = r["selections"]
        assert r["iterations"] == 40
        assert r["cap_hits"] == 0 and r["bfgs_failures"] == 0 and r["interval_conflicts"] == 0 and r["invalid_designs"] == 0
        assert r["block_failures"] == 0 and r["history_failures"] == 0 and r["rho_good_count"] == 40
        shots = float(r["total_shots"])
        t_h = sum(s["seconds"] for s in sel) / 3600.0
        print(
            f"{label} & {r['final_error']*1e3:.2f} & {fmt_sci(shots)} & {full/shots:.2f} & {se/shots:.2f} & "
            f"{shots/cs:.2f} & {r['exact_best_count']} & {r['cap_hits']} & {t_h:.1f}\\\\"
        )


if __name__ == "__main__":
    build_pilot1a()
    build_pilot2()
    print_pilot1b_rows()
