#!/usr/bin/env python3
"""Generate reports/generated/gs_linf_vs_weight_body.tex comparing internal algebraic Pauli-weight
shared FC ordering vs. pool L_inf (max_i |a_ij|) shared FC ordering across all 19 core states
for SG-SE and SG-FULL at rho=0 and rho=0.1.
"""
from pathlib import Path
import json, statistics

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT.parent / "reports" / "generated"

STATES = [
    ("H4_a1_ADAPT3", r"H$_4$ 1.0~\AA, ADAPT 3"),
    ("H4_a1_ADAPT5", r"H$_4$ 1.0~\AA, ADAPT 5"),
    ("H4_a2_ADAPT2", r"H$_4$ 2.0~\AA, ADAPT 2"),
    ("H4_a2_ADAPT5", r"H$_4$ 2.0~\AA, ADAPT 5"),
    ("LiH_r16_HF", r"LiH 1.6~\AA, HF"),
    ("LiH_r16_ADAPT2", r"LiH 1.6~\AA, ADAPT 2"),
    ("LiH_r16_ADAPT3", r"LiH 1.6~\AA, ADAPT 3"),
    ("LiH_r16_ADAPT4", r"LiH 1.6~\AA, ADAPT 4"),
    ("LiH_r30_HF", r"LiH 3.0~\AA, HF"),
    ("LiH_r30_ADAPT3", r"LiH 3.0~\AA, ADAPT 3"),
    ("LiH_r30_ADAPT5", r"LiH 3.0~\AA, ADAPT 5"),
    ("BeH2_r133_ADAPT2", r"BeH$_2$ 1.33~\AA, ADAPT 2"),
    ("BeH2_r133_ADAPT4", r"BeH$_2$ 1.33~\AA, ADAPT 4"),
    ("BeH2_r133_ADAPT7", r"BeH$_2$ 1.33~\AA, ADAPT 7"),
    ("BeH2_r133_ADAPT9", r"BeH$_2$ 1.33~\AA, ADAPT 9"),
    ("H2O_eq_ADAPT11", r"H$_2$O eq., ADAPT 11"),
    ("H2O_str_ADAPT8", r"H$_2$O str., ADAPT 8"),
    ("H2O_cas_eq_ADAPT10", r"H$_2$O CAS eq., ADAPT 10"),
    ("H2O_cas_str_ADAPT10", r"H$_2$O CAS str., ADAPT 10"),
]


def load_rows(paths):
    rows = []
    for p in paths:
        if p.exists():
            rows.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
    return rows


def stat_of(rows):
    if not rows:
        return None, 0.0
    cert = sum(1 for r in rows if r.get("status") == "certified") / len(rows)
    return sum(r["selection_shots"] for r in rows) / len(rows), cert


def old_rows(st, method, tol):
    if method == "FC_FULL" and tol == "rho010":
        p = ROOT / "runs/reframe_v4" / f"{st}__{method}__rho010__nrd.jsonl"
        if p.exists():
            return load_rows([p])
    p = ROOT / "runs/reframe_v2" / f"{st}__{method}__{tol}__nr.jsonl"
    if p.exists():
        return load_rows([p])
    return []


def new_rows(st, method, tol):
    sub = "fixed_cas" if "cas" in st else "fixed_core"
    d = ROOT / "runs/reframe_linf" / sub
    return load_rows(sorted(d.glob(f"{st}__{method}__{tol}*.jsonl")))


def fmt_sci(v):
    if v is None:
        return "--"
    s = f"{v:.2e}"
    m, e = s.split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def main():
    lines = []
    r_se0, r_se1, r_fl0, r_fl1 = [], [], [], []
    for st, lbl in STATES:
        se_o0, _ = stat_of(old_rows(st, "FC_SE", "strict"))
        se_n0, _ = stat_of(new_rows(st, "FC_SE", "strict"))
        se_o1, _ = stat_of(old_rows(st, "FC_SE", "rho010"))
        se_n1, _ = stat_of(new_rows(st, "FC_SE", "rho010"))
        fl_o0, c_o0 = stat_of(old_rows(st, "FC_FULL", "strict"))
        fl_n0, c_n0 = stat_of(new_rows(st, "FC_FULL", "strict"))
        fl_o1, c_o1 = stat_of(old_rows(st, "FC_FULL", "rho010"))
        fl_n1, c_n1 = stat_of(new_rows(st, "FC_FULL", "rho010"))

        v_se0 = se_o0 / se_n0 if (se_o0 and se_n0) else None
        v_se1 = se_o1 / se_n1 if (se_o1 and se_n1) else None
        v_fl0 = fl_o0 / fl_n0 if (fl_o0 and fl_n0 and c_o0 >= 0.95 and c_n0 >= 0.95) else None
        v_fl1 = fl_o1 / fl_n1 if (fl_o1 and fl_n1 and c_o1 >= 0.95 and c_n1 >= 0.95) else None

        if v_se0 is not None: r_se0.append(v_se0)
        if v_se1 is not None: r_se1.append(v_se1)
        if v_fl0 is not None: r_fl0.append(v_fl0)
        if v_fl1 is not None: r_fl1.append(v_fl1)

        s_fl0 = f"{v_fl0:.2f}" if v_fl0 is not None else (f"{fl_o0/fl_n0:.2f}$^\\dagger$" if (fl_o0 and fl_n0) else "--")
        s_fl1 = f"{v_fl1:.2f}" if v_fl1 is not None else (f"{fl_o1/fl_n1:.2f}$^\\dagger$" if (fl_o1 and fl_n1) else "--")
        lines.append(
            f"{lbl} & {fmt_sci(se_o0)} & {fmt_sci(se_n0)} & {v_se0:.2f} & {v_se1:.2f} & {s_fl0} & {s_fl1} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        rf"Median (min--max) & -- & -- & {statistics.median(r_se0):.2f} ({min(r_se0):.2f}--{max(r_se0):.2f}) & "
        rf"{statistics.median(r_se1):.2f} ({min(r_se1):.2f}--{max(r_se1):.2f}) & "
        rf"{statistics.median(r_fl0):.2f} ({min(r_fl0):.2f}--{max(r_fl0):.2f}) & "
        rf"{statistics.median(r_fl1):.2f} ({min(r_fl1):.2f}--{max(r_fl1):.2f}) \\"
    )
    GEN.mkdir(parents=True, exist_ok=True)
    out = GEN / "gs_linf_vs_weight_body.tex"
    out.write_text("\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out}")
    print(f"  SG-SE rho=0:   n={len(r_se0)} med={statistics.median(r_se0):.2f} ({min(r_se0):.2f}--{max(r_se0):.2f}) wins={sum(v>1 for v in r_se0)}/{len(r_se0)}")
    print(f"  SG-SE rho=0.1: n={len(r_se1)} med={statistics.median(r_se1):.2f} ({min(r_se1):.2f}--{max(r_se1):.2f}) wins={sum(v>1 for v in r_se1)}/{len(r_se1)}")
    print(f"  SG-FULL rho=0:   n={len(r_fl0)} med={statistics.median(r_fl0):.2f}")
    print(f"  SG-FULL rho=0.1: n={len(r_fl1)} med={statistics.median(r_fl1):.2f}")


if __name__ == "__main__":
    main()
