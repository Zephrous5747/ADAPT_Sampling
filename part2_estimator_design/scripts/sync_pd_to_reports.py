#!/usr/bin/env python3
"""Regenerate all completed SI table bodies and verified headline facts from runs/reframe_pd/.

Reads unified --prune-dead + convex records in runs/reframe_pd/ (plus FC_FULL from
runs/reframe_linf/ where dead-context pruning is an exact no-op, and unconstrained
records from runs/reframe_linf/ for the head-to-head Table S22 ablation).
Uses the exact protocol bootstrap RNG (default_rng(20261116), 10,000 resamples).
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "runs" / "reframe_pd"
LINF = ROOT / "runs" / "reframe_linf"
CVX = ROOT / "runs" / "reframe_linf_cvx"
GEN = ROOT.parent / "reports" / "generated"
GEN.mkdir(parents=True, exist_ok=True)

STATE_ORDER = [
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
    ("BeH2_r133_ADAPT2", r"BeH$_2$, ADAPT 2"),
    ("BeH2_r133_ADAPT4", r"BeH$_2$, ADAPT 4"),
    ("BeH2_r133_ADAPT7", r"BeH$_2$, ADAPT 7"),
    ("BeH2_r133_ADAPT9", r"BeH$_2$, ADAPT 9"),
    ("H2O_eq_ADAPT11", r"H$_2$O eq., ADAPT 11"),
    ("H2O_str_ADAPT8", r"H$_2$O str., ADAPT 8"),
    ("H2O_cas_eq_ADAPT10", r"CAS eq., ADAPT 10"),
    ("H2O_cas_str_ADAPT10", r"CAS str., ADAPT 10"),
]
SHORT_LABELS = {
    "H4_a1_ADAPT3": r"H$_4$ 1.0 A3", "H4_a1_ADAPT5": r"H$_4$ 1.0 A5",
    "H4_a2_ADAPT2": r"H$_4$ 2.0 A2", "H4_a2_ADAPT5": r"H$_4$ 2.0 A5",
    "LiH_r16_HF": r"LiH 1.6 HF", "LiH_r16_ADAPT2": r"LiH 1.6 A2",
    "LiH_r16_ADAPT3": r"LiH 1.6 A3", "LiH_r16_ADAPT4": r"LiH 1.6 A4",
    "LiH_r30_HF": r"LiH 3.0 HF", "LiH_r30_ADAPT3": r"LiH 3.0 A3",
    "LiH_r30_ADAPT5": r"LiH 3.0 A5",
    "BeH2_r133_ADAPT2": r"BeH$_2$ A2", "BeH2_r133_ADAPT4": r"BeH$_2$ A4",
    "BeH2_r133_ADAPT7": r"BeH$_2$ A7", "BeH2_r133_ADAPT9": r"BeH$_2$ A9",
    "H2O_eq_ADAPT11": r"H$_2$O eq.\ A11", "H2O_str_ADAPT8": r"H$_2$O str.\ A8",
    "H2O_cas_eq_ADAPT10": r"CAS eq.\ A10", "H2O_cas_str_ADAPT10": r"CAS str.\ A10",
}
LABEL = dict(STATE_ORDER)
CAS_STATES = {"H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"}
STO_STATES = [s for s, _ in STATE_ORDER if s not in CAS_STATES]

GAPS = {}
df_gaps = pd.read_csv(ROOT / "reframe" / "summaries" / "state_gaps.csv")
for _, row in df_gaps.iterrows():
    GAPS[str(row["state"])] = float(row["rel_gap"]) * 100.0
for st_id, _ in STATE_ORDER:
    if st_id not in GAPS:
        raise KeyError(f"Missing state {st_id} in reframe/summaries/state_gaps.csv; regenerate state_gaps.csv first.")

BASE_SEED = 20261116


def load_jsonl_glob(pattern: str) -> list[dict]:
    recs = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    recs.append(json.loads(line))
    return recs


def load_core(state: str, method: str, sid: str) -> list[dict]:
    if method == "FC_FULL":
        sub = "fixed_cas" if state in CAS_STATES else "fixed_core"
        skey = "rho010_dom" if sid == "rho010" else "strict"
        recs = load_jsonl_glob(str(LINF / sub / f"{state}__FC_FULL__{skey}*.jsonl"))
        if not recs and sid == "rho010":
            recs = load_jsonl_glob(str(LINF / sub / f"{state}__FC_FULL__rho010*.jsonl"))
        return recs
    if method == "IG_SE":
        return load_jsonl_glob(str(PD / "igse_pruned" / f"{state}__FC_SE__{sid}_pruned.jsonl"))
    sub = "fixed_cas" if state in CAS_STATES else "fixed_core"
    return load_jsonl_glob(str(PD / sub / f"{state}__{method}__{sid}.jsonl"))


def load_unc(state: str, method: str, sid: str) -> list[dict]:
    sub = "fixed_cas" if state in CAS_STATES else "fixed_core"
    if method in ("FC_SE_ORACLE", "FC_SE_CS_ORACLE"):
        return load_jsonl_glob(str(LINF / "aux_oracle" / f"{state}__{method}__{sid}*.jsonl"))
    return load_jsonl_glob(str(LINF / sub / f"{state}__{method}__{sid}*.jsonl"))


def load_cvx_unpruned(state: str, method: str, sid: str) -> list[dict]:
    sub = "fixed_cas" if state in CAS_STATES else "fixed_core"
    if method in ("FC_SE_ORACLE", "FC_SE_CS_ORACLE"):
        return load_jsonl_glob(str(CVX / "aux_oracle" / f"{state}__{method}__{sid}*.jsonl"))
    return load_jsonl_glob(str(CVX / sub / f"{state}__{method}__{sid}*.jsonl"))


def shots_arr(recs: list[dict]) -> np.ndarray:
    return np.array([float(r["selection_shots"]) for r in recs], dtype=float)


def cert_rate(recs: list[dict]) -> tuple[int, int]:
    return sum(1 for r in recs if r.get("status") == "certified"), len(recs)


def boot_ratio(a: np.ndarray, b: np.ndarray, paired: bool = False, n_boot: int = 10000, rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    if rng is None:
        raise ValueError("boot_ratio requires an explicit per-table rng stream for order-independent reproducibility")
    gen = rng
    ratio = float(a.mean() / b.mean())
    if paired:
        n = min(len(a), len(b))
        idx = gen.integers(0, n, size=(n_boot, n))
        rb = a[idx].mean(axis=1) / b[idx].mean(axis=1)
    else:
        ia = gen.integers(0, len(a), size=(n_boot, len(a)))
        ib = gen.integers(0, len(b), size=(n_boot, len(b)))
        rb = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    lo, hi = np.percentile(rb, [2.5, 97.5])
    return ratio, float(lo), float(hi)


def fmt_sec(x: float) -> str:
    return f"{x:,.1f}".replace(",", "{,}")


def fmt_sci(x: float) -> str:
    if x == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    mant = x / (10 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return rf"${mant:.2f}\times10^{{{exp}}}$"


def fmt_ci(r: float, lo: float, hi: float, dag: bool = False) -> str:
    d = r"$^\dagger$" if dag else ""
    return f"{r:.2f}{d} [{lo:.2f}, {hi:.2f}]"


facts: dict = {}

# ==============================================================================
# 1. TABLE S10 (gs_matrix_body.tex) + CORE SUMMARY FACTS
# ==============================================================================
rng_matrix = np.random.default_rng(BASE_SEED + 10)
matrix_lines = []
core_ratios = defaultdict(lambda: defaultdict(dict))  # [sid][key][state] = ratio
core_shots = defaultdict(lambda: defaultdict(dict))
core_walls = defaultdict(lambda: defaultdict(list))
core_rss = defaultdict(lambda: defaultdict(list))
total_core_trials = 0
total_core_cert = 0
total_core_full_caps = 0

for sid_idx, (sid, rho_lbl) in enumerate([("strict", "0"), ("rho010", "0.1")]):
    if sid_idx == 1:
        matrix_lines.append(r"\midrule")
    for st, lbl in STATE_ORDER:
        cs_recs = load_core(st, "FC_SE_CS_DATA", sid)
        se_recs = load_core(st, "FC_SE", sid)
        sep_recs = load_core(st, "FC_SE_PRIOR", sid)
        alt_recs = load_core(st, "FC_SE_ALT", sid)
        altp_recs = load_core(st, "FC_SE_ALT_PRIOR", sid)
        pr_recs = load_core(st, "FC_SE_CS", sid)
        full_recs = load_core(st, "FC_FULL", sid)
        ig_recs = load_core(st, "IG_SE", sid)

        for mname, rlist in [("FC_SE", se_recs), ("FC_SE_CS_DATA", cs_recs), ("FC_SE_CS", pr_recs), ("FC_FULL", full_recs), ("FC_SE_ALT", alt_recs)]:
            c, n = cert_rate(rlist)
            total_core_trials += n
            total_core_cert += c
            if mname == "FC_FULL":
                total_core_full_caps += (n - c)

        cs_a = shots_arr(cs_recs)
        se_a = shots_arr(se_recs)
        alt_a = shots_arr(alt_recs)
        pr_a = shots_arr(pr_recs)
        sep_a = shots_arr(sep_recs)
        full_a = shots_arr(full_recs) if full_recs else None
        ig_a = shots_arr(ig_recs) if ig_recs else None

        core_shots[sid]["CS"][st] = float(cs_a.mean())
        core_shots[sid]["SE"][st] = float(se_a.mean())
        core_shots[sid]["ALT"][st] = float(alt_a.mean())
        core_shots[sid]["PRIOR"][st] = float(pr_a.mean())
        core_shots[sid]["SE_PRIOR"][st] = float(sep_a.mean())
        if full_a is not None:
            core_shots[sid]["FULL"][st] = float(full_a.mean())
        if ig_a is not None:
            core_shots[sid]["IG"][st] = float(ig_a.mean())

        if sid == "strict":
            for mkey, rlist in [("SE", se_recs), ("ALT", alt_recs), ("CS", cs_recs), ("PRIOR", pr_recs)]:
                core_walls[mkey][st] = [float(r["wall_seconds"]) for r in rlist if "wall_seconds" in r]
                core_rss[mkey][st] = [float(r.get("peak_memory_bytes", 0)) / (1024.0 ** 3) for r in rlist]

        c_cs, n_cs = cert_rate(cs_recs)
        c_se, n_se = cert_rate(se_recs)
        c_pr, n_pr = cert_rate(pr_recs)
        c_full, n_full = cert_rate(full_recs) if full_recs else (0, 0)
        c_ig, n_ig = cert_rate(ig_recs) if ig_recs else (0, 0)

        r_se, lo_se, hi_se = boot_ratio(se_a, cs_a, rng=rng_matrix)
        r_pr, lo_pr, hi_pr = boot_ratio(pr_a, cs_a, rng=rng_matrix)
        core_ratios[sid]["SE/CS"][st] = r_se
        core_ratios[sid]["SE/ALT"][st] = float(se_a.mean() / alt_a.mean())
        core_ratios[sid]["ALT/CS"][st] = float(alt_a.mean() / cs_a.mean())
        core_ratios[sid]["PRIOR/CS"][st] = r_pr
        core_ratios[sid]["SE/PRIOR"][st] = float(se_a.mean() / pr_a.mean())
        core_ratios[sid]["SE_PRIOR/SE"][st] = float(sep_a.mean() / se_a.mean())

        if full_a is not None:
            r_fu, lo_fu, hi_fu = boot_ratio(full_a, cs_a, rng=rng_matrix)
            dag_fu = (c_full / max(n_full, 1) < 0.95) or (c_cs / max(n_cs, 1) < 0.95)
            fu_cell = fmt_ci(r_fu, lo_fu, hi_fu, dag=dag_fu)
            if not dag_fu:
                core_ratios[sid]["FULL/SE"][st] = float(full_a.mean() / se_a.mean())
                core_ratios[sid]["FULL/CS"][st] = r_fu
                core_ratios[sid]["FULL/PRIOR"][st] = float(full_a.mean() / pr_a.mean())
        else:
            fu_cell = "--"

        if ig_a is not None:
            r_ig, lo_ig, hi_ig = boot_ratio(ig_a, cs_a, rng=rng_matrix)
            ig_cell = fmt_ci(r_ig, lo_ig, hi_ig)
            core_ratios[sid]["IG/SE"][st] = float(ig_a.mean() / se_a.mean())
            core_ratios[sid]["IG/CS"][st] = r_ig
            core_ratios[sid]["IG/PRIOR"][st] = float(ig_a.mean() / pr_a.mean())
        else:
            ig_cell = "--"

        matrix_lines.append(
            f"{lbl} & {GAPS[st]:.1f} & {rho_lbl} & {fmt_sci(cs_a.mean())} ({c_cs}/{n_cs}) & "
            f"{fmt_ci(r_se, lo_se, hi_se)} & {fu_cell} & {fmt_ci(r_pr, lo_pr, hi_pr)} & {ig_cell} \\\\"
        )

(GEN / "gs_matrix_body.tex").write_text("\n".join(matrix_lines) + "\n")
print("Wrote gs_matrix_body.tex")

# ==============================================================================
# 2. ORACLE (18/19 done + CAS eq partial 19/30) -> gs_oracle_body.tex & hierarchy
# ==============================================================================
rng_oracle = np.random.default_rng(BASE_SEED + 19)
oracle_lines = []
oracle_ratios = defaultdict(lambda: defaultdict(dict))
for sid in ("strict", "rho010"):
    for st, lbl in STATE_ORDER:
        if sid == "rho010" and st in CAS_STATES:
            continue
        se_o = load_jsonl_glob(str(PD / "aux_oracle" / f"{st}__FC_SE_ORACLE__{sid}.jsonl"))
        cs_o = load_jsonl_glob(str(PD / "aux_oracle" / f"{st}__FC_SE_CS_ORACLE__{sid}.jsonl"))
        if not se_o or not cs_o:
            continue
        se_oa, cs_oa = shots_arr(se_o), shots_arr(cs_o)
        cs_m = shots_arr(load_core(st, "FC_SE_CS_DATA", sid))
        se_m = shots_arr(load_core(st, "FC_SE", sid))
        pr_m = shots_arr(load_core(st, "FC_SE_CS", sid))
        oracle_ratios[sid]["CS_ALONE"][st] = float(se_oa.mean() / cs_oa.mean())
        oracle_ratios[sid]["SE/OR"][st] = float(se_m.mean() / cs_oa.mean())
        oracle_ratios[sid]["CS/OR"][st] = float(cs_m.mean() / cs_oa.mean())
        oracle_ratios[sid]["PR/OR"][st] = float(pr_m.mean() / cs_oa.mean())
        oracle_ratios[sid]["SE_M/SE_O"][st] = float(se_m.mean() / se_oa.mean())
        if sid == "strict":
            r_csm, lo_csm, hi_csm = boot_ratio(cs_m, cs_oa, rng=rng_oracle)
            r_sem, lo_sem, hi_sem = boot_ratio(se_m, se_oa, rng=rng_oracle)
            r_gm, lo_gm, hi_gm = boot_ratio(se_m, cs_m, rng=rng_oracle)
            r_go, lo_go, hi_go = boot_ratio(se_oa, cs_oa, rng=rng_oracle)
            oracle_lines.append(
                f"{lbl} & {fmt_sci(cs_m.mean())} & {fmt_sci(cs_oa.mean())} & "
                f"{fmt_ci(r_csm, lo_csm, hi_csm)} & {fmt_ci(r_sem, lo_sem, hi_sem)} & "
                f"{fmt_ci(r_gm, lo_gm, hi_gm)} & {fmt_ci(r_go, lo_go, hi_go)} \\\\"
            )
if oracle_lines:
    (GEN / "gs_oracle_body.tex").write_text("\n".join(oracle_lines) + "\n\\bottomrule\n")
    print(f"Wrote gs_oracle_body.tex ({len(oracle_lines)} rows)")

# 2b. TABLE S18 (gs_ceilings_body.tex): floor-32 rounded exact-covariance planned-shot ratios
ceil_lines = []
ceil_rows_12_16 = []
ceil_rows_narrow = []
for st, lbl in STATE_ORDER:
    se_u = load_unc(st, "FC_SE_ORACLE", "strict")
    cs_u = load_unc(st, "FC_SE_CS_ORACLE", "strict")
    se_c = load_jsonl_glob(str(PD / "aux_oracle" / f"{st}__FC_SE_ORACLE__strict.jsonl"))
    cs_c = load_jsonl_glob(str(PD / "aux_oracle" / f"{st}__FC_SE_CS_ORACLE__strict.jsonl"))
    if not (se_u and cs_u and se_c and cs_c):
        continue
    r1_unc = float(np.mean([r["blocks"][0]["plan_total"] for r in se_u]) / np.mean([r["blocks"][0]["plan_total"] for r in cs_u]))
    r1_cvx = float(np.mean([r["blocks"][0]["plan_total"] for r in se_c]) / np.mean([r["blocks"][0]["plan_total"] for r in cs_c]))
    fin_cvx = float(np.mean([r["blocks"][-1]["plan_total"] for r in se_c]) / np.mean([r["blocks"][-1]["plan_total"] for r in cs_c]))
    s_se = float(np.mean([r["blocks"][-1]["survivors"] for r in se_c]))
    s_cs = float(np.mean([r["blocks"][-1]["survivors"] for r in cs_c]))
    real = float(shots_arr(se_c).mean() / shots_arr(cs_c).mean())
    ret = 100.0 * real / fin_cvx
    ceil_lines.append(
        f"{lbl} & {r1_unc:.2f} & {r1_cvx:.2f} & {fin_cvx:.2f} & {s_se:.1f} / {s_cs:.1f} & {real:.2f} & {ret:.1f}\\\\"
    )
    if not st.startswith("H4_"):
        rec = (r1_unc, r1_cvx, fin_cvx, real, ret)
        ceil_rows_12_16.append(rec)
        if s_cs <= 9.0:
            ceil_rows_narrow.append(rec)
if ceil_lines:
    def _med_row(tag: str, rows_m: list[tuple[float, ...]]) -> str:
        arr = np.asarray(rows_m, float)
        m0, m1, m2, m3, m4 = np.median(arr, axis=0)
        return f"{tag} & {m0:.2f} & {m1:.2f} & {m2:.2f} & -- & {m3:.2f} & {m4:.1f}\\\\"
    ceil_out = (
        "\n".join(ceil_lines)
        + "\n\\midrule\n"
        + _med_row(rf"12--16q med.\ ($N_{{\mathrm{{s}}}}={len(ceil_rows_12_16)}$)", ceil_rows_12_16)
        + "\n"
        + _med_row(rf"Late $|S|\le9$ ($N_{{\mathrm{{s}}}}={len(ceil_rows_narrow)}$)", ceil_rows_narrow)
        + "\n\\bottomrule\n"
    )
    (GEN / "gs_ceilings_body.tex").write_text(ceil_out, encoding="utf-8")
    print(f"Wrote gs_ceilings_body.tex ({len(ceil_lines)} rows)")

# ==============================================================================
# 3. TABLE S6 (gs_hierarchy_body.tex)
# ==============================================================================
def med_rng(d: dict) -> str:
    vs = list(d.values())
    if not vs:
        return "--"
    return f"{np.median(vs):.2f} ({min(vs):.2f}--{max(vs):.2f})"

# Load Pilot 1 FW ratios
fw_ratios = {"strict": {}, "rho010": {}}
for sid in ("strict", "rho010"):
    for p in sorted((PD / "pilot1_fw").glob(f"*__FC_SE_FW__{sid}_fw.jsonl")):
        st = p.name.split("__")[0]
        fw_a = shots_arr(load_jsonl_glob(str(p)))
        se_a = shots_arr(load_core(st, "FC_SE", sid))
        fw_ratios[sid][st] = float(se_a.mean() / fw_a.mean())

hier_rows = [
    (r"SE only $\to$ SE + SG (IG-SE $\to$ SG-SE)", core_ratios["strict"]["IG/SE"], core_ratios["rho010"]["IG/SE"]),
    (r"SG only $\to$ SE + SG (SG-FULL $\to$ SG-SE)", core_ratios["strict"]["FULL/SE"], core_ratios["rho010"]["FULL/SE"]),
    (r"SE + SG $\to$ SG-SE-ALT (closed-form splitting)", core_ratios["strict"]["SE/ALT"], core_ratios["rho010"]["SE/ALT"]),
    (r"SE + SG $\to$ SG-SE-FW (5-state alternating FW)", fw_ratios["strict"], fw_ratios["rho010"]),
    (r"SE + SG $\to$ SG-SE-CS (measured covariance)", core_ratios["strict"]["SE/CS"], core_ratios["rho010"]["SE/CS"]),
    (r"SE + SG $\to$ SG-SE-CS+prior (classical state)", core_ratios["strict"]["SE/PRIOR"], core_ratios["rho010"]["SE/PRIOR"]),
    (r"SG-SE $\to$ SG-SE+prior (fixed-$\bm x^0$ prior only)", {k: 1.0/v for k, v in core_ratios["strict"]["SE_PRIOR/SE"].items()}, {k: 1.0/v for k, v in core_ratios["rho010"]["SE_PRIOR/SE"].items()}),
    (r"SG-SE-CS+prior / SG-SE-CS (prior on CS)", core_ratios["strict"]["PRIOR/CS"], core_ratios["rho010"]["PRIOR/CS"]),
    (r"CS alone (both exact covariance)", oracle_ratios["strict"]["CS_ALONE"], oracle_ratios["rho010"]["CS_ALONE"]),
    (r"IG-SE $\to$ SG-SE-CS (total vs.\ Crawford IG-SE)", core_ratios["strict"]["IG/CS"], core_ratios["rho010"]["IG/CS"]),
    (r"SG-FULL $\to$ SG-SE-CS (total vs.\ $\ell_\infty$ SG-FULL)", core_ratios["strict"]["FULL/CS"], core_ratios["rho010"]["FULL/CS"]),
    (r"SG-SE-CS / exact covariance", oracle_ratios["strict"]["CS/OR"], oracle_ratios["rho010"]["CS/OR"]),
    (r"SG-SE-CS+prior / exact covariance", oracle_ratios["strict"]["PR/OR"], oracle_ratios["rho010"]["PR/OR"]),
]
h_lines = [f"{name} & {len(d0)} / {len(d1)} & {med_rng(d0)} & {med_rng(d1)} \\\\" for name, d0, d1 in hier_rows]
(GEN / "gs_hierarchy_body.tex").write_text("\n".join(h_lines) + "\n\\bottomrule\n")
print("Wrote gs_hierarchy_body.tex")

# ==============================================================================
# 4. TABLE S13 TOP (gs_cost_body.tex) + BREAK-EVEN f_BE
# ==============================================================================
COST_GROUPS = [
    (r"H$_4$ 1.0~\AA", ["H4_a1_ADAPT3", "H4_a1_ADAPT5"]),
    (r"H$_4$ 2.0~\AA", ["H4_a2_ADAPT2", "H4_a2_ADAPT5"]),
    (r"LiH 1.6~\AA", ["LiH_r16_HF", "LiH_r16_ADAPT2", "LiH_r16_ADAPT3", "LiH_r16_ADAPT4"]),
    (r"LiH 3.0~\AA", ["LiH_r30_HF", "LiH_r30_ADAPT3", "LiH_r30_ADAPT5"]),
    (r"BeH$_2$ 1.33~\AA", ["BeH2_r133_ADAPT2", "BeH2_r133_ADAPT4", "BeH2_r133_ADAPT7", "BeH2_r133_ADAPT9"]),
    (r"H$_2$O eq.", ["H2O_eq_ADAPT11"]),
    (r"H$_2$O str.", ["H2O_str_ADAPT8"]),
    (r"CAS eq.", ["H2O_cas_eq_ADAPT10"]),
    (r"CAS str.", ["H2O_cas_str_ADAPT10"]),
]
def fmt_trange(vals: list[float]) -> str:
    lo, hi = min(vals), max(vals)
    if hi < 1.0:
        return "$<$1"
    if len(vals) == 1 or round(lo) == round(hi):
        return f"{round(hi):,}".replace(",", "{,}")
    return f"{round(lo):,}--{round(hi):,}".replace(",", "{,}")

cost_lines = []
for gname, sts in COST_GROUPS:
    cols = []
    for mkey in ("SE", "CS", "PRIOR"):
        means = [float(np.mean(core_walls[mkey][s])) for s in sts]
        rss = max(max(core_rss[mkey][s]) for s in sts)
        cols.append(f"{fmt_trange(means)} & {rss:.1f}")
    cost_lines.append(f"{gname} & " + " & ".join(cols) + r" \\")
(ROOT / "reframe" / "summaries" / "gs_cost_prod.txt").write_text("\n".join(cost_lines) + "\n")
print("Wrote reframe/summaries/gs_cost_prod.txt (tab:gscost uses isolated breakdown; prod ranges in Main Table 2 & SI Table S13 caption)")

# Break-even QPU rate f_BE = Delta N_shots / Delta t_solve (uniform solver-time definition across CS, ALT, FW)
fbe = {"strict": {}, "rho010": {}, "strict_alt": {}, "strict_fw": {}}
for sid in ("strict", "rho010"):
    for st, _ in STATE_ORDER:
        se_recs = load_core(st, "FC_SE", sid)
        cs_recs = load_core(st, "FC_SE_CS_DATA", sid)
        se_solve = float(np.mean([r["solve_seconds"] for r in se_recs]))
        d_sh = shots_arr(se_recs).mean() - shots_arr(cs_recs).mean()
        d_t = float(np.mean([r["solve_seconds"] for r in cs_recs])) - se_solve
        if d_sh > 0 and d_t > 0:
            fbe[sid][st] = float(d_sh / d_t / 1000.0)  # kHz
        if sid == "strict":
            alt_recs = load_core(st, "FC_SE_ALT", sid)
            d_sh_a = shots_arr(se_recs).mean() - shots_arr(alt_recs).mean()
            d_t_a = float(np.mean([r["solve_seconds"] for r in alt_recs])) - se_solve
            if d_sh_a > 0 and d_t_a > 0:
                fbe["strict_alt"][st] = float(d_sh_a / d_t_a / 1000.0)
for p in sorted((PD / "pilot1_fw").glob("*__FC_SE_FW__strict_fw.jsonl")):
    st = p.name.split("__")[0]
    fw_recs = load_jsonl_glob(str(p))
    se_recs = load_core(st, "FC_SE", "strict")
    se_solve = float(np.mean([r["solve_seconds"] for r in se_recs]))
    d_sh = shots_arr(se_recs).mean() - shots_arr(fw_recs).mean()
    d_t = float(np.mean([r["solve_seconds"] for r in fw_recs])) - se_solve
    if d_sh > 0 and d_t > 0:
        fbe["strict_fw"][st] = float(d_sh / d_t / 1000.0)

# ==============================================================================
# 5. TABLE S16 (gs_growth_body.tex) - exact trial-ID pairing
# ==============================================================================
growth_lines = []
g_stats = {"strict": [], "rho010": [], "cs_shift": []}
for sid_i, (sid, rlbl) in enumerate([("strict", "0"), ("rho010", "0.1")]):
    if sid_i > 0 and growth_lines:
        growth_lines.append(r"\midrule")
    for st in STO_STATES:
        se125 = load_jsonl_glob(str(PD / "aux_growth" / f"{st}__FC_SE__g125_{sid}.jsonl"))
        cs125 = load_jsonl_glob(str(PD / "aux_growth" / f"{st}__FC_SE_CS_DATA__g125_{sid}.jsonl"))
        se2_all = load_core(st, "FC_SE", sid)
        cs2_all = load_core(st, "FC_SE_CS_DATA", sid)
        if not se125 or not cs125:
            continue
        se_tids = {r["trial"] for r in se125}
        cs_tids = {r["trial"] for r in cs125}
        se2 = [r for r in se2_all if r["trial"] in se_tids]
        cs2 = [r for r in cs2_all if r["trial"] in cs_tids]
        assert len(se2) == len(se125) and len(cs2) == len(cs125), f"Growth pairing mismatch on {st} {sid}"
        r2 = shots_arr(se2).mean() / shots_arr(cs2).mean()
        r125 = shots_arr(se125).mean() / shots_arr(cs125).mean()
        cs_rat = shots_arr(cs125).mean() / shots_arr(cs2).mean()
        g_stats[sid].append((st, r2, r125, cs_rat))
        g_stats["cs_shift"].append((st, sid, cs_rat, abs(r125 - r2)))
        growth_lines.append(
            f"{LABEL[st]} & {rlbl} & {len(cs125)} & {r2:.2f} & {r125:.2f} & {cs_rat:.2f} \\\\"
        )
(GEN / "gs_growth_body.tex").write_text("\n".join(growth_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_growth_body.tex ({len(growth_lines)} rows)")

# ==============================================================================
# 6. TABLE S16 (gs_leaderout_body.tex) - exact trial-ID pairing
# ==============================================================================
rng_lo = np.random.default_rng(BASE_SEED + 16)
lo_lines = []
lo_cs_ratios, lo_se_ratios, lo_vs_r0_cs, li_vs_r0_cs = [], [], [], []
lo_total_trials = 0
lo_violations = 0
# Order by increasing gap as in existing table
by_gap = sorted(STATE_ORDER, key=lambda x: GAPS[x[0]])
for meth_lbl, mcode in [("SG-SE-CS", "FC_SE_CS_DATA"), ("SG-SE", "FC_SE")]:
    for st, lbl in by_gap:
        lo_recs = load_jsonl_glob(str(PD / "aux_lo_fixed" / f"{st}__{mcode}__rho010_lo.jsonl"))
        li_recs = load_core(st, mcode, "rho010")
        r0_recs = load_core(st, mcode, "strict")
        if not lo_recs or not li_recs:
            continue
        lo_by = {int(r["trial"]): float(r["selection_shots"]) for r in lo_recs}
        li_by = {int(r["trial"]): float(r["selection_shots"]) for r in li_recs}
        r0_by = {int(r["trial"]): float(r["selection_shots"]) for r in r0_recs}
        common = sorted(set(lo_by) & set(li_by) & set(r0_by))
        n = len(common)
        lo_total_trials += n
        lo_a = np.array([lo_by[t] for t in common], dtype=float)
        li_a = np.array([li_by[t] for t in common], dtype=float)
        r0_a = np.array([r0_by[t] for t in common], dtype=float)
        lo_violations += int(np.sum(lo_a > li_a))
        r_loli, lo_ci, hi_ci = boot_ratio(lo_a, li_a, paired=True, rng=rng_lo)
        r_lor0 = float(lo_a.mean() / r0_a.mean())
        r_lir0 = float(li_a.mean() / r0_a.mean())
        if mcode == "FC_SE_CS_DATA":
            lo_cs_ratios.append((st, r_loli))
            lo_vs_r0_cs.append((st, r_lor0))
            li_vs_r0_cs.append((st, r_lir0))
        else:
            lo_se_ratios.append((st, r_loli))
        lo_lines.append(
            f"{lbl} & {GAPS[st]:.1f} & {meth_lbl} & {n} & {fmt_sci(li_a.mean())} & {fmt_sci(lo_a.mean())} & "
            f"{fmt_ci(r_loli, lo_ci, hi_ci)} & {r_lor0:.2f} & {r_lir0:.2f} \\\\"
        )
# (Summary archived in gs_pd_facts.json["lo_fixed"] and SI Section S11; no standalone TeX table emitted.)
print(f"Computed lo_fixed summary ({len(lo_lines)} rows, trials={lo_total_trials}, violations={lo_violations})")

# ==============================================================================
# 7. TABLE S20 (gs_floor_body.tex) - 9 states x 4 floors (8, 32, 128, 400)
# ==============================================================================
FLOOR_STATES = [
    "H4_a1_ADAPT3", "H4_a1_ADAPT5", "H4_a2_ADAPT2",
    "LiH_r16_HF", "LiH_r16_ADAPT4",
    "LiH_r30_HF", "LiH_r30_ADAPT3",
    "BeH2_r133_ADAPT9", "H2O_eq_ADAPT11",
]
floor_lines = []
fl_pr_all = {f: [] for f in (8, 32, 128, 400)}
fl_se_all = {f: [] for f in (8, 32, 128, 400)}
fl_cert_all_states = 0
for st in FLOOR_STATES:
    pr_cols, se_cols = [], []
    all_ok = True
    row_pr, row_se = {}, {}
    for fl in (8, 32, 128, 400):
        if fl == 32:
            se_r = [r for r in load_core(st, "FC_SE", "strict") if int(r["trial"]) < 30]
            cs_r = [r for r in load_core(st, "FC_SE_CS_DATA", "strict") if int(r["trial"]) < 30]
            pr_r = [r for r in load_core(st, "FC_SE_CS", "strict") if int(r["trial"]) < 30]
        else:
            se_r = load_jsonl_glob(str(PD / "aux_floor" / f"{st}__FC_SE__strict_f{fl}.jsonl"))
            cs_r = load_jsonl_glob(str(PD / "aux_floor" / f"{st}__FC_SE_CS_DATA__strict_f{fl}.jsonl"))
            pr_r = load_jsonl_glob(str(PD / "aux_floor" / f"{st}__FC_SE_CS__strict_f{fl}.jsonl"))
        ok = all(r and cert_rate(r)[0] / max(cert_rate(r)[1], 1) >= 0.95 for r in (se_r, cs_r, pr_r))
        if ok:
            rp = float(shots_arr(pr_r).mean() / shots_arr(cs_r).mean())
            rs = float(shots_arr(se_r).mean() / shots_arr(cs_r).mean())
            pr_cols.append(f"{rp:.2f}")
            se_cols.append(f"{rs:.2f}")
            row_pr[fl] = rp
            row_se[fl] = rs
        else:
            pr_cols.append("--")
            se_cols.append("--")
            all_ok = False
    if all_ok:
        fl_cert_all_states += 1
        for fl in (8, 32, 128, 400):
            fl_pr_all[fl].append(row_pr[fl])
            fl_se_all[fl].append(row_se[fl])
    floor_lines.append(f"{LABEL[st]} & " + " & ".join(pr_cols) + " & " + " & ".join(se_cols) + r" \\")
floor_lines.append(r"\midrule")
med_pr = [f"{np.median(fl_pr_all[fl]):.2f}" for fl in (8, 32, 128, 400)]
med_se = [f"{np.median(fl_se_all[fl]):.2f}" for fl in (8, 32, 128, 400)]
floor_lines.append(
    f"Median over the {fl_cert_all_states} states certified at every floor & "
    + " & ".join(med_pr) + " & " + " & ".join(med_se) + r" \\"
)
(GEN / "gs_floor_body.tex").write_text("\n".join(floor_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_floor_body.tex ({fl_cert_all_states}/9 fully certified)")

# ==============================================================================
# 8. TABLE S5 (gs_grouping_body.tex) - matched l_inf QWC + pruned Pivot vs l_inf FC
# ==============================================================================
rng_grp = np.random.default_rng(BASE_SEED + 5)
GRP_STATES = ["H4_a1_ADAPT3", "H4_a1_ADAPT5", "H4_a2_ADAPT2", "H4_a2_ADAPT5", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_str_ADAPT8"]
grp_lines = []
grp_summary = defaultdict(list)
for st in GRP_STATES:
    se_fc = shots_arr(load_core(st, "FC_SE", "rho010"))
    cs_fc = shots_arr(load_core(st, "FC_SE_CS_DATA", "rho010"))
    for fam_lbl, sub, sfx in [
        (r"$\ell_\infty$-QWC", "qwc_linf", "rho010_qwclinf"),
        ("pivot, as published", "pivot_pd", "rho010_pivot"),
        ("pivot, merged", "pivot_pd", "rho010_pivot_merged"),
    ]:
        se_r = load_jsonl_glob(str(PD / sub / f"{st}__FC_SE__{sfx}.jsonl"))
        cs_r = load_jsonl_glob(str(PD / sub / f"{st}__FC_SE_CS_DATA__{sfx}.jsonl"))
        if not se_r:
            continue
        nc = int(se_r[0].get("n_contexts", 0))
        se_a = shots_arr(se_r)
        r_se, lo_se, hi_se = boot_ratio(se_a, se_fc, rng=rng_grp)
        grp_summary[(fam_lbl, "SE")].append((st, r_se))
        se_cell = f"{fmt_ci(r_se, lo_se, hi_se)} ({len(se_r)})"
        if cs_r:
            cs_a = shots_arr(cs_r)
            r_cs, lo_cs, hi_cs = boot_ratio(cs_a, cs_fc, rng=rng_grp)
            r_in, lo_in, hi_in = boot_ratio(se_a, cs_a, rng=rng_grp)
            grp_summary[(fam_lbl, "CS")].append((st, r_cs))
            cs_cell = f"{fmt_ci(r_cs, lo_cs, hi_cs)} ({len(cs_r)})"
            in_cell = fmt_ci(r_in, lo_in, hi_in)
        else:
            cs_cell = "--"
            in_cell = "--"
        nc_s = f"{nc:,}".replace(",", "{,}")
        grp_lines.append(f"{LABEL[st]} & {fam_lbl} & {nc_s} & {se_cell} & {cs_cell} & {in_cell} \\\\")
(GEN / "gs_grouping_body.tex").write_text("\n".join(grp_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_grouping_body.tex ({len(grp_lines)} rows)")

# ==============================================================================
# 9. TABLE S22 (gs_cvx_vs_unc_body.tex) - strictly matched unpruned convex (linf_cvx) vs unpruned unconstrained (linf)
# ==============================================================================
cvx_lines = []
c_u_se, c_c_se, c_rat, c_u_pr, c_c_pr, c_u_or, c_c_or = [], [], [], [], [], [], []
for st, lbl in STATE_ORDER:
    se_c_r = load_cvx_unpruned(st, "FC_SE", "strict")
    cs_c_r = load_cvx_unpruned(st, "FC_SE_CS_DATA", "strict")
    pr_c_r = load_cvx_unpruned(st, "FC_SE_CS", "strict")
    se_u_r = load_unc(st, "FC_SE", "strict")
    cs_u_r = load_unc(st, "FC_SE_CS_DATA", "strict")
    pr_u_r = load_unc(st, "FC_SE_CS", "strict")
    se_uo_r = load_unc(st, "FC_SE_ORACLE", "strict")
    cs_uo_r = load_unc(st, "FC_SE_CS_ORACLE", "strict")
    se_co_r = load_cvx_unpruned(st, "FC_SE_ORACLE", "strict")
    cs_co_r = load_cvx_unpruned(st, "FC_SE_CS_ORACLE", "strict")
    if not (cs_c_r and cs_u_r):
        continue
    se_c = shots_arr(se_c_r).mean() if se_c_r else shots_arr(se_u_r).mean()
    cs_c = shots_arr(cs_c_r).mean()
    pr_c = shots_arr(pr_c_r).mean()
    se_u = shots_arr(se_u_r).mean()
    cs_u = shots_arr(cs_u_r).mean()
    pr_u = shots_arr(pr_u_r).mean()
    u_se = se_u / cs_u
    c_se = se_c / cs_c
    rat = cs_c / cs_u
    u_pr = pr_u / cs_u
    c_pr = pr_c / cs_c
    u_or = (shots_arr(se_uo_r).mean() / shots_arr(cs_uo_r).mean()) if (se_uo_r and cs_uo_r) else float("nan")
    se_co_eff = se_co_r if se_co_r else se_uo_r
    if se_co_eff and cs_co_r:
        c_or = shots_arr(se_co_eff).mean() / shots_arr(cs_co_r).mean()
    else:
        c_or = float("nan")
    c_u_se.append(u_se); c_c_se.append(c_se); c_rat.append(rat); c_u_pr.append(u_pr); c_c_pr.append(c_pr)
    if not math.isnan(u_or): c_u_or.append(u_or)
    if not math.isnan(c_or): c_c_or.append(c_or)
    u_or_s = f"{u_or:.2f}" if not math.isnan(u_or) else "--"
    c_or_s = f"{c_or:.2f}" if not math.isnan(c_or) else "--"
    cvx_lines.append(f"{lbl} & {u_se:.2f} & {c_se:.2f} & {rat:.2f} & {u_pr:.2f} & {c_pr:.2f} & {u_or_s} & {c_or_s} \\\\")
cvx_lines.append(r"\midrule")
cvx_lines.append(
    f"Median (19 states) & {np.median(c_u_se):.2f} & {np.median(c_c_se):.2f} & {np.median(c_rat):.2f} & "
    f"{np.median(c_u_pr):.2f} & {np.median(c_c_pr):.2f} & {np.median(c_u_or):.2f} & {np.median(c_c_or):.2f} \\\\"
)
(GEN / "gs_cvx_vs_unc_body.tex").write_text("\n".join(cvx_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_cvx_vs_unc_body.tex (unpruned cvx vs unpruned unc: {sum(x < 1.0 for x in c_rat)}/{len(c_rat)} wins, med={np.median(c_rat):.3f})")

# ==============================================================================
# 10. TABLES S25 (Freedman) & S26 (Defer) & S27 (Convex Duality)
# ==============================================================================
quad_recs = {}
for p in [PD / "aux_r2" / "quad_sto_chunks.json", PD / "aux_r2" / "quad_cas_eq_chunks.json", PD / "aux_r2" / "quad_cas_str_chunks.json"] + sorted((PD / "aux_r2").glob("quad_cas_*_s*.json")):
    if p.exists():
        for r in json.loads(p.read_text()):
            quad_recs[r["key"]] = r

q_agg = defaultdict(lambda: {"shots": [], "solve_s": [], "by_tid": {}, "hist_stop": 0, "n": 0, "tight": 0, "ckpts": 0})
for r in quad_recs.values():
    k = (r["state_id"], r["setting_id"], r["method"], r["history_mode"], r["defer_mode"])
    q_agg[k]["shots"].extend(r["shots"])
    q_agg[k]["solve_s"].extend(r["solve_s"])
    t0 = int(r["start"])
    for idx_t, (sh_v, sv_v) in enumerate(zip(r["shots"], r["solve_s"])):
        q_agg[k]["by_tid"][t0 + idx_t] = (float(sh_v), float(sv_v))
    q_agg[k]["hist_stop"] += int(r.get("hist_drove_stop", 0))
    q_agg[k]["n"] += int(r.get("count", len(r["shots"])))
    q_agg[k]["tight"] += int(r.get("hist_tightened_ckpts", 0))
    q_agg[k]["ckpts"] += int(r.get("total_ckpts", 0))

fr_lines = []
fr_tot_rows = 0
fr_tot_method_trials = 0
fr_tot_stops = 0
fr_max_tight_pct = 0.0
fr_qown_12_14 = []
for st, _ in STATE_ORDER:
    for sid, rlbl in [("strict", "0"), ("rho010", "0.1")]:
        se_l = q_agg[(st, sid, "FC_SE", "linear", "none")]
        se_q = q_agg[(st, sid, "FC_SE", "quad_x0", "none")]
        cs_l = q_agg[(st, sid, "FC_SE_CS_DATA", "linear", "none")]
        se_b = q_agg[(st, sid, "FC_SE", "block_only", "none")]
        cs_b = q_agg[(st, sid, "FC_SE_CS_DATA", "block_only", "none")]
        cs_q0 = q_agg[(st, sid, "FC_SE_CS_DATA", "quad_x0", "none")]
        se_qo = q_agg[(st, sid, "FC_SE", "quad_own", "none")]
        cs_qo = q_agg[(st, sid, "FC_SE_CS_DATA", "quad_own", "none")]
        if not (se_l["shots"] and cs_l["shots"]):
            continue
        fr_tot_rows += 1
        n_comb = se_l["n"] + cs_l["n"]
        st_comb = se_l["hist_stop"] + cs_l["hist_stop"]
        fr_tot_method_trials += n_comb
        fr_tot_stops += st_comb
        for blk in (se_l, cs_l):
            if blk["ckpts"] > 0:
                fr_max_tight_pct = max(fr_max_tight_pct, 100.0 * blk["tight"] / blk["ckpts"])
        r_lin = np.mean(se_l["shots"]) / np.mean(cs_l["shots"])
        r_blk = (np.mean(se_b["shots"]) / np.mean(cs_b["shots"])) if (se_b["shots"] and cs_b["shots"]) else float("nan")
        r_qx0 = (np.mean(se_q["shots"]) / np.mean(cs_q0["shots"])) if (se_q["shots"] and cs_q0["shots"]) else float("nan")
        r_qow = (np.mean(se_qo["shots"]) / np.mean(cs_qo["shots"])) if (se_qo["shots"] and cs_qo["shots"]) else float("nan")
        if st not in CAS_STATES and not st.startswith("H4") and not math.isnan(r_qow):
            fr_qown_12_14.append((st, sid, r_lin, r_qow))
        se_qs = fmt_sci(np.mean(se_q["shots"])) if se_q["shots"] else "--"
        fr_lines.append(
            f"{SHORT_LABELS[st]} & {rlbl} & {fmt_sci(np.mean(se_l['shots']))} & {se_qs} & {fmt_sci(np.mean(cs_l['shots']))} & "
            f"{r_lin:.2f} & {(f'{r_blk:.2f}' if not math.isnan(r_blk) else '--')} & "
            f"{(f'{r_qx0:.2f}' if not math.isnan(r_qx0) else '--')} & {(f'{r_qow:.2f}' if not math.isnan(r_qow) else '--')} \\\\"
        )
(GEN / "gs_freedman_body.tex").write_text("\n".join(fr_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_freedman_body.tex ({fr_tot_rows} rows, stops={fr_tot_stops}/{fr_tot_method_trials}, max_tight={fr_max_tight_pct:.3f}%)")

def_lines = []
for st in ["LiH_r16_ADAPT2", "BeH2_r133_ADAPT4", "H2O_eq_ADAPT11", "H2O_str_ADAPT8", "H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"]:
    for sid, rlbl in [("strict", "0"), ("rho010", "0.1")]:
        se_l = q_agg[(st, sid, "FC_SE", "linear", "none")]
        cs_l = q_agg[(st, sid, "FC_SE_CS_DATA", "linear", "none")]
        d15 = q_agg[(st, sid, "FC_SE_CS_DATA", "linear", "s15")]
        if not (se_l["by_tid"] and cs_l["by_tid"] and d15["by_tid"]):
            continue
        common_tids = sorted(d15["by_tid"].keys())
        assert all(tid in se_l["by_tid"] and tid in cs_l["by_tid"] for tid in common_tids), f"Defer pairing mismatch on {st} {sid}"
        se_m = float(np.mean([se_l["by_tid"][tid][0] for tid in common_tids]))
        cs_m = float(np.mean([cs_l["by_tid"][tid][0] for tid in common_tids]))
        d_m = float(np.mean([d15["by_tid"][tid][0] for tid in common_tids]))
        cs_t = float(np.mean([cs_l["by_tid"][tid][1] for tid in common_tids]))
        d_t = float(np.mean([d15["by_tid"][tid][1] for tid in common_tids]))
        spdup = cs_t / max(d_t, 0.01)
        def_lines.append(
            f"{SHORT_LABELS[st]} & {rlbl} & {fmt_sci(se_m)} & {fmt_sci(cs_m)} ({fmt_sec(cs_t)}~s) & "
            f"{fmt_sci(d_m)} ({fmt_sec(d_t)}~s) & {spdup:.1f}$\\times$ & {se_m/cs_m:.2f} & {se_m/d_m:.2f} \\\\"
        )
(GEN / "gs_defer_body.tex").write_text("\n".join(def_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_defer_body.tex ({len(def_lines)} rows)")

# Table S27: Convex Duality (all 12 rows from aux_r2/duality_convex.json)
du_raw = json.loads((PD / "aux_r2" / "duality_convex.json").read_text())
du_lines = []
for r in du_raw:
    st = r["state_id"]
    pc = float(r["primal_cont"])
    dl = float(r["dual_lb"])
    gap = 100.0 * (pc - dl) / dl
    du_lines.append(
        f"{SHORT_LABELS[st]} & {r['cov_mode']} & {r['n_arms']} & {r['n_contexts']:,}".replace(",", "{,}")
        + f" & {fmt_sci(pc)} & {fmt_sci(dl)} & {gap:.2f}\\% \\\\"
    )
(GEN / "gs_duality_body.tex").write_text("\n".join(du_lines) + "\n\\bottomrule\n")
print(f"Wrote gs_duality_body.tex ({len(du_lines)} rows)")

# ==============================================================================
# 11. DUMP COMPLETE VERIFIED FACTS JSON FOR PROSE UPDATES
# ==============================================================================
# Track C (pd_20)
p20 = json.loads((PD / "pilot_c_betting_gk.json").read_text())
p20_agg = defaultdict(list)
for k, v in p20["chunks"].items():
    st, sid, m, bnd = k.split("__")[:4]
    p20_agg[(st, sid, bnd, m)].append(v["mean_shots"])
track_c = {}
for st in ["H4_a1_ADAPT5", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_str_ADAPT8"]:
    for sid in ["strict", "rho010"]:
        eb_se = float(np.mean(p20_agg[(st, sid, "eb", "FC_SE")]))
        eb_cs = float(np.mean(p20_agg[(st, sid, "eb", "FC_SE_CS_DATA")]))
        pr_se = float(np.mean(p20_agg[(st, sid, "prpl_eb", "FC_SE")]))
        pr_alt = float(np.mean(p20_agg[(st, sid, "prpl_eb", "FC_SE_ALT")]))
        pr_cs = float(np.mean(p20_agg[(st, sid, "prpl_eb", "FC_SE_CS_DATA")]))
        gk_x0 = float(p20["asymptotic"][f"{st}__{sid}"]["n_gk_pairwise_x0"])
        track_c[f"{st}__{sid}"] = {
            "eb_se_cs": round(eb_se / eb_cs, 2),
            "prpl_se_cs": round(pr_se / pr_cs, 2),
            "prpl_se_alt": round(pr_se / pr_alt, 2),
            "prpl_over_eb": round(pr_cs / eb_cs, 2),
            "gauss_se_cs": round(p20["asymptotic"][f"{st}__{sid}"]["gauss_ratio_se_over_cs"], 2),
            "gk_x0": gk_x0,
            "prpl_over_gk": round(pr_cs / gk_x0, 1),
            "eb_over_gk": round(eb_cs / gk_x0, 1),
        }

# Stage 1B Checks (pd_21)
p21 = json.loads((PD / "stage1b_checks" / "stage1b_checks.json").read_text())
noise_p2 = {}
for st, info in p21["noise"]["states"].items():
    noise_p2[st] = {
        fam: {
            "cz_mean": round(fd["cz_mean"], 2),
            "p2_erode_half_gap": fd["p2_erode_half_gap"],
            "p2_flip_exact": fd["p2_flip_exact"],
            "p2_flip_rho010": fd["p2_flip_rho010"],
        }
        for fam, fd in info["families"].items()
    }

# Pilot 2 REHOME / REGROUP summary + Table gs_rehome_body.tex (exact trial-ID pairing)
p2_sum = {}
rehome_lines = []
for label, fn in [("sto", "pilot2_rehome_sto.json"), ("cas_eq", "pilot2_rehome_cas_eq.json"), ("cas_str", "pilot2_rehome_cas_str.json")]:
    rows = json.loads((PD / fn).read_text(encoding="utf-8"))
    by_st = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        t0 = int(r["start"])
        for idx_t, sh_v in enumerate(r["shots"]):
            by_st[(r["state_id"], r["setting_id"])][r["mode"]][t0 + idx_t] = float(sh_v)
    p2_sum[label] = {}
    _st_idx = {x[0]: idx for idx, x in enumerate(STATE_ORDER)}
    for (st, sid), md in sorted(by_st.items(), key=lambda kv: (_st_idx.get(kv[0][0], 999), kv[0][1])):
        tids = set(md["regroup_cs"].keys())
        se_pair = [r for r in load_core(st, "FC_SE", sid) if r["trial"] in tids]
        cs_pair = [r for r in load_core(st, "FC_SE_CS_DATA", sid) if r["trial"] in tids]
        assert len(se_pair) == len(tids) and len(cs_pair) == len(tids), f"Rehome pairing mismatch on {st} {sid}"
        se_fix = float(shots_arr(se_pair).mean())
        cs_fix = float(shots_arr(cs_pair).mean())
        entry = {}
        for m, vdict in md.items():
            mv = float(np.mean([vdict[tid] for tid in sorted(tids) if tid in vdict]))
            entry[f"{m}_vs_se"] = round(mv / se_fix, 3)
            entry[f"{m}_vs_cs"] = round(mv / cs_fix, 3)
        p2_sum[label][f"{st}__{sid}"] = entry
        if sid == "strict":
            rh = float(np.mean([md["rehome"][tid] for tid in sorted(tids)]))
            rg_se = float(np.mean([md["regroup_se"][tid] for tid in sorted(tids)]))
            rg_cs = float(np.mean([md["regroup_cs"][tid] for tid in sorted(tids)]))
            entry["regroup_se_over_cs"] = round(rg_se / rg_cs, 3)
            entry["fix_cs_over_regroup_se"] = round(cs_fix / rg_se, 3)
            rehome_lines.append(
                f"{SHORT_LABELS[st]} & {len(tids)} & {fmt_sci(se_fix)} & {fmt_sci(cs_fix)} & "
                f"{rh/se_fix:.2f} & {rg_se/se_fix:.2f} & {cs_fix/rg_se:.2f} & "
                f"{rg_se/rg_cs:.2f}$\\times$ & {se_fix/rg_cs:.2f}$\\times$ \\\\"
            )
(GEN / "gs_rehome_body.tex").write_text("\n".join(rehome_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_rehome_body.tex ({len(rehome_lines)} rows)")

# ==============================================================================
# 10B. ADDITIONAL STAGE-2 SI SUPPORTING TABLES (fcmass, alt_fw, betting, noise)
# ==============================================================================
# (a) Matched pruned convex l_inf vs l_1 (exp2_fcmass) -> gs_fcmass_body.tex (exact trial-ID pairing)
fcmass_lines = []
fcmass_states = sorted({p.name.split("__")[0] for p in (PD / "exp2_fcmass").glob("*__FC_SE_CS_DATA__strict_fcmass.jsonl")},
                       key=lambda s: [x[0] for x in STATE_ORDER].index(s))
for st in fcmass_states:
    for sid, rlbl in [("strict", "0"), ("rho010", "0.1")]:
        se_l1 = load_jsonl_glob(str(PD / "exp2_fcmass" / f"{st}__FC_SE__{sid}_fcmass.jsonl"))
        cs_l1 = load_jsonl_glob(str(PD / "exp2_fcmass" / f"{st}__FC_SE_CS_DATA__{sid}_fcmass.jsonl"))
        pr_l1 = load_jsonl_glob(str(PD / "exp2_fcmass" / f"{st}__FC_SE_CS__{sid}_fcmass.jsonl"))
        if not (se_l1 and cs_l1 and pr_l1):
            continue
        se_tids = {r["trial"] for r in se_l1}
        cs_tids = {r["trial"] for r in cs_l1}
        pr_tids = {r["trial"] for r in pr_l1}
        se_inf_r = [r for r in load_core(st, "FC_SE", sid) if r["trial"] in se_tids]
        cs_inf_r = [r for r in load_core(st, "FC_SE_CS_DATA", sid) if r["trial"] in cs_tids]
        pr_inf_r = [r for r in load_core(st, "FC_SE_CS", sid) if r["trial"] in pr_tids]
        assert len(se_inf_r) == len(se_l1) and len(cs_inf_r) == len(cs_l1) and len(pr_inf_r) == len(pr_l1), f"fcmass pairing mismatch on {st} {sid}"
        se_inf = float(shots_arr(se_inf_r).mean())
        cs_inf = float(shots_arr(cs_inf_r).mean())
        pr_inf = float(shots_arr(pr_inf_r).mean())
        se_m1, cs_m1, pr_m1 = shots_arr(se_l1).mean(), shots_arr(cs_l1).mean(), shots_arr(pr_l1).mean()
        se_l2 = load_jsonl_glob(str(PD / "pilot3_fcl2" / f"{st}__FC_SE__{sid}_fcl2.jsonl"))
        cs_l2 = load_jsonl_glob(str(PD / "pilot3_fcl2" / f"{st}__FC_SE_CS_DATA__{sid}_fcl2.jsonl"))
        r_se_l2 = f"{shots_arr(se_l2).mean() / se_inf:.2f}" if se_l2 else "--"
        r_cs_l2 = f"{shots_arr(cs_l2).mean() / cs_inf:.2f}" if cs_l2 else "--"
        fcmass_lines.append(
            f"{SHORT_LABELS[st]} & {rlbl} & {len(cs_l1)} & {fmt_sci(se_inf)} & {fmt_sci(se_m1)} & {se_m1/se_inf:.2f} & "
            f"{fmt_sci(cs_inf)} & {fmt_sci(cs_m1)} & {cs_m1/cs_inf:.2f} & {pr_m1/pr_inf:.2f} & {r_se_l2} & {r_cs_l2} \\\\"
        )
(GEN / "gs_fcmass_body.tex").write_text("\n".join(fcmass_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_fcmass_body.tex ({len(fcmass_lines)} rows)")

# (b) Per-state SG-SE-ALT (19 states -> CSV) & compact SI table (5 FW states + 14-state ALT-only summary) -> gs_alt_fw_body.tex
altfw_csv_rows = []
altfw_fw_lines = []
alt_only_se_alt0, alt_only_se_alt1, alt_only_se_cs0, alt_only_se_cs1, alt_only_t = [], [], [], [], []
for st, _ in STATE_ORDER:
    se0 = core_shots["strict"]["SE"][st]; alt0 = core_shots["strict"]["ALT"][st]; cs0 = core_shots["strict"]["CS"][st]
    se1 = core_shots["rho010"]["SE"][st]; alt1 = core_shots["rho010"]["ALT"][st]; cs1 = core_shots["rho010"]["CS"][st]
    alt_t = float(np.mean([r["solve_seconds"] for r in load_core(st, "FC_SE_ALT", "strict")]))
    fw0_r = load_jsonl_glob(str(PD / "pilot1_fw" / f"{st}__FC_SE_FW__strict_fw.jsonl"))
    fw1_r = load_jsonl_glob(str(PD / "pilot1_fw" / f"{st}__FC_SE_FW__rho010_fw.jsonl"))
    fwp0_r = load_jsonl_glob(str(PD / "pilot1_fw" / f"{st}__FC_SE_FW_PRIOR__strict_fw.jsonl"))
    fwp1_r = load_jsonl_glob(str(PD / "pilot1_fw" / f"{st}__FC_SE_FW_PRIOR__rho010_fw.jsonl"))
    row_csv = {
        "state": st, "se_over_alt_rho0": round(se0 / alt0, 4), "se_over_alt_rho010": round(se1 / alt1, 4),
        "se_over_cs_rho0": round(se0 / cs0, 4), "se_over_cs_rho010": round(se1 / cs1, 4),
        "alt_solve_s_rho0": round(alt_t, 2),
        "se_over_fw_rho0": round(se0 / shots_arr(fw0_r).mean(), 4) if fw0_r else "",
        "se_over_fw_rho010": round(se1 / shots_arr(fw1_r).mean(), 4) if fw1_r else "",
        "se_over_fwp_rho0": round(se0 / shots_arr(fwp0_r).mean(), 4) if fwp0_r else "",
        "se_over_fwp_rho010": round(se1 / shots_arr(fwp1_r).mean(), 4) if fwp1_r else "",
        "fw_solve_s_rho0": round(float(np.mean([r["solve_seconds"] for r in fw0_r])), 2) if fw0_r else "",
    }
    altfw_csv_rows.append(row_csv)
    if fw0_r:
        fw0_s = f"{se0/shots_arr(fw0_r).mean():.2f} / {se1/shots_arr(fw1_r).mean():.2f}"
        fwp_s = f"{se0/shots_arr(fwp0_r).mean():.2f} / {se1/shots_arr(fwp1_r).mean():.2f}" if (fwp0_r and fwp1_r) else "--"
        fw_t = f"{float(np.mean([r['solve_seconds'] for r in fw0_r])):.1f}"
        altfw_fw_lines.append(
            f"{SHORT_LABELS[st]} & {se0/alt0:.2f} / {se1/alt1:.2f} & {se0/cs0:.2f} / {se1/cs1:.2f} & {alt_t:.1f} & "
            f"{fw0_s} & {fwp_s} & {fw_t} \\\\"
        )
    else:
        alt_only_se_alt0.append(se0 / alt0); alt_only_se_alt1.append(se1 / alt1)
        alt_only_se_cs0.append(se0 / cs0); alt_only_se_cs1.append(se1 / cs1)
        alt_only_t.append(alt_t)
pd.DataFrame(altfw_csv_rows).to_csv(ROOT / "reframe" / "summaries" / "gs_alt_fw.csv", index=False)
altfw_lines = altfw_fw_lines + [
    r"\midrule",
    f"Other 14 STO-3G (med.) & {np.median(alt_only_se_alt0):.2f} / {np.median(alt_only_se_alt1):.2f} & "
    f"{np.median(alt_only_se_cs0):.2f} / {np.median(alt_only_se_cs1):.2f} & "
    f"{np.median(alt_only_t):.1f} & -- & -- & -- \\\\",
    f"Other 14 STO-3G (min--max) & {min(alt_only_se_alt0):.2f}--{max(alt_only_se_alt0):.2f} / {min(alt_only_se_alt1):.2f}--{max(alt_only_se_alt1):.2f} & "
    f"{min(alt_only_se_cs0):.2f}--{max(alt_only_se_cs0):.2f} / {min(alt_only_se_cs1):.2f}--{max(alt_only_se_cs1):.2f} & "
    f"{min(alt_only_t):.1f}--{max(alt_only_t):.1f} & -- & -- & -- \\\\",
]
(GEN / "gs_alt_fw_body.tex").write_text("\n".join(altfw_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_alt_fw_body.tex ({len(altfw_fw_lines)} FW rows + 14-state ALT summary) + reframe/summaries/gs_alt_fw.csv")

# (c) 5-state confidence-sequence transferability audit (EB vs PrPl-EB vs Gaussian vs GK_x0) -> gs_betting_body.tex
bet_lines = []
for st in ["H4_a1_ADAPT5", "LiH_r16_ADAPT2", "LiH_r30_ADAPT3", "BeH2_r133_ADAPT4", "H2O_str_ADAPT8"]:
    for sid, rlbl in [("strict", "0"), ("rho010", "0.1")]:
        t = track_c[f"{st}__{sid}"]
        bet_lines.append(
            f"{SHORT_LABELS[st]} & {rlbl} & {t['eb_se_cs']:.2f} & {t['prpl_se_cs']:.2f} & "
            f"{t['prpl_se_alt']:.2f} & {t['prpl_over_eb']:.2f} & {t['gauss_se_cs']:.2f} & "
            f"{fmt_sci(t['gk_x0'])} & {t['prpl_over_gk']:.1f} ({t['eb_over_gk']:.1f}) \\\\"
        )
(GEN / "gs_betting_body.tex").write_text("\n".join(bet_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_betting_body.tex ({len(bet_lines)} rows)")

# (d) 6-state readout CZ depolarizing noise sweep (QWC, b=2, b=4, FC) -> compact 5-row gs_noise_body.tex
noise_lines = []
FAM_MAP = [("qwc_linf", "QWC ($b=1$)"), ("block2_linf", "Block $b=2$"), ("block4_linf", "Block $b=4$"), ("fc_linf", "FC ($b=n$)")]
def fmt_p2(val):
    if val is None:
        return "$>0.01$"
    return f"${val:g}$"
wide_states = [s for s in ["H4_a1_ADAPT3", "H4_a2_ADAPT2", "LiH_r16_HF", "LiH_r30_HF", "LiH_r16_ADAPT2"] if s in noise_p2]
if wide_states:
    w_gaps = [GAPS[s] for s in wide_states]
    w_czs = [noise_p2[s][fk]["cz_mean"] for s in wide_states for fk, _ in FAM_MAP]
    assert all(
        noise_p2[s][fk][k] is None
        for s in wide_states for fk, _ in FAM_MAP
        for k in ("p2_erode_half_gap", "p2_flip_exact", "p2_flip_rho010")
    ), "Wide-gap state unexpectedly triggered a threshold <= 0.01!"
    noise_lines.append(
        f"5 wide-gap states$^a$ & {min(w_gaps):.1f}--{max(w_gaps):.1f} & All 4 ($b=1,2,4,n$) & "
        f"{min(w_czs):.1f}--{max(w_czs):.1f} & $>0.01$ & $>0.01$ & $>0.01$ \\\\"
    )
    noise_lines.append(r"\midrule")
if "LiH_r16_ADAPT4" in noise_p2:
    st = "LiH_r16_ADAPT4"
    for fkey, flbl in FAM_MAP:
        fd = noise_p2[st][fkey]
        noise_lines.append(
            f"{SHORT_LABELS[st]} & {GAPS[st]:.1f} & {flbl} & {fd['cz_mean']:.1f} & "
            f"{fmt_p2(fd['p2_erode_half_gap'])} & {fmt_p2(fd['p2_flip_exact'])} & {fmt_p2(fd['p2_flip_rho010'])} \\\\"
        )
(GEN / "gs_noise_body.tex").write_text("\n".join(noise_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_noise_body.tex ({len(noise_lines)} lines; 5-state wide-gap summary + 4 LiH 1.6 A4 rows)")

# (e) 4-row CAS(8e,8o) FW Freedman quadrature (quad_own) -> gs_cas_fw_freedman_body.tex
cas_fw_lines = []
for st in ["H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"]:
    for sid, rlbl in [("strict", "0"), ("rho010", "0.1")]:
        se_qo = q_agg[(st, sid, "FC_SE", "quad_own", "none")]
        alt_qo = q_agg[(st, sid, "FC_SE_ALT", "quad_own", "none")]
        fw_qo = q_agg[(st, sid, "FC_SE_FW", "quad_own", "none")]
        if se_qo["shots"] and fw_qo["shots"]:
            se_m = float(np.mean(se_qo["shots"]))
            fw_m = float(np.mean(fw_qo["shots"]))
            alt_s = f"{se_m / float(np.mean(alt_qo['shots'])):.2f}" if alt_qo["shots"] else "--"
            fw_t = float(np.mean(fw_qo["solve_s"]))
            cas_fw_lines.append(
                f"{SHORT_LABELS[st]} & {rlbl} & {len(fw_qo['shots'])} & {fmt_sci(se_m)} & {fmt_sci(fw_m)} & "
                f"{se_m/fw_m:.2f} & {alt_s} & {fmt_sec(fw_t)} \\\\"
            )
(GEN / "gs_cas_fw_freedman_body.tex").write_text("\n".join(cas_fw_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_cas_fw_freedman_body.tex ({len(cas_fw_lines)} rows)")

# (f) 2-state LiH prior-free PrPl-EB convex vs unconstrained check -> gs_prpl_unc_body.tex
prpl_unc_lines = []
for st in ["LiH_r30_HF", "LiH_r16_ADAPT2"]:
    su = p21["prpl_unc"]["summary"][st]
    rt = su["ratios"]
    prpl_unc_lines.append(
        f"{SHORT_LABELS[st]} & {su['FC_SE']['trials']} & {fmt_sci(su['FC_SE']['mean_shots'])} & "
        f"{fmt_sci(su['CS_DATA_cvx']['mean_shots'])} & {fmt_sci(su['CS_DATA_unc']['mean_shots'])} & {rt['unc_over_cvx_DATA']:.2f} & "
        f"{fmt_sci(su['CS_PRIOR_cvx']['mean_shots'])} & {fmt_sci(su['CS_PRIOR_unc']['mean_shots'])} & {rt['unc_over_cvx_PRIOR']:.2f} \\\\"
    )
(GEN / "gs_prpl_unc_body.tex").write_text("\n".join(prpl_unc_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_prpl_unc_body.tex ({len(prpl_unc_lines)} rows)")

# Isolated timings (Table S13 bottom panel)
tim_sto = json.loads((PD / "aux_r2" / "timing_serial_sto.json").read_text())
tim_cas = json.loads((PD / "aux_r2" / "timing_serial_cas.json").read_text())

# ==============================================================================
# 13. OFF-PATH CISD TABLE (gs_matrix_cisd_body.tex) FROM runs/reframe_pd/aux_cisd/
# ==============================================================================
rng_cisd = np.random.default_rng(BASE_SEED + 31)
CISD_ORDER = [
    ("H4_a1_CISD", r"H$_4$ 1.0~\AA, CISD"),
    ("H4_a2_CISD", r"H$_4$ 2.0~\AA, CISD"),
    ("H2O_eq_CISD", r"H$_2$O eq., CISD"),
    ("H2O_str_CISD", r"H$_2$O str., CISD"),
    ("H2O_cas_eq_CISD", r"CAS eq., CISD"),
    ("H2O_cas_str_CISD", r"CAS str., CISD"),
]
cisd_lines = []
cisd_summary = {}
for idx_s, sid in enumerate(("strict", "rho010")):
    rho_lbl = "0" if sid == "strict" else "0.1"
    if idx_s > 0:
        cisd_lines.append(r"\midrule")
    for st, lbl in CISD_ORDER:
        cs_r = load_jsonl_glob(str(PD / "aux_cisd" / f"{st}__FC_SE_CS_DATA__{sid}.jsonl"))
        se_r = load_jsonl_glob(str(PD / "aux_cisd" / f"{st}__FC_SE__{sid}.jsonl"))
        pr_r = load_jsonl_glob(str(PD / "aux_cisd" / f"{st}__FC_SE_CS__{sid}.jsonl"))
        skey_fu = "rho010_dom" if sid == "rho010" else "strict"
        fu_r = load_jsonl_glob(str(LINF / "aux_cisd" / f"{st}__FC_FULL__{skey_fu}*.jsonl"))
        if not cs_r or not se_r:
            continue
        cs_a, se_a = shots_arr(cs_r), shots_arr(se_r)
        c_cs, n_cs = cert_rate(cs_r)
        c_se, n_se = cert_rate(se_r)
        r_se, lo_se, hi_se = boot_ratio(se_a, cs_a, rng=rng_cisd)
        dag_se = (c_se / n_se < 0.95) or (c_cs / n_cs < 0.95)
        if fu_r:
            fu_a = shots_arr(fu_r)
            c_fu, n_fu = cert_rate(fu_r)
            r_fu, lo_fu, hi_fu = boot_ratio(fu_a, cs_a, rng=rng_cisd)
            dag_fu = (c_fu / n_fu < 0.95) or (c_cs / n_cs < 0.95)
            fu_cell = fmt_ci(r_fu, lo_fu, hi_fu, dag=dag_fu)
        else:
            fu_cell = "--"
        if pr_r:
            pr_a = shots_arr(pr_r)
            c_pr, n_pr = cert_rate(pr_r)
            r_pr, lo_pr, hi_pr = boot_ratio(pr_a, cs_a, rng=rng_cisd)
            dag_pr = (c_pr / n_pr < 0.95) or (c_cs / n_cs < 0.95)
            pr_cell = fmt_ci(r_pr, lo_pr, hi_pr, dag=dag_pr)
        else:
            r_pr, pr_cell = None, "--"
        gap_s = f"{GAPS[st]:.1f}" if st in GAPS else "--"
        cisd_lines.append(
            f"{lbl} & {gap_s} & {rho_lbl} & {fmt_sci(cs_a.mean())} ({c_cs}/{n_cs}) & "
            f"{fmt_ci(r_se, lo_se, hi_se, dag=dag_se)} & {fu_cell} & {pr_cell} \\\\"
        )
        cisd_summary[f"{st}__{sid}"] = {
            "n": n_cs, "cert": c_cs, "cs_mean": float(cs_a.mean()),
            "se_over_cs": round(r_se, 2), "prior_over_cs": None if r_pr is None else round(r_pr, 2),
        }
cisd_lines.append(r"\bottomrule")
(GEN / "gs_matrix_cisd_body.tex").write_text("\n".join(cisd_lines) + "\n", encoding="utf-8")
print(f"Wrote gs_matrix_cisd_body.tex ({len(cisd_lines)} lines)")

# ==============================================================================
# 14. RESTART SENSITIVITY (gs_restart_body.tex) FROM runs/reframe_pd/aux_restart/
# ==============================================================================
rng_restart = np.random.default_rng(BASE_SEED + 32)
RESTART_CELLS = [
    ("H4_a2_ADAPT2", "rho010"), ("LiH_r16_ADAPT2", "rho010"), ("LiH_r30_HF", "rho010"),
    ("LiH_r30_ADAPT3", "rho010"), ("LiH_r30_ADAPT3", "strict"), ("BeH2_r133_ADAPT9", "rho010"),
    ("H2O_eq_ADAPT11", "rho010"), ("H2O_str_ADAPT8", "rho010"),
]
restart_lines = []
restart_summary = {}
for st, sid in RESTART_CELLS:
    se_n = load_jsonl_glob(str(PD / "aux_restart" / f"{st}__FC_SE__{sid}_r1.jsonl"))
    cs_n = load_jsonl_glob(str(PD / "aux_restart" / f"{st}__FC_SE_CS_DATA__{sid}_r1.jsonl"))
    pr_n = load_jsonl_glob(str(PD / "aux_restart" / f"{st}__FC_SE_CS__{sid}_r1.jsonl"))
    if not (se_n and cs_n and pr_n):
        continue
    se_o = sorted(load_core(st, "FC_SE", sid), key=lambda r: int(r["trial"]))[:30]
    cs_o = sorted(load_core(st, "FC_SE_CS_DATA", sid), key=lambda r: int(r["trial"]))[:30]
    pr_o = sorted(load_core(st, "FC_SE_CS", sid), key=lambda r: int(r["trial"]))[:30]
    se_n = sorted(se_n, key=lambda r: int(r["trial"]))[:30]
    cs_n = sorted(cs_n, key=lambda r: int(r["trial"]))[:30]
    pr_n = sorted(pr_n, key=lambda r: int(r["trial"]))[:30]
    se_oa, cs_oa, pr_oa = shots_arr(se_o), shots_arr(cs_o), shots_arr(pr_o)
    se_na, cs_na, pr_na = shots_arr(se_n), shots_arr(cs_n), shots_arr(pr_n)
    po, _, _ = boot_ratio(pr_oa, cs_oa, rng=rng_restart)
    pn, pn_lo, pn_hi = boot_ratio(pr_na, cs_na, rng=rng_restart)
    rc_cs = float(cs_na.mean() / cs_oa.mean())
    rc_pr = float(pr_na.mean() / pr_oa.mean())
    blk_n = float(np.mean([len(r.get("blocks", [])) for r in cs_n]))
    so = float(se_oa.mean() / cs_oa.mean())
    sn = float(se_na.mean() / cs_na.mean())
    rlbl = "0" if sid == "strict" else "0.1"
    restart_lines.append(
        f"{LABEL[st]} & {rlbl} & {po:.2f} & {pn:.2f} [{pn_lo:.2f}, {pn_hi:.2f}] & "
        f"{rc_cs:.1f} & {rc_pr:.1f} & {blk_n:.1f} & {so:.2f} & {sn:.2f} \\\\"
    )
    restart_summary[f"{st}__{sid}"] = {
        "prior_no_r": round(po, 2), "prior_r1": round(pn, 2),
        "rc_cs": round(rc_cs, 2), "rc_pr": round(rc_pr, 2),
        "blocks": round(blk_n, 1), "se_cs_no_r": round(so, 2), "se_cs_r1": round(sn, 2),
    }
(GEN / "gs_restart_body.tex").write_text("\n".join(restart_lines) + "\n\\bottomrule\n", encoding="utf-8")
print(f"Wrote gs_restart_body.tex ({len(restart_lines)} rows)")

# ==============================================================================
# 15 & 16. UNIFIED PRUNED STO-3G TRAJECTORIES (gs_traj_body.tex & gs_leaderout_traj_body.tex)
# ==============================================================================
TRAJ_SYS = [
    ("H4_a1", r"H$_4$ 1.0~\AA"),
    ("H4_a2", r"H$_4$ 2.0~\AA"),
    ("LiH_r16", r"LiH 1.6~\AA"),
    ("LiH_r30", r"LiH 3.0~\AA"),
    ("BeH2_r133", r"BeH$_2$"),
    ("H2O_eq", r"H$_2$O eq."),
    ("H2O_str", r"H$_2$O str."),
]
TRAJ_SYS_LBL = dict(TRAJ_SYS)
TRAJ_SETTINGS = [
    ("strict", "(0, 0.05)"),
    ("risk020", "(0, 0.20)"),
    ("rho005", "(0.05, 0.05)"),
    ("rho010", "(0.10, 0.05)"),
    ("rho020", "(0.20, 0.05)"),
]
TRAJ_ARMS = [
    ("SG_SE_CS", "FC_SE_CS_DATA", "SG-SE-CS"),
    ("SG_SE", "FC_SE", "SG-SE"),
    ("SG_FULL", "FC_FULL", "SG-FULL"),
    ("SG_SE_CS+P", "FC_SE_CS", "SG-SE-CS+prior"),
]


def _to_stalled_target(x: dict) -> dict:
    exact = x.get("exact_energy_errors")
    if not exact or exact[-1] <= 1.6e-3:
        return x
    target = exact[-1] + 1e-4
    k = next((j for j, e in enumerate(x["energy_errors"]) if e <= target), None)
    if k is None:
        return x
    y = dict(x)
    y["selections"] = x["selections"][:k]
    y["iterations"] = k
    y["total_shots"] = float(sum(sel["shots"] for sel in y["selections"]))
    y["reached"] = True
    y["final_error"] = x["energy_errors"][k]
    y["exact_adapt_iterations"] = next(j for j, e in enumerate(exact) if e <= target)
    return y


rng_traj = np.random.default_rng(BASE_SEED + 33)
traj_recs: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(dict)
for sys_id, _ in TRAJ_SYS:
    for sid, _ in TRAJ_SETTINGS:
        for arm_id, code, _ in TRAJ_ARMS:
            if sid in ("rho005", "rho010", "rho020"):
                rows = load_jsonl_glob(str(PD / "traj_lo" / f"{sys_id}__{code}__{sid}.jsonl"))
            elif code == "FC_FULL":
                rows = load_jsonl_glob(str(LINF / "traj_li" / f"{sys_id}__FC_FULL__{sid}.jsonl"))
            else:
                rows = load_jsonl_glob(str(PD / "traj_li" / f"{sys_id}__{code}__{sid}.jsonl"))
            if rows:
                traj_recs[(sys_id, sid)][arm_id] = [_to_stalled_target(r) for r in rows]

traj_lines = []
traj_summary = {}
for idx_sys, (sys_id, sys_lbl) in enumerate(TRAJ_SYS):
    if idx_sys > 0:
        if traj_lines and traj_lines[-1].endswith(r"\\*"):
            traj_lines[-1] = traj_lines[-1][:-1]
        traj_lines.append(r"\midrule")
    traj_lines.append(r"\multicolumn{9}{@{}l}{\textbf{" + sys_lbl + r"}} \\*")
    strict_se = traj_recs.get((sys_id, "strict"), {}).get("SG_SE")
    tie_steps = []
    if strict_se:
        n_st = min(len(r["selections"]) for r in strict_se)
        tie_steps = [k for k in range(n_st) if np.mean([r["selections"][k]["cap_hit"] for r in strict_se]) > 0.5]
    first_set_for_sys = True
    for sid, slbl in TRAJ_SETTINGS:
        d = traj_recs.get((sys_id, sid), {})
        ref = d.get("SG_SE_CS")
        ref_tot = np.array([x["total_shots"] for x in ref], float) if ref else None
        ref_cap = float(np.mean([s["cap_hit"] for x in ref for s in x["selections"]])) if ref else 0.0
        wrote_any = False
        for arm_id, _, arm_tex in TRAJ_ARMS:
            r = d.get(arm_id)
            if not r:
                continue
            if not wrote_any and not first_set_for_sys:
                traj_lines.append(r"\addlinespace[2pt]")
            wrote_any = True
            first_set_for_sys = False
            n = len(r)
            tot = np.array([x["total_shots"] for x in r], float)
            its = np.array([x["iterations"] for x in r], float)
            sel = [s for x in r for s in x["selections"]]
            cap = float(np.mean([s["cap_hit"] for s in sel]))
            best = float(np.mean([s["exact_best"] for s in sel]))
            tie_sh = float(np.mean([sum(x["selections"][k]["shots"] for k in tie_steps if k < len(x["selections"])) / x["total_shots"] for x in r])) if tie_steps else float("nan")
            untied = float(np.mean([x["total_shots"] - sum(x["selections"][k]["shots"] for k in tie_steps if k < len(x["selections"])) for x in r])) if tie_steps else float(tot.mean())
            if arm_id == "SG_SE_CS":
                rcell = "1"
                r_val = 1.0
            elif ref_tot is not None:
                r_val, r_lo, r_hi = boot_ratio(tot, ref_tot, rng=rng_traj)
                dag = r"$^\dagger$" if (cap > 0.0 or ref_cap > 0.0) else ""
                rcell = f"{r_val:.2f}{dag} [{r_lo:.2f}, {r_hi:.2f}]"
            else:
                r_val, rcell = None, "--"
            reached = sum(bool(x["reached"]) for x in r)
            cap_str = r"$<1$" if (0.0 < 100 * cap < 0.5) else f"{100*cap:.0f}"
            traj_lines.append(
                f"{slbl} & {arm_tex} & {its.mean():.2f} & "
                f"{fmt_sci(tot.mean())} & {fmt_sci(untied)} & {rcell} & {cap_str} & {100*best:.0f} & "
                f"{(f'{100*tie_sh:.0f}' if tie_steps else '--')} \\\\*"
            )
            traj_summary[f"{sys_id}__{sid}__{arm_id}"] = {
                "n": n, "reached": reached, "iter": round(float(its.mean()), 2),
                "shots": float(tot.mean()), "untied": untied,
                "ratio": None if r_val is None else round(r_val, 2),
                "cap_pct": round(100 * cap, 1), "best_pct": round(100 * best, 1),
                "tie_pct": None if not tie_steps else round(100 * tie_sh, 1),
            }
    if traj_lines and traj_lines[-1].endswith(r"\\*"):
        traj_lines[-1] = traj_lines[-1][:-1]
(GEN / "gs_traj_body.tex").write_text("\n".join(traj_lines) + "\n", encoding="utf-8")
print(f"Wrote gs_traj_body.tex ({len(traj_lines)} lines)")

# Section 16: Paired leader-out vs leader-in trajectories (gs_leaderout_traj_body.tex)
rng_lotraj = np.random.default_rng(BASE_SEED + 34)
lotraj_lines = []
lotraj_summary = {"rows": [], "trials": 0, "reached": 0, "diff_path": 0, "max_dfinal_mHa": 0.0}
LO_TRAJ_SETTINGS = [("rho005", "0.05"), ("rho010", "0.10"), ("rho020", "0.20")]
for sys_id, sys_lbl in TRAJ_SYS:
    for arm_code, arm_tex in (("FC_SE_CS_DATA", "SG-SE-CS"), ("FC_SE", "SG-SE")):
        for sid, slbl in LO_TRAJ_SETTINGS:
            lo_r = load_jsonl_glob(str(PD / "traj_lo" / f"{sys_id}__{arm_code}__{sid}.jsonl"))
            li_r = load_jsonl_glob(str(PD / "traj_li" / f"{sys_id}__{arm_code}__{sid}.jsonl"))
            if not (lo_r and li_r):
                continue
            new_m = {int(r["trial"]): _to_stalled_target(r) for r in lo_r}
            old_m = {int(r["trial"]): _to_stalled_target(r) for r in li_r}
            trs = sorted(set(new_m) & set(old_m))
            a = np.array([new_m[t]["total_shots"] for t in trs], float)
            o = np.array([old_m[t]["total_shots"] for t in trs], float)
            idx_b = rng_lotraj.integers(0, len(a), size=(10000, len(a)))
            r_lo_ci, r_hi_ci = np.percentile(a[idx_b].mean(axis=1) / o[idx_b].mean(axis=1), [2.5, 97.5])
            rat = float(a.mean() / o.mean())
            reached = sum(bool(new_m[t]["reached"]) for t in trs)
            never_more = float(np.mean(a <= o))
            sel_lo = [s for t in trs for s in new_m[t]["selections"]]
            sel_li = [s for t in trs for s in old_m[t]["selections"]]
            dfinal = max(abs(new_m[t]["final_error"] - old_m[t]["final_error"]) for t in trs) * 1e3
            dtraj = []
            for t in trs:
                p_lo = np.array(new_m[t]["energy_errors"][: new_m[t]["iterations"] + 1], float)
                p_li = np.array(old_m[t]["energy_errors"][: old_m[t]["iterations"] + 1], float)
                kmin = min(len(p_lo), len(p_li))
                dtraj.append(1e3 * float(np.max(np.abs(p_lo[:kmin] - p_li[:kmin]))))
            n_diff = sum(d > 1e-3 for d in dtraj)
            lotraj_lines.append(
                f"{sys_lbl} & {slbl} & {arm_tex} & {len(trs)} & {reached} & {fmt_sci(o.mean())} & {fmt_sci(a.mean())} & "
                f"{rat:.2f} [{r_lo_ci:.2f}, {r_hi_ci:.2f}] & {100*never_more:.0f} & "
                f"{100*np.mean([s['exact_best'] for s in sel_li]):.0f} & {100*np.mean([s['exact_best'] for s in sel_lo]):.0f} & "
                f"{n_diff} & {max(dtraj):.2f} \\\\"
            )
            lotraj_summary["trials"] += len(trs)
            lotraj_summary["reached"] += reached
            lotraj_summary["diff_path"] += n_diff
            lotraj_summary["max_dfinal_mHa"] = max(lotraj_summary["max_dfinal_mHa"], float(dfinal))
            lotraj_summary["rows"].append({"sys": sys_id, "sid": sid, "arm": arm_tex, "ratio": round(rat, 2), "lo_shots": float(a.mean()), "li_shots": float(o.mean())})
# (Trajectories use traj_lo directly in gs_traj_body.tex; summary archived in gs_pd_facts.json["traj_lo"].)
print(f"Computed traj_lo summary ({len(lotraj_lines)} rows, trials={lotraj_summary['trials']})")

facts = {
    "core_trials": {"total": total_core_trials, "certified": total_core_cert, "full_caps": total_core_full_caps},
    "core_ratios_strict": {k: {"n": len(v), "med": round(float(np.median(list(v.values()))), 2), "min": round(min(v.values()), 2), "max": round(max(v.values()), 2), "wins": sum(1 for x in v.values() if x > 1.0)} for k, v in core_ratios["strict"].items()},
    "core_ratios_rho010": {k: {"n": len(v), "med": round(float(np.median(list(v.values()))), 2), "min": round(min(v.values()), 2), "max": round(max(v.values()), 2), "wins": sum(1 for x in v.values() if x > 1.0)} for k, v in core_ratios["rho010"].items()},
    "oracle_strict": {k: {"n": len(v), "med": round(float(np.median(list(v.values()))), 2), "min": round(min(v.values()), 2), "max": round(max(v.values()), 2)} for k, v in oracle_ratios["strict"].items()},
    "fbe_khz": {
        "strict": {"n": len(fbe["strict"]), "med": round(float(np.median(list(fbe["strict"].values()))), 1), "min": round(min(fbe["strict"].values()), 1), "max": round(max(fbe["strict"].values()), 1), "gt10": sum(1 for x in fbe["strict"].values() if x > 10)},
        "rho010": {"n": len(fbe["rho010"]), "med": round(float(np.median(list(fbe["rho010"].values()))), 1), "min": round(min(fbe["rho010"].values()), 1), "max": round(max(fbe["rho010"].values()), 1), "gt10": sum(1 for x in fbe["rho010"].values() if x > 10)},
        "strict_alt": {"n": len(fbe["strict_alt"]), "med": round(float(np.median(list(fbe["strict_alt"].values()))), 1)},
        "strict_fw": {k: round(v, 1) for k, v in fbe["strict_fw"].items()},
    },
    "lo_fixed": {
        "trials": lo_total_trials,
        "violations": lo_violations,
        "cs_loli_med": round(float(np.median([x[1] for x in lo_cs_ratios])), 2),
        "cs_loli_min": round(min(x[1] for x in lo_cs_ratios), 2),
        "cs_loli_max": round(max(x[1] for x in lo_cs_ratios), 2),
        "cs_lor0_med": round(float(np.median([x[1] for x in lo_vs_r0_cs])), 2),
        "cs_lir0_med": round(float(np.median([x[1] for x in li_vs_r0_cs])), 2),
    },
    "growth": {
        "strict_r2_med": round(float(np.median([x[1] for x in g_stats["strict"]])), 2),
        "strict_r125_med": round(float(np.median([x[2] for x in g_stats["strict"]])), 2),
        "rho010_r2_med": round(float(np.median([x[1] for x in g_stats["rho010"]])), 2),
        "rho010_r125_med": round(float(np.median([x[2] for x in g_stats["rho010"]])), 2),
        "max_ratio_shift": round(max(x[3] for x in g_stats["cs_shift"]), 2),
        "max_cs_mult": round(max(x[2] for x in g_stats["cs_shift"]), 2),
    },
    "floor": {
        "n_cert_all": fl_cert_all_states,
        "med_prior": {str(fl): round(float(np.median(fl_pr_all[fl])), 2) for fl in (8, 32, 128, 400)},
        "med_se": {str(fl): round(float(np.median(fl_se_all[fl])), 2) for fl in (8, 32, 128, 400)},
    },
    "grouping": {f"{k[0]}__{k[1]}": {"min": round(min(x[1] for x in v), 2), "max": round(max(x[1] for x in v), 2)} for k, v in grp_summary.items()},
    "freedman": {"rows": fr_tot_rows, "method_trials": fr_tot_method_trials, "stops": fr_tot_stops, "max_tight_pct": round(fr_max_tight_pct, 3), "qown_12_14": [(s, sid, round(rl, 2), round(rq, 2)) for s, sid, rl, rq in fr_qown_12_14]},
    "track_c": track_c,
    "noise_p2": noise_p2,
    "pilot2_rehome": p2_sum,
    "timings_isolated": {r["key"]: {k: round(r[k], 2) for k in ("prior_build_s","sample_s","cov_online_s","plan_alloc_s","design_solve_s","interval_s","trial_wall_s","peak_rss_mb","sim_dist_mb")} for r in tim_sto + tim_cas},
    "cisd": cisd_summary,
    "restart": restart_summary,
    "traj_li": traj_summary,
    "traj_lo": lotraj_summary,
}
_facts_json = json.dumps(facts, indent=2) + "\n"
for _facts_dest in (GEN / "gs_pd_facts.json", ROOT / "reframe" / "summaries" / "gs_pd_facts.json"):
    _facts_dest.parent.mkdir(parents=True, exist_ok=True)
    _tmp = _facts_dest.with_suffix(".json.tmp")
    _tmp.write_text(_facts_json, encoding="utf-8")
    os.replace(_tmp, _facts_dest)
print("Wrote gs_pd_facts.json (reports/generated/ & reframe/summaries/) — ALL TABLES & FACTS COMPLETE!")
