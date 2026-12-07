#!/usr/bin/env python3
"""Regenerate SI Tables S22 (singlet-UCCSD trajectories) and S23 (multireference
N2 CAS(6e,6o) and adaptive-nu stress tests) from unified pruned runs/reframe_pd/.

Usage:
    cd part2_estimator_design
    python scripts/sync_r4_tables.py
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "runs" / "reframe_pd"
GEN = ROOT.parent / "reports" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
BASE_SEED = 20261116


def fmt_sci(x: float) -> str:
    if x == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(x))))
    mant = x / (10 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return rf"${mant:.2f}\times10^{{{exp}}}$"


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def boot_ratio(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> tuple[float, float, float]:
    ratio = float(a.mean() / b.mean())
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    rb = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    lo, hi = np.percentile(rb, [2.5, 97.5])
    return ratio, float(lo), float(hi)


def gen_b3_singlet() -> None:
    """Singlet-UCCSD trajectories (gs_b3_singlet_body.tex) from unified runs/reframe_pd/b3_singlet.json."""
    rng = np.random.default_rng(BASE_SEED + 23)
    raw = json.loads((PD / "b3_singlet.json").read_text(encoding="utf-8"))
    by_key: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for r in raw:
        by_key[(r["system"], r["method"], float(r["rho"]))].append(r)

    systems = [
        ("H4_a1", r"H$_4$ 1.0~\AA"),
        ("H4_a2", r"H$_4$ 2.0~\AA"),
        ("LiH_r16", r"LiH 1.6~\AA"),
        ("LiH_r30", r"LiH 3.0~\AA"),
        ("BeH2_r133", r"BeH$_2$"),
        ("H2O_eq", r"H$_2$O eq."),
        ("H2O_str", r"H$_2$O str."),
    ]
    lines = []
    for idx, (sys_id, lbl) in enumerate(systems):
        if idx > 0:
            lines.append(r"\midrule")
        for rho, rlbl in [(0.0, "0"), (0.1, "0.1")]:
            se_r = by_key[(sys_id, "FC_SE", rho)]
            alt_r = by_key[(sys_id, "FC_SE_ALT", rho)]
            cs_r = by_key[(sys_id, "FC_SE_CS_DATA", rho)]
            if not (se_r and cs_r):
                continue
            pool_m = int(se_r[0]["pool_size"])
            n_ctx = int(se_r[0]["n_contexts"])
            iters = float(np.mean([r["iterations"] for r in cs_r]))
            se_a = np.array([float(r["total_shots"]) for r in se_r], dtype=float)
            cs_a = np.array([float(r["total_shots"]) for r in cs_r], dtype=float)
            rat, lo, hi = boot_ratio(se_a, cs_a, rng=rng)
            cap_se = sum(int(r.get("capped_steps", 0)) for r in se_r)
            cap_cs = sum(int(r.get("capped_steps", 0)) for r in cs_r)
            cap_alt = sum(int(r.get("capped_steps", 0)) for r in alt_r) if alt_r else 0
            dag_cs = r"$^\dagger$" if (cap_se > 0 or cap_cs > 0) else ""
            dag_alt = r"$^\dagger$" if (cap_se > 0 or cap_alt > 0) else ""
            alt_cell = "--"
            if alt_r:
                alt_a = np.array([float(r["total_shots"]) for r in alt_r], dtype=float)
                alt_cell = f"{se_a.mean() / alt_a.mean():.2f}{dag_alt}"
            lines.append(
                f"{lbl} & {pool_m} & {fmt_int(n_ctx)} & {rlbl} & {iters:.1f} & "
                f"{fmt_sci(se_a.mean())} & {fmt_sci(cs_a.mean())} & {alt_cell} & "
                f"{rat:.2f}{dag_cs} [{lo:.2f}, {hi:.2f}] & {cap_se}/{cap_alt}/{cap_cs} \\\\"
            )
    (GEN / "gs_b3_singlet_body.tex").write_text("\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")
    print(f"Wrote gs_b3_singlet_body.tex ({len(lines)} lines)")


def gen_b4_n2() -> None:
    """Multireference N2 CAS(6e,6o) and adaptive-nu stress tests (gs_b4_n2_body.tex) from unified runs/reframe_pd/b4_n2_unified.json."""
    raw = json.loads((PD / "b4_n2_unified.json").read_text(encoding="utf-8"))
    agg: dict[tuple[str, str], list[float]] = defaultdict(list)
    ovl: dict[str, float] = {}
    for r in raw:
        agg[(r["state_id"], r["variant"])].extend(r["shots"])
        if r.get("overlap") is not None:
            ovl[r["state_id"]] = float(r["overlap"])

    states = [
        ("N2_r2.2_ADAPT10", r"N$_2$ 2.2~\AA, ADAPT 10"),
        ("N2_r2.2_ADAPT12", r"N$_2$ 2.2~\AA, ADAPT 12"),
        ("N2_r2.2_ADAPT13", r"N$_2$ 2.2~\AA, ADAPT 13"),
        ("BeH2_r133_ADAPT9", r"BeH$_2$, ADAPT 9"),
        ("H2O_eq_ADAPT11", r"H$_2$O eq., ADAPT 11"),
        ("H2O_str_CISD", r"H$_2$O str., CISD"),
        ("H4_a1_CISD", r"H$_4$ 1.0~\AA, CISD"),
        ("H4_a2_CISD", r"H$_4$ 2.0~\AA, CISD"),
    ]
    lines = []
    for st, lbl in states:
        se_m = float(np.mean(agg[(st, "se")]))
        cs_m = float(np.mean(agg[(st, "cs_data")]))
        pf_m = float(np.mean(agg[(st, "prior_fixed")]))
        pa_m = float(np.mean(agg[(st, "prior_adapt")]))
        lines.append(
            f"{lbl} & {ovl[st]:.4f} & {fmt_sci(cs_m)} & "
            f"{se_m / cs_m:.2f} & {pf_m / cs_m:.2f} & {pa_m / cs_m:.2f} \\\\"
        )
    (GEN / "gs_b4_n2_body.tex").write_text("\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")
    print(f"Wrote gs_b4_n2_body.tex ({len(lines)} rows)")


def main() -> None:
    gen_b3_singlet()
    gen_b4_n2()


if __name__ == "__main__":
    main()
