"""Hierarchy of the methods of the paper (Q1): the gain of every step, the total gain and the exact-covariance ceiling.

Reads unified pruned + convex records from runs/reframe_pd/ (plus unpruned SG-FULL from runs/reframe_linf/, where
dead-context pruning is an exact no-op).  Running this script reproduces reports/figures/fig_gs_hierarchy.pdf/.png
without clobbering the unified 13-row gs_hierarchy_body.tex owned by scripts/sync_pd_to_reports.py (pass
--write-table only if you explicitly want to regenerate the legacy 14-row body).

    python scripts/reframe_hierarchy.py    ->  figures/fig_gs_hierarchy.pdf/.png
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "runs" / "reframe_pd"
LINF = ROOT / "runs" / "reframe_linf"
V2 = ROOT / "runs" / "reframe_v2"
PAPER = ROOT.parent / "reports"
GEN = PAPER / "generated"
FIG = PAPER / "figures"
FIG.mkdir(exist_ok=True)

CAS_STATES = {"H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10"}
ALL_STATES = [
    "H4_a1_ADAPT3", "H4_a1_ADAPT5", "H4_a2_ADAPT2", "H4_a2_ADAPT5",
    "LiH_r16_HF", "LiH_r16_ADAPT2", "LiH_r16_ADAPT3", "LiH_r16_ADAPT4",
    "LiH_r30_HF", "LiH_r30_ADAPT3", "LiH_r30_ADAPT5",
    "BeH2_r133_ADAPT2", "BeH2_r133_ADAPT4", "BeH2_r133_ADAPT7", "BeH2_r133_ADAPT9",
    "H2O_eq_ADAPT11", "H2O_str_ADAPT8", "H2O_cas_eq_ADAPT10", "H2O_cas_str_ADAPT10",
]

NAME = {"IG": "IG-SE", "FULL": "SG-FULL", "SE": "SG-SE", "CS": "SG-SE-CS", "PRIOR": "SG-SE-CS+prior", "CS_O": "exact covariance", "SE_O": "SG-SE, exact covariance"}
# (key, numerator, denominator, label)
STEPS = [
    ("ig_se", "IG", "SE", "SE only $\\to$ SE + SG (IG-SE $\\to$ SG-SE)"),
    ("full_se", "FULL", "SE", "SG only $\\to$ SE + SG (SG-FULL $\\to$ SG-SE)"),
    ("se_cs", "SE", "CS", "SE + SG $\\to$ SG-SE-CS (measured covariance)"),
    ("se_prior", "SE", "PRIOR", "SE + SG $\\to$ SG-SE-CS+prior (classical state)"),
    ("se_oracle", "SE", "CS_O", "SE + SG $\\to$ exact covariance (reference)"),
    ("se_o_cs_o", "SE_O", "CS_O", "SG-SE $\\to$ SG-SE-CS, both exact (CS alone)"),
    ("full_cs", "FULL", "CS", "SG-FULL $\\to$ SG-SE-CS (total over SG-FULL)"),
    ("full_prior", "FULL", "PRIOR", "SG-FULL $\\to$ SG-SE-CS+prior (total over SG-FULL)"),
    ("full_oracle", "FULL", "CS_O", "SG-FULL $\\to$ exact covariance (total over SG-FULL)"),
    ("ig_cs", "IG", "CS", "IG-SE $\\to$ SG-SE-CS (total over IG-SE)"),
    ("ig_prior", "IG", "PRIOR", "IG-SE $\\to$ SG-SE-CS+prior (total over IG-SE)"),
    ("ig_oracle", "IG", "CS_O", "IG-SE $\\to$ exact covariance (total over IG-SE)"),
    ("cs_learn", "CS", "CS_O", "SG-SE-CS / exact covariance"),
    ("prior_learn", "PRIOR", "CS_O", "SG-SE-CS+prior / exact covariance"),
]


def _load_jsonl_glob(pattern: str) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _shots(rows: list[dict]) -> np.ndarray:
    return np.array([float(r["selection_shots"]) for r in rows], dtype=float)


def _certified(rows: list[dict]) -> int:
    return sum(1 for r in rows if r.get("status") == "certified")


def _load_arm(state: str, arm: str, setting: str) -> list[dict]:
    sub = "fixed_cas" if state in CAS_STATES else "fixed_core"
    if arm == "FULL":
        skey = "rho010_dom" if setting == "rho010" else "strict"
        rows = _load_jsonl_glob(str(LINF / sub / f"{state}__FC_FULL__{skey}*.jsonl"))
        if not rows and setting == "rho010":
            rows = _load_jsonl_glob(str(LINF / sub / f"{state}__FC_FULL__rho010*.jsonl"))
        return rows
    if arm == "IG":
        return _load_jsonl_glob(str(PD / "igse_pruned" / f"{state}__FC_SE__{setting}_pruned.jsonl"))
    if arm == "SE_O":
        return [] if (setting == "rho010" and state in CAS_STATES) else _load_jsonl_glob(str(PD / "aux_oracle" / f"{state}__FC_SE_ORACLE__{setting}.jsonl"))
    if arm == "CS_O":
        return [] if (setting == "rho010" and state in CAS_STATES) else _load_jsonl_glob(str(PD / "aux_oracle" / f"{state}__FC_SE_CS_ORACLE__{setting}.jsonl"))
    if arm == "WT_SE":
        return _load_jsonl_glob(str(V2 / f"{state}__FC_SE__{setting}__nr.jsonl"))
    if arm == "LINF_SE_UP":
        return _load_jsonl_glob(str(LINF / sub / f"{state}__FC_SE__{setting}*.jsonl"))
    code = {"SE": "FC_SE", "CS": "FC_SE_CS_DATA", "PRIOR": "FC_SE_CS"}[arm]
    return _load_jsonl_glob(str(PD / sub / f"{state}__{code}__{setting}.jsonl"))


def per_state(setting: str) -> dict:
    out: dict = defaultdict(dict)
    for state in ALL_STATES:
        for name in ("IG", "FULL", "SE", "CS", "PRIOR", "SE_O", "CS_O", "WT_SE", "LINF_SE_UP"):
            rows = _load_arm(state, name, setting)
            if rows:
                out[state][name] = (float(np.mean(_shots(rows))), _certified(rows) >= 0.95 * len(rows))
    return out


def gains(per: dict, num: str, den: str) -> dict:
    return {s: d[num][0] / d[den][0] for s, d in per.items() if num in d and den in d and d[num][1] and d[den][1]}


def cell(v) -> str:
    v = np.array(list(v), float)
    return f"{np.median(v):.2f} ({v.min():.2f}--{v.max():.2f})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw Figure 2 (fig_gs_hierarchy.pdf) from unified pruned runs/reframe_pd/.")
    parser.add_argument("--write-table", action="store_true", help="Also overwrite gs_hierarchy_body.tex (normally owned by sync_pd_to_reports.py)")
    args = parser.parse_args()
    result: dict = {}
    for setting in ("strict", "rho010"):
        per = per_state(setting)
        result[setting] = {key: gains(per, num, den) for key, num, den, _ in STEPS}
        result[setting]["wt_linf_se"] = gains(per, "WT_SE", "LINF_SE_UP")
    matched = set(result["rho010"]["se_oracle"])
    for key in ("se_oracle", "se_o_cs_o", "full_oracle", "cs_learn", "prior_learn"):
        result["rho010"][key] = {s: v for s, v in result["rho010"][key].items() if s in matched}
    if args.write_table:
        lines = []
        for key, _, _, label in STEPS:
            g0, g1 = result["strict"][key], result["rho010"][key]
            lines.append(f"{label} & {len(g0)} / {len(g1)} & {cell(g0.values())} & {cell(g1.values())} \\\\")
            if key in ("se_o_cs_o", "full_oracle", "ig_oracle"):
                lines.append(r"\midrule")
        (GEN / "gs_hierarchy_body.tex").write_text("\n".join(lines) + "\n\\bottomrule\n", newline="\n")
    print(f"[hierarchy] {'wt_linf_se':12s} rho0 {cell(result['strict']['wt_linf_se'].values())} n={len(result['strict']['wt_linf_se'])} | rho0.1 {cell(result['rho010']['wt_linf_se'].values())} n={len(result['rho010']['wt_linf_se'])}")
    for key, _, _, label in STEPS:
        print(f"[hierarchy] {key:12s} rho0 {cell(result['strict'][key].values())} n={len(result['strict'][key])} | rho0.1 {cell(result['rho010'][key].values())} n={len(result['rho010'][key])}")
    draw(result["strict"])


def draw(g: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    plt.rcParams.update({
        "font.size": 9.5, "axes.linewidth": 1.2, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#444444"
    RED = "#b3261e"
    W, H = 7.4, 7.35
    T_A, AX_A_TOP, AX_A_H = 0.06, 0.30, 2.38
    T_B, AX_B_TOP, AX_B_H = 2.84, 3.16, 3.08
    fig = plt.figure(figsize=(W, H))

    def fy(inches_from_top):
        return 1.0 - inches_from_top / H

    def med(key):
        v = np.array(list(g[key].values()), float)
        return np.median(v), v.min(), v.max()

    # ---------------------------------------------------------------- (a) method hierarchy
    ax = fig.add_axes([0.01, fy(AX_A_TOP + AX_A_H), 0.98, AX_A_H / H])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")
    BH, BW = 13.4, 24.5
    X1, X2, X3 = 0.5, 37.8, 75.0
    YT, YM, YB = 38.8, 23.0, 7.2
    DARK = "#2c3a47"
    # Unified Okabe-Ito method palette (consistent across Figs. 1, 2a, 3c, and SI Fig. S1):
    #   Baselines (IG-SE, SG-FULL): Slate #5C6773 / #F1F3F5
    #   Tier 1 (SG-SE):             Blue  #0072B2 / #E2F0F9
    #   Tier 2 (SG-SE-CS):          Green #009E73 / #E0F4ED
    #   Prior (SG-SE-CS+prior):     Verm. #D55E00 / #FDEEE4
    cas_oracle_pending = len(g["se_oracle"]) < len(ALL_STATES)
    boxes = {
        "IG": ("IG-SE", "Crawford per-gradient FC;\nSE only (no sharing)", (0, 1, 0), ("SG", "SE", "CS"), "#F1F3F5", "#5C6773", "-", X1, YT),
        "WT": ("SG-SE (weight)$^\\dagger$", "algebraic Pauli-weight FC;\nunpruned matched pair", (1, 1, 0), ("wt", "SE", "CS"), "#F1F3F5", "#5C6773", "--", X1, YM),
        "FULL": ("SG-FULL", "pool $\\ell_\\infty$ shared FC;\nno elimination", (1, 0, 0), ("SG", "SE", "CS"), "#F1F3F5", "#5C6773", "-", X1, YB),
        "SE": ("SG-SE", "Tier 1: pool $\\ell_\\infty$ SG + SE;\nfixed splitting $\\mathbf{x}^0$", (1, 1, 0), ("SG", "SE", "CS"), "#E2F0F9", "#0072B2", "-", X2, YM),
        "CS": ("SG-SE-CS", "Tier 2: + convex CS;\nmeasured covariances", (1, 1, 1), ("SG", "SE", "CS"), "#E0F4ED", "#009E73", "-", X3, YT),
        "PRIOR": ("SG-SE-CS+prior", "Tier 2: + convex CS;\nclassical-state prior", (1, 1, 1), ("SG", "SE", "CS"), "#FDEEE4", "#D55E00", "-", X3, YM),
        "CS_O": ("Exact covariance", ("CS with true-state cov.\n(n=17 STO-3G; CAS pending)" if cas_oracle_pending else "CS with true-state\ncovariance (reference)"), (1, 1, 1), ("SG", "SE", "CS"), "white", RED if cas_oracle_pending else "#444444", "--", X3, YB),
    }
    for k, (title, desc, chips, tags, fc, ec, ls, x0, yc) in boxes.items():
        y0 = yc - BH / 2
        ax.add_patch(FancyBboxPatch((x0, y0), BW, BH, boxstyle="round,pad=0.2,rounding_size=1.1", fc=fc, ec=ec, lw=1.6, ls=ls))
        cx = x0 + BW / 2
        is_pend = (k == "CS_O") and cas_oracle_pending
        ax.text(cx, y0 + BH - 0.50, title, ha="center", va="top", fontsize=9.4, fontweight="bold", color=RED if is_pend else "#1A1A1A")
        ax.text(cx, y0 + BH - 3.70, desc, ha="center", va="top", fontsize=7.6 if is_pend else 7.9, linespacing=1.12, color=RED if is_pend else "#222222")
        for j, (on, tag) in enumerate(zip(chips, tags)):
            xc = cx + (j - 1) * 6.8
            chip_fc = "#7a8694" if (on and tag == "wt") else (DARK if on else "white")
            chip_ec = "#5C6773" if (on and tag == "wt") else (DARK if on else "#aaaaaa")
            ax.add_patch(FancyBboxPatch((xc - 2.8, y0 + 0.9), 5.6, 3.6, boxstyle="round,pad=0.05,rounding_size=0.8", fc=chip_fc, ec=chip_ec, lw=0.9, ls="-" if on else (0, (2, 1.5))))
            ax.text(xc, y0 + 2.7, tag, ha="center", va="center", fontsize=7.8, fontweight="bold", color="white" if on else "#aaaaaa")

    def arrow(a, b, key, ls="-", t=0.5, dya=0.0, dyb=0.0, pending=False, col=None):
        xa, ya = boxes[a][7] + BW + 0.8, boxes[a][8] + dya
        xb, yb = boxes[b][7] - 0.8, boxes[b][8] + dyb
        acol = RED if pending else (col or "#222222")
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-|>", mutation_scale=13, lw=2.0, color=acol, ls=ls, shrinkA=0, shrinkB=0, zorder=2))
        m = med(key)[0]
        lbl = f"{m:.2f}$\\times$*" if pending else f"{m:.2f}$\\times$"
        ax.text(xa + t * (xb - xa), ya + t * (yb - ya), lbl, ha="center", va="center", fontsize=9.8, fontweight="bold", color=RED if pending else "#1A1A1A", zorder=5,
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6", fc="white", ec=RED if pending else "#555555", lw=1.0))

    arrow("IG", "SE", "ig_se", dyb=3.2)
    arrow("WT", "SE", "wt_linf_se", ls="-", col="#5C6773", dyb=0.0)
    arrow("FULL", "SE", "full_se", dyb=-3.2)
    arrow("SE", "CS", "se_cs", dya=3.2)
    arrow("SE", "PRIOR", "se_prior", dya=0.0)
    arrow("SE", "CS_O", "se_oracle", ls="-", col="#5C6773", dya=-3.2, pending=cas_oracle_pending)
    ax.text(X2 + 0.2, 13.0, "Ingredients", fontsize=7.8, fontweight="bold", va="top", ha="left")
    ax.text(X2 + 0.2, 10.2, "SG  pool $\\ell_\\infty$ ($\\max_i|a_{ij}|$) FC\nSE  successive elimination\nCS  convex coefficient\n      splitting (joint $\\mathbf{x}, \\mathbf{n}$)", fontsize=7.4, va="top", ha="left", linespacing=1.25)
    fig.text(0.012, fy(T_A), "(a)", fontsize=10.5, fontweight="bold", va="top")

    # ---------------------------------------------------------------- (b) state-by-state range
    ax = fig.add_axes([0.385, fy(AX_B_TOP + AX_B_H), 0.375, AX_B_H / H])
    rows = [
        ("wt_linf_se", r"weight $\to$ $\ell_\infty$ SG-SE$^\dagger$", 0),
        ("ig_se", r"IG-SE $\to$ SG-SE", 0),
        ("full_se", r"SG-FULL $\to$ SG-SE", 0),
        ("se_cs", r"SG-SE $\to$ SG-SE-CS", 1),
        ("se_prior", r"SG-SE $\to$ SG-SE-CS+prior", 1),
        ("se_oracle", r"SG-SE $\to$ exact cov.", 1),
        ("se_o_cs_o", "CS alone (exact cov.)", 1),
        ("full_cs", r"SG-FULL $\to$ SG-SE-CS", 2),
        ("full_prior", r"SG-FULL $\to$ SG-SE-CS+prior", 2),
        ("ig_cs", r"IG-SE $\to$ SG-SE-CS", 2),
        ("ig_prior", r"IG-SE $\to$ SG-SE-CS+prior", 2),
    ]
    groups = ["Tier 1\n(fixed-split\n" + r"$\ell_\infty$ SG-SE)", "Tier 2\n(add convex\nsplitting)", "Total gain\nover\nbaselines"]
    colors = {"H4": BLUE, "LiH": ORANGE, "BeH2": GREEN, "H2O": PINK, "CAS": GREY}
    markers = {"H4": "o", "LiH": "s", "BeH2": "^", "H2O": "D", "CAS": "P"}
    # Mechanisms analyzed in Sec. IV.B:
    # (a) finite-sample covariance penalty on H4 2.0 A ADAPT 2 (data-only SG-SE-CS)
    # (b) low-overlap fragmentation on 8-qubit H4 1.0 A ADAPT 3 and H4 2.0 A ADAPT 5
    # (c) dedicated per-gradient contexts beating fixed-assignment shared contexts in IG-SE -> SG-SE
    #     on LiH 3.0 A ADAPT 5 (0.77x), LiH 1.6 A ADAPT 4 (0.81x), H2O str. ADAPT 8 (0.86x),
    #     and 16q CAS(8e,8o) eq. (0.46x) & str. (0.21x; 0.57x vs fixed SG-SE-CS)
    RING_STATES = {
        "ig_se": {"H2O_cas_str_ADAPT10": "c", "H2O_cas_eq_ADAPT10": "", "LiH_r30_ADAPT5": "", "LiH_r16_ADAPT4": "", "H2O_str_ADAPT8": ""},
        "se_cs": {"H4_a2_ADAPT2": "a", "H4_a1_ADAPT3": "b", "H4_a2_ADAPT5": ""},
        "se_prior": {"H4_a1_ADAPT3": "", "H4_a2_ADAPT5": ""},
        "se_oracle": {"H4_a1_ADAPT3": "", "H4_a2_ADAPT5": ""},
        "se_o_cs_o": {"H4_a1_ADAPT3": "", "H4_a2_ADAPT5": ""},
        "full_cs": {"H4_a1_ADAPT3": ""},
        "full_prior": {"H4_a1_ADAPT3": ""},
        "full_oracle": {"H4_a1_ADAPT3": ""},
        "ig_cs": {"H2O_cas_str_ADAPT10": "", "H4_a2_ADAPT2": ""},
        "ig_prior": {"H2O_cas_str_ADAPT10": ""},
    }

    def fam(state):
        return "CAS" if "_cas_" in state else "H4" if state.startswith("H4") else "LiH" if state.startswith("LiH") else "BeH2" if state.startswith("BeH2") else "H2O"

    group_y, dividers = [], []
    ypos, y, last = [], 0.0, None
    for key, label, grp in rows:
        if last is not None and grp != last:
            dividers.append(y - 0.175)
            y += 0.65
        ypos.append(y)
        y += 1.0
        last = grp
    rng = np.random.default_rng(7)
    for gi in range(3):
        ys = [yy for (kk, ll, gg), yy in zip(rows, ypos) if gg == gi]
        group_y.append(np.mean(ys))
    XLO, XHI = 0.16, 32.0
    for xv in (0.2, 0.5, 2, 5, 10, 20):
        ax.axvline(xv, color="#e0e0e0", lw=0.7, ls="--", zorder=0.5)
    ax.axvspan(XLO, 1.0, color="#d32f2f", alpha=0.06, lw=0, zorder=0.2)
    for dy_div in dividers:
        ax.axhline(dy_div, color="#d0d0d0", lw=0.8, zorder=1.0)
    ax.axvline(1.0, color="black", lw=1.8, zorder=2)
    CALLOUT = {
        ("ig_se", "c"): (5.5, 0.0, "left", "center"),
        ("se_cs", "a"): (-4.0, 5.5, "right", "bottom"),
        ("se_cs", "b"): (-6.5, 0.0, "right", "center"),
    }
    for (key, label, grp), y in zip(rows, ypos):
        rmap = RING_STATES.get(key, {})
        # Deterministic vertical jitter with clean separation for near-coincident <1 points
        loss_items = [(s, v) for s, v in g[key].items() if v < 1.0]
        loss_items.sort(key=lambda kv: kv[1])
        loss_offsets = {}
        if len(loss_items) >= 2:
            # Spread tightly-clustered <1 markers (within 10% in x) evenly in y so none collide
            clustered = [
                (sl, vl) for sl, vl in loss_items
                if any(sl != s2 and abs(np.log(vl / v2)) < 0.10 for s2, v2 in loss_items)
            ]
            if len(clustered) >= 2:
                spread = np.linspace(-0.22, 0.22, len(clustered))
                for (sl, _), off_y in zip(clustered, spread):
                    loss_offsets[sl] = float(off_y)
        for s, v in g[key].items():
            jitter = rng.uniform(-0.24, 0.24)
            yy = y + loss_offsets.get(s, jitter)
            f = fam(s)
            ringed = (v < 1.0)
            letter = rmap.get(s, "") if ringed else ""
            ax.plot(v, yy, markers[f], ms=5.8 if ringed else 5.0, mfc=colors[f], mec=RED if ringed else "white", mew=1.5 if ringed else 0.45, zorder=5 if ringed else 3)
            if letter:
                dx, dy, ha, va = CALLOUT.get((key, letter), (0.0, 4.5, "center", "bottom"))
                ax.annotate(letter, (v, yy), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=9.2, fontweight="bold", color=RED, zorder=7)
        m, lo, hi = med(key)
        ax.plot([lo, hi], [y, y], color="#888888", lw=2.0, zorder=1.5)
        ax.plot([m, m], [y - 0.38, y + 0.38], color="black", lw=2.8, zorder=4)
        is_row_pend = cas_oracle_pending and key in ("se_oracle", "se_o_cs_o")
        txt_r = f"{m:.2f}  ({lo:.2f}\u2013{hi:.2f})*" if is_row_pend else f"{m:.2f}  ({lo:.2f}\u2013{hi:.2f})"
        ax.text(1.03, y, txt_r, transform=ax.get_yaxis_transform(), va="center", fontsize=9.0, color=RED if is_row_pend else "#1A1A1A")
    ax.set_xscale("log")
    ax.set_xlim(XLO, XHI)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"], fontsize=9.2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in rows], fontsize=9.0)
    ax.set_ylim(max(ypos) + 0.6, -0.6)
    fig.canvas.draw()
    for gi, yy in enumerate(group_y):
        yfig = ax.transData.transform((1, yy))[1] / fig.bbox.height
        fig.text(0.012, yfig, groups[gi], fontsize=9.0, fontweight="bold", va="center", ha="left", color="#222222", linespacing=1.15)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    trans = ax.get_xaxis_transform()
    drop = -0.135
    ax.text(0.92, drop, "\u2190 later needs more", transform=trans, ha="right", va="top", fontsize=8.6, color=RED, fontweight="bold")
    ax.text(1.10, drop, "needs fewer \u2192", transform=trans, ha="left", va="top", fontsize=8.6, color="#2e7d32", fontweight="bold")
    axc = 0.385 + 0.375 / 2
    fig.text(axc, fy(AX_B_TOP + AX_B_H + 0.60), "shots of earlier method / shots of later method", ha="center", va="top", fontsize=9.4)
    ax.text(1.03, -0.62, "median  (min\u2013max)", transform=ax.get_yaxis_transform(), fontsize=9.0, va="bottom", fontweight="bold")
    handles = [Line2D([], [], marker=markers[k], ls="none", color=colors[k], ms=6.0, label=n)
               for k, n in (("H4", "H$_4$"), ("LiH", "LiH"), ("BeH2", "BeH$_2$"), ("H2O", "H$_2$O"), ("CAS", "CAS(8e,8o)"))]
    handles.append(Line2D([], [], marker="|", ls="none", color="black", ms=10.0, mew=2.6, label="median"))
    handles.append(Line2D([], [], color="#888888", lw=2.2, label="range"))
    handles.append(Line2D([], [], marker="o", ls="none", mfc="white", mec=RED, mew=1.5, ms=6.0, label="ringed: <1 (a\u2013c: see caption)"))
    fig.legend(handles=handles, ncol=8, frameon=False, loc="center", bbox_to_anchor=(0.5, fy(AX_B_TOP + AX_B_H + 0.96)), fontsize=8.5, handlelength=1.2, handletextpad=0.3, columnspacing=0.65)
    fig.text(0.012, fy(T_B), "(b)", fontsize=10.5, fontweight="bold", va="top")

    fig.savefig(FIG / "fig_gs_hierarchy.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_gs_hierarchy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / "fig_gs_hierarchy.pdf")


if __name__ == "__main__":
    main()
