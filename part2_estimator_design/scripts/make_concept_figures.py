"""Generate the two conceptual main-text figures for the ADAPT-VQE manuscript:
  1. reports/figures/fig_toy_circuits.pdf       : Airy single-column vertical 3-stage
     progression with minimal 2-qubit Clifford diagonalization circuits (U1=I, U2=I⊗H):
     (a) Candidate sharing -> (b) Convex splitting -> (c) Context retirement.
  2. reports/figures/fig_bernstein_intuition.pdf : Single-column empirical-Bernstein
     variance-vs-range intuition comparing a compact Beta(3,3) density against a
     lower-variance, wider-support continuous mixture (semi-log y-axis), paired with
     exact n=1,000 asymptotic vs. Maurer-Pontil finite-sample half-widths.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from scipy.special import beta as beta_fn
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Arc
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "reports" / "figures"

# Unified Okabe-Ito manuscript palette
BLUE = "#0072B2"
BLUE_BG = "#EFF6FC"
GREEN = "#009E73"
GREEN_BG = "#ECF8F3"
ORANGE = "#D55E00"
ORANGE_BG = "#FEF2E9"
SLATE = "#525E6A"
SLATE_BG = "#F4F6F9"
DARK = "#1A2026"
GREY_MUTED = "#6B7785"
GREY_LINE = "#CBD2D9"
DIVIDER = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rbox(ax, x, y, w, h, fc="white", ec=DARK, lw=0.95, ls="-", pad=0.02, r=0.10, zorder=3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, color=DARK, lw=1.2, ls="-", rad=0.0, zorder=4):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.4,head_width=2.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_meter(ax, cx, cy, size=0.38, ec=DARK, fc="white", lw=0.88, zorder=5, alpha=1.0):
    s = size
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s,
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder, alpha=alpha))
    dial_y = cy - s * 0.21
    dial_d = s * 0.68
    ax.add_patch(Arc((cx, dial_y), width=dial_d, height=dial_d,
                     angle=0, theta1=0, theta2=180, edgecolor=ec, linewidth=lw * 0.92,
                     zorder=zorder + 1, alpha=alpha))
    ax.plot([cx, cx + s * 0.24], [dial_y, cy + s * 0.25],
            color=ec, lw=lw * 0.95, solid_capstyle="round", zorder=zorder + 1, alpha=alpha)


def draw_gate(ax, cx, cy, label, size=0.38, ec=DARK, fc="white", lw=0.95,
              fontsize=7.3, color=DARK, zorder=5, alpha=1.0, dy_frac=-0.065):
    s = size
    ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s,
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder, alpha=alpha))
    ax.text(cx, cy + s * dy_frac, label, ha="center", va="center", fontsize=fontsize,
            color=color, fontweight="medium", zorder=zorder + 1, alpha=alpha)


def draw_2q_circuit(ax, x0, y_mid, hadamard_q2: bool, title: str,
                    ec=BLUE, bg=BLUE_BG, retired: bool = False,
                    box_w=3.34, box_h=1.52, gsz=0.36):
    bx = x0
    by = y_mid - box_h / 2

    fc = SLATE_BG if retired else bg
    edge = GREY_MUTED if retired else ec
    txt_c = GREY_MUTED if retired else DARK
    wire_c = GREY_MUTED if retired else DARK
    ls = "--" if retired else "-"
    alpha = 0.65 if retired else 1.0

    rbox(ax, bx, by, box_w, box_h, fc=fc, ec=edge, lw=0.9, ls=ls, pad=0.02, r=0.09, zorder=2)
    ax.text(bx + box_w / 2, by + box_h - 0.19, title, ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=GREY_MUTED if retired else ec, zorder=5)

    dy = box_h * 0.29
    y_center = y_mid - (0.07 if not retired else -0.01)
    y1 = y_center + dy * 0.56
    y2 = y_center - dy * 0.60

    # Generous space after |psi_m>, then one unbroken vertical bar cleanly joining both wires
    ket_x = bx + 0.37
    wx0 = bx + 0.82
    mx = bx + box_w - 0.88

    ax.text(ket_x, (y1 + y2) / 2, r"$|\psi_m\rangle$", ha="center", va="center",
            fontsize=7.3, color=txt_c, zorder=5)

    # Standard multi-qubit input bar extending slightly past both wires, with unbroken joins
    ax.plot([wx0, wx0], [y2 - 0.12, y1 + 0.12],
            color=wire_c, lw=1.05, solid_capstyle="butt", zorder=4, alpha=alpha)
    for yw in (y1, y2):
        ax.plot([wx0, mx], [yw, yw], color=wire_c, lw=0.98, zorder=3, alpha=alpha)

    if hadamard_q2:
        hx = wx0 + (mx - wx0) * 0.48
        draw_gate(ax, hx, y2, "H", size=gsz, ec=edge, fc="white", lw=0.95,
                  fontsize=7.3, color=edge, zorder=5, alpha=alpha)

    draw_meter(ax, mx, y1, size=gsz, ec=wire_c, fc="white", lw=0.88, zorder=5, alpha=alpha)
    draw_meter(ax, mx, y2, size=gsz, ec=wire_c, fc="white", lw=0.88, zorder=5, alpha=alpha)

    ox = bx + box_w - 0.25
    for yw, lbl in [(y1, r"$Z_1$"), (y2, r"$X_2$" if hadamard_q2 else r"$Z_2$")]:
        ax.plot([mx + gsz / 2, ox - 0.22], [yw + 0.023, yw + 0.023],
                color=wire_c, lw=0.60, zorder=4, alpha=alpha)
        ax.plot([mx + gsz / 2, ox - 0.22], [yw - 0.023, yw - 0.023],
                color=wire_c, lw=0.60, zorder=4, alpha=alpha)
        ax.text(ox, yw, lbl, ha="center", va="center",
                fontsize=7.3, fontweight="bold" if lbl == r"$Z_1$" else "normal",
                color=txt_c, zorder=6)

    if retired:
        ax.text(bx + box_w / 2, by + 0.14, "retired (0 shots)", ha="center", va="center",
                fontsize=6.7, style="italic", color=SLATE, zorder=6)

    return {
        "z1": (bx + box_w + 0.04, y1),
        "q2": (bx + box_w + 0.04, y2),
    }


def make_toy_circuits(out_pdf: Path, preview_png: Path | None = None):
    """Airy single-column vertical 3-stage progression (3.42 in wide)."""
    fig, axes = plt.subplots(
        3, 1, figsize=(3.42, 4.95),
        gridspec_kw={"hspace": 0.14},
    )

    specs = [
        ("share",  "(a) Candidate sharing",  BLUE),
        ("split",  "(b) Convex splitting",   GREEN),
        ("retire", "(c) Context retirement", ORANGE),
    ]

    for idx, (ax, (mode, title, col)) in enumerate(zip(axes, specs)):
        ax.set_xlim(0, 7.75)
        ax.set_ylim(0, 3.88)
        ax.set_aspect("equal")
        ax.axis("off")

        ax.text(0.06, 3.68, title, ha="left", va="center",
                fontsize=8.3, fontweight="bold", color=col)

        retired = (mode == "retire")
        c1 = draw_2q_circuit(
            ax, x0=0.06, y_mid=2.66, hadamard_q2=False,
            title=r"$\alpha=1$ ($U_1=I$)",
            ec=BLUE, bg=BLUE_BG, retired=retired,
        )
        c2 = draw_2q_circuit(
            ax, x0=0.06, y_mid=0.92, hadamard_q2=True,
            title=r"$\alpha=2$ ($U_2=I\otimes\mathsf{H}$)",
            ec=GREEN, bg=GREEN_BG, retired=False,
        )

        # Spacious arrow corridor (x = 3.44 to 4.92) -> 1.48 units wide
        ex, ew, eh = 4.92, 2.75, 1.16
        if retired:
            rbox(ax, ex, 2.08, ew, eh, fc=SLATE_BG, ec=GREY_MUTED, lw=0.88, ls="--")
            ax.text(ex + ew / 2, 2.86, r"$D_1 = aZ_1 + bZ_2$", ha="center", va="center",
                    fontsize=7.5, color=GREY_MUTED, zorder=5)
            ax.text(ex + ew / 2, 2.40, "eliminated", ha="center", va="center",
                    fontsize=7.2, style="italic", color=ORANGE, fontweight="bold", zorder=5)
        else:
            rbox(ax, ex, 2.08, ew, eh, fc="white", ec=DARK, lw=0.95)
            ax.text(ex + ew / 2, 2.86, r"$D_1 = aZ_1 + bZ_2$", ha="center", va="center",
                    fontsize=7.5, fontweight="bold", color=DARK, zorder=5)
            sub1 = r"reads $Z_1, Z_2$ ($\alpha=1$)" if mode == "share" else r"split $w_{11}+w_{12}=1$"
            ax.text(ex + ew / 2, 2.40, sub1, ha="center", va="center",
                    fontsize=6.9, color=SLATE if mode == "share" else GREEN, zorder=5)

        rbox(ax, ex, 0.34, ew, eh, fc="white",
             ec=DARK if not retired else ORANGE, lw=0.95 if not retired else 1.15)
        ax.text(ex + ew / 2, 1.12, r"$D_2 = cZ_1 + dX_2$", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=DARK, zorder=5)
        sub2 = (r"reuses $Z_1$ ($\alpha=1$)" if mode == "share"
                else (r"split $w_{21}+w_{22}=1$" if mode == "split" else r"survives ($w_{21}=0$)"))
        ax.text(ex + ew / 2, 0.66, sub2, ha="center", va="center",
                fontsize=6.9, color=BLUE if mode == "share" else (GREEN if mode == "split" else ORANGE), zorder=5)

        x1, y1z1 = c1["z1"]
        _, y1z2 = c1["q2"]
        x2, y2z1 = c2["z1"]
        _, y2x2 = c2["q2"]

        if mode == "share":
            arr(ax, x1, y1z1, ex - 0.06, 2.90, color=BLUE, lw=1.45)
            arr(ax, x1, y1z1 - 0.03, ex - 0.06, 1.24, color=BLUE, lw=1.25, ls="--", rad=-0.09)
            arr(ax, x1, y1z2, ex - 0.06, 2.38, color=SLATE, lw=1.05)
            arr(ax, x2, y2x2, ex - 0.06, 0.60, color=SLATE, lw=1.05)
            ax.text(4.14, y2z1, "unused", ha="center", va="center",
                    fontsize=6.7, color=GREY_MUTED, style="italic")
        elif mode == "split":
            arr(ax, x1, y1z1, ex - 0.06, 2.92, color=BLUE, lw=1.4)
            arr(ax, x1, y1z1 - 0.03, ex - 0.06, 1.28, color=BLUE, lw=1.15, ls="--", rad=-0.08)
            arr(ax, x1, y1z2, ex - 0.06, 2.36, color=SLATE, lw=1.0)
            arr(ax, x2, y2z1 + 0.03, ex - 0.06, 2.66, color=GREEN, lw=1.15, ls="--", rad=0.08)
            arr(ax, x2, y2z1, ex - 0.06, 0.98, color=GREEN, lw=1.4)
            arr(ax, x2, y2x2, ex - 0.06, 0.58, color=SLATE, lw=1.0)
        else:
            arr(ax, x2, y2z1, ex - 0.06, 1.12, color=GREEN, lw=1.5)
            arr(ax, x2, y2x2, ex - 0.06, 0.60, color=SLATE, lw=1.1)
            ax.text(4.18, 1.32, r"$w_{22}=1$", ha="center", va="center",
                    fontsize=7.0, color=GREEN, fontweight="bold")

        # Subtle horizontal divider beneath panels (a) and (b)
        if idx < 2:
            ax.plot([0.06, 7.67], [0.04, 0.04], color=DIVIDER, lw=0.85, zorder=1)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    if preview_png is not None:
        fig.savefig(preview_png, dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def make_bernstein_intuition(out_pdf: Path, preview_png: Path | None = None):
    """Single-column JCTC figure:
      (a) Semi-log density plot of smooth bell-shaped Beta(3,3) on [-1.5, 1.5]
          (B=3, var=0.32) vs. narrow-peak heavy-tailed mixture on [-4.5, 4.5]
          (B=9, var=0.20, ~37% smaller variance), with support bars in a clean
          borderless shared-x strip beneath the log axis.
      (b) Direct horizontal bar comparison at n = 1,000 shots (t = 12):
          asymptotic Gaussian CI (orange narrower) vs. finite-sample Maurer-Pontil
          EB CI (orange 1.9x wider).
    """
    L_A = 1.5
    B_A = 2.0 * L_A  # 3.0
    a_A = 3.0        # Beta(3,3) -> (1 - u^2)^2: smooth Gaussian-like bell, p(+-L)=p'(+-L)=0

    L_B = 4.5
    B_B = 2.0 * L_B  # 9.0
    s0 = 0.22
    eps = 0.026
    a_B = 1.2
    Z_Bcore = norm.cdf(L_B / s0) - norm.cdf(-L_B / s0)

    def pdf_A(x):
        u = np.asarray(x, dtype=float) / L_A
        out = np.zeros_like(u)
        m = np.abs(u) <= 1.0
        out[m] = ((1.0 - u[m]**2) ** (a_A - 1.0)) / (2.0 ** (2 * a_A - 1) * beta_fn(a_A, a_A) * L_A)
        return out

    def pdf_B(x):
        x = np.asarray(x, dtype=float)
        u = x / L_B
        out = np.zeros_like(x)
        m = np.abs(u) < 1.0
        core = norm.pdf(x[m], 0.0, s0) / Z_Bcore
        tail = ((1.0 - u[m]**2) ** (a_B - 1.0)) / (2.0 ** (2 * a_B - 1) * beta_fn(a_B, a_B) * L_B)
        out[m] = (1.0 - eps) * core + eps * tail
        return out

    trap = getattr(np, "trapezoid", np.trapz)
    gx = np.linspace(-L_B, L_B, 240_001)
    pA_g, pB_g = pdf_A(gx), pdf_B(gx)
    var_A = trap(gx**2 * pA_g, gx)
    var_B = trap(gx**2 * pB_g, gx)

    n_ref = 1000
    t_ref = 12.0

    def eb_rad(n, var, B, t):
        # Exact SI eq. (S10) / src/reframe.py:162-170 at h_ib = 1, s_{i,alpha} = sqrt(var):
        # log_h = ln(2*h/eta) = t - ln(2) since t = ln(4/eta).
        log_h = t - np.log(2.0)
        spread = np.sqrt(var) + B * np.sqrt(2.0 * log_h / (n - 1.0))
        v_bar = min(B**2 / 4.0, spread**2)
        return np.sqrt(2.0 * v_bar * t / n) + (2.0 / 3.0) * (B * t / n)

    r_g_A = np.sqrt(2.0 * var_A * t_ref / n_ref)
    r_g_B = np.sqrt(2.0 * var_B * t_ref / n_ref)
    r_eb_A = eb_rad(n_ref, var_A, B_A, t_ref)
    r_eb_B = eb_rad(n_ref, var_B, B_B, t_ref)
    var_drop_pct = 100.0 * (var_A - var_B) / var_A
    print(f"Gaussian A : var={var_A:.4f}, B={B_A:.1f}")
    print(f"Wide-tail B: var={var_B:.4f} ({var_drop_pct:.1f}% lower), B={B_B:.1f}")
    print(f"At n={n_ref}: Gauss A={r_g_A:.3f} vs B={r_g_B:.3f} | "
          f"EB A={r_eb_A:.3f} vs B={r_eb_B:.3f} ({r_eb_B/r_eb_A:.2f}x wider)")

    fig = plt.figure(figsize=(3.42, 4.00))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.15, 1.0], hspace=0.40)
    top_gs = outer[0].subgridspec(2, 1, height_ratios=[3.4, 1.0], hspace=0.30)
    ax1 = fig.add_subplot(top_gs[0])
    ax_bar = fig.add_subplot(top_gs[1], sharex=ax1)
    ax2 = fig.add_subplot(outer[1])

    y_floor = 2.0e-4
    y_ceil = 5.0

    # Evaluate strictly inside each distribution's open support and clip at y_floor
    # so log-scale plotting and fill_between produce zero warnings or artifacts.
    xA_raw = np.linspace(-L_A, L_A, 2400)
    yA_raw = pdf_A(xA_raw)
    mA = yA_raw >= y_floor
    xA = np.concatenate(([-L_A], xA_raw[mA], [L_A]))
    yA = np.concatenate(([y_floor], yA_raw[mA], [y_floor]))

    xB_raw = np.linspace(-L_B, L_B, 4000)
    yB_raw = pdf_B(xB_raw)
    mB = yB_raw >= y_floor
    xB = np.concatenate(([-L_B], xB_raw[mB], [L_B]))
    yB = np.concatenate(([y_floor], yB_raw[mB], [y_floor]))

    ax1.fill_between(xB, y_floor, yB, color=ORANGE, alpha=0.11, zorder=2)
    ax1.fill_between(xA, y_floor, yA, color=GREEN, alpha=0.18, zorder=3)
    ax1.plot(xB, yB, color=ORANGE, lw=1.25, ls="--", alpha=0.95, zorder=4,
             label=rf"Wide-range ($\sigma^2={var_B:.2f},\ B={B_B:.0f}$)")
    ax1.plot(xA, yA, color=GREEN, lw=1.35, ls="-", zorder=5,
             label=rf"Compact ($\sigma^2={var_A:.2f},\ B={B_A:.0f}$)")

    ax1.set_yscale("log")
    ax1.set_xlim(-4.8, 4.8)
    ax1.set_ylim(y_floor, y_ceil)
    ax1.set_xticks([-4, -2, 0, 2, 4])
    ax1.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1e0]))
    ax1.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylabel(r"Density $p(y)$", fontsize=8.0)
    ax1.set_title("(a) Smaller variance, wider support", fontsize=8.3,
                  fontweight="bold", color=DARK, loc="left", pad=29)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(labelsize=7.5)
    # Put Compact first in legend order, placed cleanly above Panel (a) with zero curve overlap
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles[::-1], labels[::-1], frameon=False,
               fontsize=7.3, loc="lower left",
               bbox_to_anchor=(0.0, 1.01), handlelength=2.2, borderpad=0.1,
               labelspacing=0.22)

    # Borderless shared-x strip directly beneath Panel (a) holding support-width bars and x-axis label
    ax_bar.set_ylim(0.0, 1.0)
    ax_bar.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_bar.spines[sp].set_visible(False)
    ax_bar.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)

    ybA = 0.78
    ax_bar.plot([-L_A, L_A], [ybA, ybA], color=GREEN, lw=1.5, ls="-", zorder=5)
    ax_bar.plot([-L_A, -L_A], [ybA - 0.11, ybA + 0.11], color=GREEN, lw=1.2, zorder=5)
    ax_bar.plot([L_A, L_A], [ybA - 0.11, ybA + 0.11], color=GREEN, lw=1.2, zorder=5)
    ax_bar.text(L_A + 0.18, ybA, rf"$B={B_A:.0f}$", ha="left", va="center",
                fontsize=7.4, color=GREEN, fontweight="bold")

    ybB = 0.36
    ax_bar.plot([-L_B, L_B], [ybB, ybB], color=ORANGE, lw=1.5, ls="--", zorder=5)
    ax_bar.plot([-L_B, -L_B], [ybB - 0.11, ybB + 0.11], color=ORANGE, lw=1.2, zorder=5)
    ax_bar.plot([L_B, L_B], [ybB - 0.11, ybB + 0.11], color=ORANGE, lw=1.2, zorder=5)
    ax_bar.text(0.0, ybB - 0.21, rf"Bounded support $[-B/2,\, +B/2]$ ($B={B_B:.0f}$)",
                ha="center", va="top", fontsize=7.2, color=ORANGE)
    ax_bar.set_xlabel(r"Single-shot fragment outcome $y$", fontsize=8.0, labelpad=12)

    bar_h = 0.29
    y_asym = 1.05
    y_eb = 0.15

    # Consistent visual language with panel (a) and grayscale-safe without hatching:
    # Compact = solid dark-teal bar; Wide-range = pale-orange tint with crisp dashed orange border.
    WIDE_FILL = "#FCE6D4"
    ax2.barh(y_asym + bar_h / 2 + 0.02, r_g_A, height=bar_h,
             facecolor=GREEN, edgecolor=GREEN, lw=1.0, alpha=0.88, zorder=3)
    ax2.barh(y_asym - bar_h / 2 - 0.02, r_g_B, height=bar_h,
             facecolor=WIDE_FILL, edgecolor=ORANGE, lw=1.35, ls="--", zorder=3)

    ax2.barh(y_eb + bar_h / 2 + 0.02, r_eb_A, height=bar_h,
             facecolor=GREEN, edgecolor=GREEN, lw=1.0, alpha=0.88, zorder=3)
    ax2.barh(y_eb - bar_h / 2 - 0.02, r_eb_B, height=bar_h,
             facecolor=WIDE_FILL, edgecolor=ORANGE, lw=1.35, ls="--", zorder=3)

    ax2.text(r_g_A + 0.010, y_asym + bar_h / 2 + 0.02, rf"$\pm {r_g_A:.2f}$",
             va="center", ha="left", fontsize=7.4, color=GREEN, fontweight="bold")
    ax2.text(r_g_B + 0.010, y_asym - bar_h / 2 - 0.02, rf"$\pm {r_g_B:.2f}$ (narrower)",
             va="center", ha="left", fontsize=7.4, color=ORANGE)

    ax2.text(r_eb_A + 0.010, y_eb + bar_h / 2 + 0.02, rf"$\pm {r_eb_A:.2f}$",
             va="center", ha="left", fontsize=7.4, color=GREEN, fontweight="bold")
    ax2.text(r_eb_B + 0.010, y_eb - bar_h / 2 - 0.02,
             rf"$\pm {r_eb_B:.2f}$ ({r_eb_B/r_eb_A:.1f}$\times$ wider)",
             va="center", ha="left", fontsize=7.4, color=ORANGE, fontweight="bold")

    ax2.set_yticks([y_eb, y_asym])
    ax2.set_yticklabels([r"Finite EB" + "\n" + r"($\sigma$ and $B$)",
                         r"Asymptotic" + "\n" + r"($\sigma$ only)"], fontsize=7.5)
    ax2.set_xlim(0.0, 0.66)
    ax2.set_ylim(-0.32, 1.52)
    ax2.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax2.set_xlabel(r"Confidence half-width $R$  ($n_{\mathrm{s}} = 1{,}000$ shots)", fontsize=7.9)
    ax2.set_title("(b) Resulting interval half-width", fontsize=8.2,
                  fontweight="bold", color=DARK, loc="left", pad=5)
    ax2.grid(True, axis="x", color="#E6EBEF", lw=0.65, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(labelsize=7.5)

    fig.subplots_adjust(left=0.225, right=0.975, top=0.94, bottom=0.105)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    if preview_png is not None:
        fig.savefig(preview_png, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    p1 = (args.preview_dir / "fig_toy_circuits_preview.png") if args.preview_dir else None
    p2 = (args.preview_dir / "fig_bernstein_intuition_preview.png") if args.preview_dir else None
    make_toy_circuits(FIG_DIR / "fig_toy_circuits.pdf", p1)
    make_bernstein_intuition(FIG_DIR / "fig_bernstein_intuition.pdf", p2)


if __name__ == "__main__":
    main()
