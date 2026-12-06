"""Generate the 5-figure publication suite for Paper 2.

Manuscript:
    Benjamin Edward Gray (2026),
    "Spectral Theory of the Primorial-Modulated Dilation Operator on
    Continuous-Discrete Fiber Spaces" (Version v7).

Outputs (saved to --out-dir as PNG and PDF by default):
    fig1_fiber_bundle_architecture
    fig2_primorial_scaling_invariants
    fig3_symmetry_and_kronecker_compression
    fig4_hybrid_spectrum_and_trace_moments
    fig5_inductive_limit_and_spectral_statistics
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from primorial_dilation import (
    build_T_herm,
    crt_fiber_injection,
    g2_sector_projector,
    hilbert_schmidt_resolvent_norm_sq,
    primorial,
    stage_diagnostics,
    trace_moment_expansion,
)

# Import Kronecker builder if present in operator.py; fallback matches Proposition 3.4 exactly.
try:
    from primorial_dilation.operator import build_principal_block_kronecker
except ImportError:

    def build_principal_block_kronecker(k: int) -> np.ndarray:
        _, primes = primorial(k)
        n = 1 << k
        t_mat = np.zeros((n, n), dtype=np.float64)
        rs, ps = [], []
        for p in primes:
            s = math.sqrt(p - 1.0)
            rs.append(np.array([[-1.0, s], [s, 1.0]], dtype=np.float64) / math.sqrt(p))
            ps.append(np.array([[p - 1.0, s], [s, 1.0]], dtype=np.float64) / p)
        for j in range(k):
            mat = np.array([[1.0]], dtype=np.float64)
            for i in range(k):
                mat = np.kron(mat, ps[i] if i == j else rs[i])
            t_mat += mat
        return t_mat


# Consistent academic color palette
NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#C84B31"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, formats: Sequence[str]) -> None:
    for fmt in formats:
        path = out_dir / f"{stem}.{fmt}"
        fig.savefig(path)
        print(f"Saved {path}")
    plt.close(fig)


def _spacing_ratio(eigenvalues: np.ndarray, tol: float = 1e-10) -> Tuple[float, int]:
    vals = np.sort(np.asarray(eigenvalues, dtype=np.float64))
    diffs = np.diff(vals)
    diffs = diffs[diffs > tol]
    if len(diffs) < 2:
        return float("nan"), 0
    ratios = np.minimum(diffs[:-1], diffs[1:]) / np.maximum(diffs[:-1], diffs[1:])
    return float(np.mean(ratios)), int(len(ratios))


# ---------------------------------------------------------------------------
# Figure 1: Logarithmic Coordinate Bridge & Hybrid Fiber Bundle Architecture
# ---------------------------------------------------------------------------
def make_figure_1(out_dir: Path, formats: Sequence[str]) -> None:
    fig = plt.figure(figsize=(11.5, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)

    # Panel (a): Logarithmic coordinate bridge schematic
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 8)
    ax0.axis("off")
    ax0.set_title(r"(a) Logarithmic Coordinate Bridge", fontweight="bold", pad=8)

    # Multiplicative interval [1, N_k]
    ax0.plot([1.4, 8.6], [6.4, 6.4], color=NAVY, lw=2.6)
    ax0.plot([1.4, 1.4], [6.1, 6.7], color=NAVY, lw=2.2)
    ax0.plot([8.6, 8.6], [6.1, 6.7], color=NAVY, lw=2.2)
    ax0.text(5.0, 7.05, r"Multiplicative interval $[1, N_k]$", ha="center", fontsize=10.5, color=NAVY)
    ax0.text(1.4, 5.65, r"$1$", ha="center", fontsize=10.5)
    ax0.text(8.6, 5.65, r"$N_k = p_k\#$", ha="center", fontsize=10.5)

    # Curved mapping arrow y = ln(x)
    arrow = patches.FancyArrowPatch(
        (5.0, 6.0),
        (5.0, 3.85),
        connectionstyle="arc3,rad=0.18",
        arrowstyle="-|>,head_length=8,head_width=5",
        linestyle="--",
        color=SLATE,
        lw=1.8,
    )
    ax0.add_patch(arrow)
    ax0.text(
        5.75,
        4.95,
        r"$y = \ln(x)$" + "\n" + r"$U: L^2([1,N_k]) \to L^2(\mathbb{T}_{L_k})$",
        ha="left",
        va="center",
        fontsize=9.8,
        color="#1E293B",
    )

    # Base torus T_{L_k}
    torus = patches.Ellipse((5.0, 2.55), width=5.6, height=1.85, fill=False, edgecolor=TEAL, lw=2.6)
    ax0.add_patch(torus)
    ax0.annotate(
        "",
        xy=(5.55, 1.63),
        xytext=(4.45, 1.63),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=TEAL, lw=2.2),
    )
    ax0.text(5.0, 2.55, r"$D_{0,k} = -i\,\frac{d}{dy}$", ha="center", va="center", fontsize=12, color=NAVY)
    ax0.text(8.15, 2.55, r"$\mathbb{T}_{L_k}$", ha="left", va="center", fontsize=12, color=TEAL)
    ax0.text(
        5.0,
        0.65,
        r"Base torus perimeter $L_k = \ln(N_k)$"
        + "\n"
        + r"$\mathcal{H}_k = L^2(\mathbb{T}_{L_k}) \otimes \mathbb{C}^{N_k}$",
        ha="center",
        va="center",
        fontsize=10.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )

    # Panel (b): Exact arithmetic phase matrix T_3^Herm (30x30) + operator coupling
    ax1 = fig.add_subplot(gs[0, 1])
    t3, _, _ = build_T_herm(3)
    vmax = float(np.max(np.abs(t3)))
    im = ax1.imshow(t3, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper", aspect="equal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(r"Matrix entry $(T_3^{\mathrm{Herm}})_{a,b}$", fontsize=9.5)
    ax1.set_title(
        r"(b) Discrete Fiber Matrix $T_3^{\mathrm{Herm}}$ on $\mathbb{Z}_{30}$"
        + "\n"
        + r"$D_k = D_{0,k} \otimes I + \varepsilon_0 I \otimes T_k^{\mathrm{Herm}}$",
        fontweight="bold",
        pad=8,
    )
    ax1.set_xlabel(r"Residue index $b \in \mathbb{Z}_{30}$")
    ax1.set_ylabel(r"Residue index $a \in \mathbb{Z}_{30}$")
    ax1.set_xticks([0, 5, 10, 15, 20, 25, 29])
    ax1.set_yticks([0, 5, 10, 15, 20, 25, 29])

    save_figure(fig, out_dir, "fig1_fiber_bundle_architecture", formats)


# ---------------------------------------------------------------------------
# Figure 2: Primorial Scaling, Coprime Sieve Nullity & Spectral Invariants
# ---------------------------------------------------------------------------
def make_figure_2(out_dir: Path, formats: Sequence[str]) -> None:
    ks = list(range(1, 6))
    diags = [stage_diagnostics(k) for k in ks]

    nks = [int(d["Nk"]) for d in diags]
    ranks = [int(d["exact_rank"]) for d in diags]
    nullities = [int(d["exact_nullity"]) for d in diags]
    radii = [float(d["spectral_radius"]) for d in diags]
    lks = [float(d["Lk"]) for d in diags]
    traces = [int(d["exact_trace"]) for d in diags]
    x = np.arange(len(ks))
    xlabels = [f"$k={k}$\n$(N_{k}={n})$" for k, n in zip(ks, nks)]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Active Rank vs. Coprime Sieve Nullity (log scale)
    width = 0.36
    b1 = ax0.bar(x - width / 2, ranks, width=width, color=NAVY, label=r"Active rank $\mathrm{rank}(T_k^{\mathrm{Herm}})$")
    b2 = ax0.bar(
        x + width / 2,
        nullities,
        width=width,
        color=TEAL,
        alpha=0.85,
        label=r"Sieve nullity $\dim\ker(T_k^{\mathrm{Herm}})$",
    )
    ax0.plot(x, nks, color=SLATE, marker="o", lw=1.4, ls="--", label=r"Total fiber dimension $N_k$")
    ax0.set_yscale("log")
    ax0.set_ylim(0.7, 6000)
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels)
    ax0.set_ylabel("Dimension / Rank (log scale)")
    ax0.set_title("(a) Active Rank & Coprime Sieve Nullity (Theorem 3.1)", fontweight="bold")
    ax0.grid(True, axis="y", which="major")
    ax0.legend(loc="upper left", frameon=True)

    for rect, val in zip(b1, ranks):
        ax0.text(
            rect.get_x() + rect.get_width() / 2,
            val * 1.15,
            str(val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=NAVY,
        )
    for rect, val in zip(b2, nullities):
        ax0.text(
            rect.get_x() + rect.get_width() / 2,
            val * 1.15,
            str(val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEAL,
        )

    ax0.text(
        0.04,
        0.52,
        r"$\dim\ker(T_k^{\mathrm{Herm}}) = \frac{N_k + \varphi(N_k)}{2} - 1\;(k \geq 2)$",
        transform=ax0.transAxes,
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )

    # Panel (b): Spectral radius vs. upper bound k and perimeter L_k, with binary trace
    ax1.plot(x, radii, color=CORAL, marker="o", lw=2.2, markersize=6.5, label=r"Spectral radius $\|T_k^{\mathrm{Herm}}\|_2$")
    ax1.plot(x, ks, color=NAVY, ls="--", lw=1.7, label=r"Exact upper bound $k$ (Prop. 3.8)")
    ax1.plot(x, lks, color=TEAL, ls=":", marker="s", lw=1.8, markersize=5, label=r"Torus perimeter $L_k = \ln(N_k)$")

    for xi, rad, lk, tr in zip(x, radii, lks, traces):
        ax1.annotate(
            f"{rad:.2f}\n(Tr={tr})",
            xy=(xi, rad),
            xytext=(0, -26 if xi < 4 else -28),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color=CORAL,
            fontweight="bold",
        )
        ax1.annotate(
            f"{lk:.2f}",
            xy=(xi, lk),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            color=TEAL,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylim(0, 9.0)
    ax1.set_ylabel("Spectral Value / Torus Length")
    ax1.set_title("(b) Spectral Bounds & Binary Gauss-Sum Trace (Thm. 3.5)", fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig2_primorial_scaling_invariants", formats)


# ---------------------------------------------------------------------------
# Figure 3: G_2(N_k) Block Decomposition & k-Qubit Kronecker Compression
# ---------------------------------------------------------------------------
def make_figure_3(out_dir: Path, formats: Sequence[str], max_k: int) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Exact block-diagonalization of T_3^Herm (N_3 = 30) in G_2(30) character basis
    k_block = 3
    t3, _, _ = build_T_herm(k_block)
    # Order sectors: active (prod = +1) first, then kernel-only (prod = -1)
    sign_tuples = [(1, 1), (-1, -1), (1, -1), (-1, 1)]
    basis_cols = []
    sector_sizes = []
    for signs in sign_tuples:
        proj = g2_sector_projector(k_block, signs)
        w, v = np.linalg.eigh(proj)
        q = v[:, w > 0.5]
        basis_cols.append(q)
        sector_sizes.append(q.shape[1])

    q_full = np.hstack(basis_cols)
    t_block = q_full.T @ t3 @ q_full

    im = ax0.imshow(np.abs(t_block), cmap="Blues", origin="upper", aspect="equal")
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label(r"$|(Q^T T_3^{\mathrm{Herm}} Q)_{i,j}|$", fontsize=9.5)

    # Draw exact block boundaries
    cursor = 0
    labels = [r"$(+,+)$", r"$(-,-)$", r"$(+,-)$", r"$(-,+)$"]
    for sz, lbl in zip(sector_sizes, labels):
        rect = patches.Rectangle(
            (cursor - 0.5, cursor - 0.5),
            sz,
            sz,
            fill=False,
            edgecolor=CORAL if lbl in (r"$(+,+)$", r"$(-,-)$") else SLATE,
            lw=1.6,
            ls="-" if lbl in (r"$(+,+)$", r"$(-,-)$") else "--",
        )
        ax0.add_patch(rect)
        ax0.text(
            cursor + sz / 2 - 0.5,
            cursor + sz / 2 - 0.5,
            lbl,
            ha="center",
            va="center",
            fontsize=8.2,
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
        )
        cursor += sz

    ax0.set_title(r"(a) Exact $G_2(30)$ Parity-Block Reduction of $T_3^{\mathrm{Herm}}$", fontweight="bold")
    ax0.set_xlabel(r"$G_2(30)$ character-ordered basis index")
    ax0.set_ylabel(r"$G_2(30)$ character-ordered basis index")

    # Panel (b): Exponential compression N_k vs 2^k on V_{chi_0} across k = 1..max_k
    ks = np.arange(1, max_k + 1)
    nks = np.array([float(primorial(int(k))[0]) for k in ks])
    dims_chi0 = np.array([float(1 << int(k)) for k in ks])

    ax1.semilogy(ks, nks, color=NAVY, marker="o", lw=2.2, label=r"Full fiber dimension $N_k = p_k\#$")
    ax1.semilogy(ks, dims_chi0, color=TEAL, marker="s", lw=2.2, label=r"Principal block $\dim V_{\chi_0} = 2^k$ (Prop. 3.4)")
    ax1.fill_between(ks, dims_chi0, nks, color=TEAL, alpha=0.10, label="Kronecker compression factor")

    if max_k >= 12:
        ax1.annotate(
            f"$N_{{12}} \\approx {nks[-1]:.2e}$",
            xy=(12, nks[-1]),
            xytext=(8.0, nks[-1] * 0.12),
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
            fontsize=9,
            color=NAVY,
        )
        ax1.annotate(
            f"$2^{{12}} = {int(dims_chi0[-1])}$",
            xy=(12, dims_chi0[-1]),
            xytext=(8.6, dims_chi0[-1] * 25.0),
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
            fontsize=9,
            color=TEAL,
        )

    ax1.set_xticks(ks)
    ax1.set_xlabel(r"Primorial stage $k$")
    ax1.set_ylabel("Hilbert-space dimension (log scale)")
    ax1.set_title(r"(b) $k$-Qubit Kronecker Compression on $V_{\chi_0}$", fontweight="bold")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig3_symmetry_and_kronecker_compression", formats)


# ---------------------------------------------------------------------------
# Figure 4: Hybrid Spectrum lambda_{m,a}(eps_0), Resolvent & Trace Expansion
# ---------------------------------------------------------------------------
def make_figure_4(out_dir: Path, formats: Sequence[str]) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Exact hybrid dispersion lines lambda_{m,a}(eps_0) = 2*pi*m/L_k + eps_0*mu_a at k=2
    k_disp = 2
    t2, n2, _ = build_T_herm(k_disp)
    l2 = math.log(n2)
    mu2 = np.linalg.eigvalsh(t2)
    active_mu2 = mu2[np.abs(mu2) > 1e-10]
    eps_grid = np.linspace(0.0, 1.0, 200)

    for m in range(-2, 3):
        base = 2.0 * np.pi * m / l2
        # Kernel band (slope 0)
        ax0.plot(
            eps_grid,
            np.full_like(eps_grid, base),
            color=SLATE,
            ls="--",
            lw=1.1,
            alpha=0.8,
            label=r"Kernel modes ($\mu_a = 0$)" if m == 0 else None,
        )
        # Active fiber bands
        for idx_mu, mu_val in enumerate(active_mu2):
            color = CORAL if mu_val > 0 else NAVY
            lbl = None
            if m == 0 and idx_mu == 0:
                lbl = r"Active modes ($\mu_a < 0$)"
            elif m == 0 and idx_mu == len(active_mu2) - 1:
                lbl = r"Active modes ($\mu_a > 0$)"
            ax0.plot(eps_grid, base + eps_grid * mu_val, color=color, lw=1.6, label=lbl)

    ax0.set_xlim(0.0, 1.0)
    ax0.set_xlabel(r"Coupling parameter $\varepsilon_0$")
    ax0.set_ylabel(r"Hybrid eigenvalues $\lambda_{m,a}(\varepsilon_0)$")
    ax0.set_title(
        r"(a) Hybrid Spectrum $\lambda_{m,a}(\varepsilon_0) = \frac{2\pi m}{L_2} + \varepsilon_0 \mu_a$ ($k=2$)",
        fontweight="bold",
    )
    ax0.grid(True)
    ax0.legend(loc="upper left", frameon=True)

    # Panel (b): Exact O(eps_0^3) trace-expansion residual (Section V) + HS resolvent inset (Thm 4.2)
    t_val = 1.3
    eps_vals = np.logspace(-3, -0.7, 25)
    for k_tr, col, mk in [(2, NAVY, "o"), (3, TEAL, "s"), (4, CORAL, "^")]:
        tk, _, _ = build_T_herm(k_tr)
        mu_k = np.linalg.eigvalsh(tk)
        errs = []
        for eps in eps_vals:
            exact_tr = complex(np.sum(np.exp(-1j * t_val * eps * mu_k)))
            approx_tr = trace_moment_expansion(k_tr, t_val, float(eps))
            errs.append(abs(exact_tr - approx_tr))
        ax1.loglog(eps_vals, errs, color=col, marker=mk, markersize=4.5, lw=1.7, label=f"Stage $k={k_tr}$ residual")

    # Reference cubic slope O(eps_0^3)
    ref_y = 6.0 * (eps_vals**3)
    ax1.loglog(eps_vals, ref_y, color=SLATE, ls="--", lw=1.5, label=r"Reference slope $O(\varepsilon_0^3)$")
    ax1.set_xlabel(r"Coupling parameter $\varepsilon_0$")
    ax1.set_ylabel(r"$|\mathrm{Tr}(e^{-it\varepsilon_0 T_k^{\mathrm{Herm}}}) - \mathrm{Exp}_2(\varepsilon_0)|$")
    ax1.set_title(r"(b) Small-Coupling Trace Residual & HS Resolvent", fontweight="bold")
    ax1.grid(True, which="major")
    ax1.legend(loc="lower right", frameon=True)

    # Inset: Hilbert-Schmidt resolvent squared norm convergence vs m_max at k=3
    inset = ax1.inset_axes([0.11, 0.56, 0.42, 0.36])
    m_cutoffs = [10, 25, 50, 100, 250, 500, 1000]
    z_pt = 0.4 + 1.2j
    hs_vals = [hilbert_schmidt_resolvent_norm_sq(3, z_pt, epsilon0=0.35, m_max=m) for m in m_cutoffs]
    inset.semilogx(m_cutoffs, hs_vals, color=NAVY, marker="o", markersize=3.5, lw=1.5)
    inset.set_title(r"$\|R_z(D_3)\|_{\mathcal{S}_2}^2$ vs. $m_{\max}$", fontsize=8.2, pad=3)
    inset.tick_params(labelsize=7.5)
    inset.grid(True, lw=0.4)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig4_hybrid_spectrum_and_trace_moments", formats)


# ---------------------------------------------------------------------------
# Figure 5: Inductive Limit Non-Inheritance & V_{chi_0} Level-Spacing Ratios
# ---------------------------------------------------------------------------
def make_figure_5(out_dir: Path, formats: Sequence[str], max_k: int) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Proposition 6.1 non-inheritance residual ||T_{k+1} V_fiber(v_k) - rho V_fiber(v_k)||_2
    transitions = [(1, 2), (2, 3), (3, 4), (4, 5)]
    residuals = []
    for k_from, k_to in transitions:
        t_from, _, _ = build_T_herm(k_from)
        w_from, v_from = np.linalg.eigh(t_from)
        top_vec = v_from[:, int(np.argmax(np.abs(w_from)))]
        uplifted = crt_fiber_injection(k_from, top_vec)

        t_to, _, _ = build_T_herm(k_to)
        img = t_to @ uplifted
        rayleigh = float(np.dot(uplifted, img))
        res = float(np.linalg.norm(img - rayleigh * uplifted))
        residuals.append(res)

    x_tr = np.arange(len(transitions))
    bars = ax0.bar(x_tr, residuals, width=0.52, color=NAVY, alpha=0.9)
    for bar, val in zip(bars, residuals):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.03,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=NAVY,
        )

    ax0.set_xticks(x_tr)
    ax0.set_xticklabels([f"$k={a} \\to {b}$" for a, b in transitions])
    ax0.set_ylim(0, max(residuals) * 1.32)
    ax0.set_ylabel(r"Eigenstate residual $\|T_{k+1}^{\mathrm{Herm}} V_{\mathrm{fiber}} v_k - \rho V_{\mathrm{fiber}} v_k\|_2$")
    ax0.set_title(r"(a) Failure of Naive Spectral Inheritance (Prop. 6.1)", fontweight="bold")
    ax0.grid(True, axis="y")

    # Annotate exact k=1 -> k=2 obstruction
    t2, _, _ = build_T_herm(2)
    mu2_vals = np.linalg.eigvalsh(t2)
    mu2_act = np.sort(mu2_vals[np.abs(mu2_vals) > 1e-10])
    ax0.text(
        0.04,
        0.79,
        r"$k=1:\;\sigma^*(T_1^{\mathrm{Herm}}) = \{+1.0000\}$"
        + "\n"
        + rf"$k=2:\;\sigma^*(T_2^{{\mathrm{{Herm}}}}) = \{{{mu2_act[0]:.4f},\,{mu2_act[1]:.4f},\,+{mu2_act[2]:.4f}\}}$"
        + "\n"
        + r"$\Rightarrow 1 \notin \sigma^*(T_2^{\mathrm{Herm}})$",
        transform=ax0.transAxes,
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT_BG, edgecolor="#CBD5E1"),
    )

    # Panel (b): Consecutive level-spacing ratios <r> on V_{chi_0} (Table 2, k = 3..max_k)
    ks_stat = list(range(3, max_k + 1))
    r_all_list = []
    r_bulk_list = []
    for k in ks_stat:
        mat = build_principal_block_kronecker(k)
        mu = np.linalg.eigvalsh(mat)
        active = mu[np.abs(mu) > 1e-10]
        r_all, _ = _spacing_ratio(active)
        n_act = len(active)
        lo, hi = int(0.2 * n_act), int(0.8 * n_act)
        r_bulk, _ = _spacing_ratio(active[lo:hi])
        r_all_list.append(r_all)
        r_bulk_list.append(r_bulk)

    ax1.plot(
        ks_stat,
        r_all_list,
        color=TEAL,
        marker="o",
        lw=2.1,
        markersize=6,
        label=r"$\langle r \rangle_{\mathrm{all}}$ (active $V_{\chi_0}$)",
    )
    ax1.plot(
        ks_stat,
        r_bulk_list,
        color=NAVY,
        marker="s",
        lw=1.9,
        markersize=5.5,
        ls="-.",
        label=r"$\langle r \rangle_{\mathrm{bulk}}$ (central 60%)",
    )
    ax1.axhline(0.5307, color=CORAL, ls="--", lw=1.5, label=r"GOE benchmark ($0.5307$)")
    ax1.axhline(0.3863, color=SLATE, ls=":", lw=1.6, label=r"Poisson benchmark ($0.3863$)")

    ax1.set_xticks(ks_stat)
    ax1.set_ylim(0.0, 0.62)
    ax1.set_xlabel(r"Primorial stage $k$ ($\dim V_{\chi_0} = 2^k$)")
    ax1.set_ylabel(r"Mean consecutive spacing ratio $\langle r \rangle$")
    ax1.set_title(r"(b) Spectral Statistics on $V_{\chi_0}$ (Table 2)", fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig5_inductive_limit_and_spectral_statistics", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 5-figure suite for Paper 2.")
    parser.add_argument("--out-dir", type=Path, default=Path("figures"), help="Output directory for figures.")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        choices=["png", "pdf", "svg"],
        help="File formats to export.",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=12,
        help="Maximum stage k for Kronecker V_{chi_0} figures (default: 12, matching Table 2).",
    )
    args = parser.parse_args()

    if args.max_k < 5 or args.max_k > 12:
        raise ValueError("--max-k must be between 5 and 12.")

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_figure_1(args.out_dir, args.formats)
    make_figure_2(args.out_dir, args.formats)
    make_figure_3(args.out_dir, args.formats, args.max_k)
    make_figure_4(args.out_dir, args.formats)
    make_figure_5(args.out_dir, args.formats, args.max_k)


if __name__ == "__main__":
    main()
