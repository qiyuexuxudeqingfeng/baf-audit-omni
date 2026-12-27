"""Render publication-grade Figure 0: BAF-Audit + NucDAB-BBDM Unified Framework Schematic (600 DPI PNG + Vector PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "v2_新评价模型" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})


def box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#334155", title_c="#0f172a", lw=1.3, radius=0.015, fs_t=8.6, fs_b=7.3):
    p = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs_b, color="#334155", linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color=title_c, linespacing=1.25, zorder=4)


def arrow(ax, x0, y0, x1, y1, color="#475569", lw=1.35, ls="-", rad=0.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=color, lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"),
        zorder=5,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(14.2, 6.4))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Title banner
    ax.text(0.50, 0.965, "BAF-Audit & BAF-Omni: Stain-Agnostic Reference-Free Auditing & Cross-Modal Manifold Diagnostics",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0f172a")
    ax.text(0.50, 0.925, "Strictly Leak-Free Multi-Center Protocol (12 Cohorts · 9 Stain/Modality Regimes · 12 Generators [GAN / PatchNCE / 2024–25 Diffusion] · 3 Frozen FMs · 0 Test GT)",
            ha="center", va="center", fontsize=8.1, color="#475569")

    # Background stage zones
    zones = [
        (0.012, 0.14, 0.215, 0.74, "#eff6ff", "#bfdbfe", "1. Input & Generators"),
        (0.245, 0.14, 0.315, 0.74, "#f0fdf4", "#bbf7d0", "2. Four Orthogonal Reference-Free Streams"),
        (0.578, 0.14, 0.220, 0.74, "#fefce8", "#fde68a", "3. BAF Tri-Decomposition"),
        (0.816, 0.14, 0.172, 0.74, "#fdf2f8", "#fbcfe8", "4. Clinical Triage Output"),
    ]
    for x, y, w, h, fc, ec, lbl in zones:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.015",
                                            facecolor=fc, edgecolor=ec, lw=1.2, alpha=0.55, zorder=1))
        ax.text(x + w / 2, y + h - 0.025, lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e293b", zorder=2)

    # Stage 1: Input & Generators
    box(ax, 0.028, 0.67, 0.183, 0.14, "Input H&E Patch y (Slide s)",
        "WSI-grouped OOF & External\nZero-Shot (549→256 FOV match)\nMIST leakage audit: 98–100%",
        fc="white", ec="#2563eb", title_c="#1d4ed8")

    box(ax, 0.028, 0.42, 0.183, 0.19, "12 Virtual-Stain Generators",
        "• ResUNet & PyPix2Pix (CVPRW'22)\n• ASP/CUT & PSPStain (MICCAI'24)\n• HistDiST (2025 SD1.5+Phikon LDM)\n• SPI (AAAI'25) & NucDAB-v4 Diff",
        fc="white", ec="#0284c7", title_c="#0369a1", fs_t=8.3, fs_b=6.8)

    box(ax, 0.028, 0.17, 0.183, 0.19, "NucDAB-v4 & Multi-Stain",
        "x0-Res Bridge (S=1 vs S=20)\n+ PatchNCE + ROI DAB Priors\n+ Unsupervised OD/Color-SVD\n(DAB / Giemsa / MAS / PASM / IF)",
        fc="#e0f2fe", ec="#0284c7", title_c="#0369a1", fs_t=8.3, fs_b=6.8)

    arrow(ax, 0.120, 0.67, 0.120, 0.615, color="#2563eb")
    arrow(ax, 0.120, 0.36, 0.120, 0.42, color="#0284c7", ls="--")

    # Stage 2: Four Orthogonal Reference-Free Evidence Streams
    box(ax, 0.264, 0.68, 0.277, 0.14, "Stream A: 3 Frozen Pathology FMs",
        "Phikon-v1 (ViT-B) · Phikon-v2 (ViT-L) · Midnight-12k (1.1B)\nNon-circular Cross-FM drift: FM_auditor ≠ FM_target\n+ Top-16 source-fit PCA(e_vIHC − e_H&E)",
        fc="white", ec="#16a34a", title_c="#15803d", fs_t=8.3, fs_b=6.9)

    box(ax, 0.264, 0.51, 0.277, 0.13, "Stream B: Decoupled Reverse Cycle G_rev",
        "Trained ONLY on real IHC → H&E (0 generator exposure)\nDual reconstructors (ResUNet + PatchNCE): L1, p90, SSIM",
        fc="white", ec="#16a34a", title_c="#15803d", fs_t=8.3, fs_b=6.9)

    box(ax, 0.264, 0.34, 0.277, 0.13, "Stream C: Diffusion Epistemic Uncertainty",
        "H&E-only BBDM K=4 draws → pix_std, dab_std, dab_cv\nTransfers across generators on false-neg under-stain",
        fc="white", ec="#16a34a", title_c="#15803d", fs_t=8.3, fs_b=6.9)

    box(ax, 0.264, 0.17, 0.277, 0.13, "Stream D: Pure-H&E Expectation (μ_HE, σ_HE)",
        "Heteroscedastic β-NLL on frozen 3-FM H&E embeddings\nIntrinsic biological ambiguity floor σ_HE & residual z_BAF",
        fc="#dcfce7", ec="#15803d", title_c="#166534", fs_t=8.3, fs_b=6.9)

    # Arrows Stage 1 -> Stage 2 (cleanly padded outside box borders; gutter bus at x=0.236 for H&E->Stream D)
    arrow(ax, 0.220, 0.75, 0.255, 0.75, color="#2563eb")
    arrow(ax, 0.220, 0.55, 0.255, 0.71, color="#0284c7")
    arrow(ax, 0.220, 0.52, 0.255, 0.575, color="#0284c7")
    arrow(ax, 0.220, 0.26, 0.255, 0.405, color="#0284c7")
    # Clean orthogonal gutter line from Input H&E -> Stream D (never crosses any box!)
    ax.plot([0.220, 0.236, 0.236], [0.715, 0.715, 0.235], color="#15803d", lw=1.35, ls="--", zorder=5)
    arrow(ax, 0.236, 0.235, 0.255, 0.235, color="#15803d", ls="--")

    # Stage 3: BAF Tri-Decomposition
    box(ax, 0.596, 0.65, 0.184, 0.17, "Head A: Domain Bias b(s)",
        "Shrinkage-Mahalanobis OOD\nSlide Shift Gate (5-fold OOF)\n+ Within-Slide De-Meaning\n(External OOD AUROC = 1.00)",
        fc="white", ec="#d97706", title_c="#b45309", fs_t=8.4, fs_b=7.1)

    box(ax, 0.596, 0.42, 0.184, 0.18, "Ambiguity Gate a(x)",
        "Biological Abstention via σ_HE\nSeparates H&E information\nlimits from fixable errors\n(Consensus Red@20 up to 9%)",
        fc="#fef3c7", ec="#d97706", title_c="#b45309", fs_t=8.4, fs_b=7.1)

    box(ax, 0.596, 0.17, 0.184, 0.21, "Head B & BAF-Omni: m(x)",
        "Within-WSI De-Meaned Ranking\n• Closed-Form BAF-Omni-Sem\n• 0-Param BAF-Omni-ZeroTrain\n• Haralick + 14×14 PatchFM",
        fc="white", ec="#d97706", title_c="#b45309", fs_t=8.3, fs_b=7.0)

    # Arrows Stage 2 -> Stage 3 (cleanly outside borders: x=0.550 -> 0.587)
    arrow(ax, 0.550, 0.75, 0.587, 0.735, color="#15803d")
    arrow(ax, 0.550, 0.71, 0.587, 0.325, color="#15803d")
    arrow(ax, 0.550, 0.575, 0.587, 0.295, color="#15803d")
    arrow(ax, 0.550, 0.405, 0.587, 0.265, color="#15803d")
    arrow(ax, 0.550, 0.250, 0.587, 0.505, color="#15803d")
    arrow(ax, 0.550, 0.220, 0.587, 0.220, color="#15803d")

    # Stage 4: Clinical Triage Outputs & Verification
    box(ax, 0.832, 0.65, 0.140, 0.17, "Slide-Level Alert",
        "Flag OOD scanner &\nmanifold shift before\ndiagnostic inference",
        fc="white", ec="#db2777", title_c="#be185d", fs_t=8.4, fs_b=7.1)

    box(ax, 0.832, 0.42, 0.140, 0.18, "Wet-Lab Deferral",
        "Abstain on high-σ_HE\nambiguous H&E foci\n(even for future models)",
        fc="white", ec="#db2777", title_c="#be185d", fs_t=8.4, fs_b=7.1)

    box(ax, 0.832, 0.17, 0.140, 0.21, "Top-20% Triage",
        "Risk–Coverage AURC\nRecall@20% review\n4,000x WSI Bootstrap\n+ BH-FDR q-values",
        fc="#fce7f3", ec="#db2777", title_c="#be185d", fs_t=8.4, fs_b=7.1)

    arrow(ax, 0.789, 0.735, 0.823, 0.735, color="#b45309")
    arrow(ax, 0.789, 0.510, 0.823, 0.510, color="#b45309")
    arrow(ax, 0.789, 0.275, 0.823, 0.275, color="#b45309")

    # Bottom equation ribbon
    ax.add_patch(patches.FancyBboxPatch((0.012, 0.025), 0.976, 0.085, boxstyle="round,pad=0.004,rounding_size=0.012",
                                        facecolor="#0f172a", edgecolor="#0f172a", zorder=2))
    ax.text(
        0.50, 0.068,
        r"Core Error Identity:   $e(x) \;=\; b_{\mathrm{domain}}(s) \;+\; a_{\mathrm{aleatoric}}(x) \;+\; m_{\mathrm{failure}}(x)$"
        r"       |       Future-Proof Biological Residual:   $z_{\mathrm{BAF}}(x) \;=\; [(\hat{\mu}_{\mathrm{HE}}-\bar{\mu}_s) - (\mathrm{vDAB}-\overline{\mathrm{vDAB}}_s)] \,/\, (\hat{\sigma}_{\mathrm{HE}}+\epsilon)$",
        ha="center", va="center", fontsize=8.6, color="white", fontweight="bold", zorder=3,
    )

    fig.savefig(FIG / "fig0_baf_architecture.png", dpi=600)
    fig.savefig(FIG / "fig0_baf_architecture.pdf")
    plt.close(fig)
    print(f"Saved: {FIG / 'fig0_baf_architecture.png'} & .pdf")


if __name__ == "__main__":
    main()
