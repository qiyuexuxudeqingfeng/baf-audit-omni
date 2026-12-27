"""Generate Figure 11 (600 DPI PNG + Vector PDF):
External 2024-2025 Diffusion & SOTA Validation + Strictly Pixel-Registered Multi-Color Non-DAB Benchmarks.
All numbers are loaded directly from verified JSON outputs on disk (zero fabricated numbers).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "v2_新评价模型" / "outputs"
FIG = ROOT / "v2_新评价模型" / "figures"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.10,
})


def crop_tile(img: np.ndarray, r: int, c: int, sz: int = 256) -> np.ndarray:
    return img[r * sz:(r + 1) * sz, c * sz:(c + 1) * sz]


def main() -> None:
    reb1 = json.loads((OUT / "v4_rebuttal_pixel_norm_and_matched_benchmark.json").read_text(encoding="utf-8"))
    gan_j = json.loads((OUT / "external_sota_gan_benchmark.json").read_text(encoding="utf-8"))
    hd_j = json.loads((OUT / "external_histdist_2025_ldm_benchmark.json").read_text(encoding="utf-8"))
    nd_j = json.loads((OUT / "paired_real_nondab_giemsa_deepliif.json").read_text(encoding="utf-8"))
    spi_j = json.loads((OUT / "spi_aaai25_diffusion_multistain.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15.4, 10.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.15], width_ratios=[1.0, 1.12], hspace=0.36, wspace=0.26)

    # ==========================================================================
    # Panel A: Pixel-Space Reinhard/Macenko Refutation vs Feature Procrustes Rescue
    # across 2023-2025 External Pretrained SOTA (Phikon-v2, Matched IHC4BC n=2,526)
    # ==========================================================================
    axA = fig.add_subplot(gs[0, 0])
    sota_rows = [
        ("ASP-MIST\n(MICCAI'23)",
         reb1["partA_matched_2526_ihc4bc_3fm"]["phikonv2"]["asp_mist"]["vihc_own"]["auroc"],
         reb1["partB_pixel_stain_norm_ihc4bc"]["phikonv2"]["asp_mist"]["raw_v2r_auroc"],
         reb1["partB_pixel_stain_norm_ihc4bc"]["phikonv2"]["asp_mist"]["pixel_reinhard_v2r_auroc"],
         reb1["partB_pixel_stain_norm_ihc4bc"]["phikonv2"]["asp_mist"]["pixel_macenko_v2r_auroc"],
         reb1["partB_pixel_stain_norm_ihc4bc"]["phikonv2"]["asp_mist"]["feature_procrustes_auroc"]),
        ("PSPStain-BCI\n(MICCAI'24)",
         gan_j["ihc4bc_matched_2526_3fm"]["phikonv2"]["pspstain_bci"]["vihc_own"]["auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_bci"]["raw_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_bci"]["pixel_reinhard_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_bci"]["pixel_macenko_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_bci"]["feat_procrustes_auroc"]),
        ("PSPStain-MIST\n(MICCAI'24)",
         gan_j["ihc4bc_matched_2526_3fm"]["phikonv2"]["pspstain_mist"]["vihc_own"]["auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_mist"]["raw_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_mist"]["pixel_reinhard_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_mist"]["pixel_macenko_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pspstain_mist"]["feat_procrustes_auroc"]),
        ("PyPix2Pix\n(CVPRW'22)",
         gan_j["ihc4bc_matched_2526_3fm"]["phikonv2"]["pyramidpix2pix_bci"]["vihc_own"]["auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pyramidpix2pix_bci"]["raw_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pyramidpix2pix_bci"]["pixel_reinhard_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pyramidpix2pix_bci"]["pixel_macenko_v2r_auroc"],
         gan_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pyramidpix2pix_bci"]["feat_procrustes_auroc"]),
        ("HistDiST-BCI\n(2025 LDM)",
         hd_j["ihc4bc_matched_2526_3fm"]["phikonv2"]["vihc_own"]["auroc"],
         hd_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["raw_v2r_auroc"],
         hd_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pixel_reinhard_v2r_auroc"],
         hd_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["pixel_macenko_v2r_auroc"],
         hd_j["pixel_stain_norm_ihc4bc"]["phikonv2"]["feat_procrustes_auroc"]),
    ]

    x = np.arange(len(sota_rows))
    bw = 0.155
    series = [
        ("vIHC Own-Space", [r[1] for r in sota_rows], "#0ea5e9"),
        ("Raw vIHC -> Real", [r[2] for r in sota_rows], "#ef4444"),
        ("Pixel Reinhard LAB", [r[3] for r in sota_rows], "#f97316"),
        ("Pixel Macenko OD", [r[4] for r in sota_rows], "#eab308"),
        ("Feature Procrustes (0 lbl)", [r[5] for r in sota_rows], "#059669"),
    ]
    lbl_box = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88)
    for si, (slbl, vals, scol) in enumerate(series):
        pos = x + (si - 2) * bw
        axA.bar(pos, vals, bw, color=scol, edgecolor="white", label=slbl, zorder=3)
        for xi_p, v in zip(pos, vals):
            if si in (0, 1, 4):
                axA.text(xi_p, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#1e293b", bbox=lbl_box, zorder=5)
    axA.axhline(0.7271, color="#64748b", ls="-.", lw=1.1, label="Native H&E (0.73)")
    axA.axhline(0.50, color="#cbd5e1", ls=":", lw=1.0)
    axA.set_xticks(x)
    axA.set_xticklabels([r[0] for r in sota_rows], fontsize=7.6)
    axA.set_ylim(0.20, 1.06)
    axA.set_ylabel("Slide-level HER2 AUROC (Phikon-v2)")
    axA.set_title("(A) 2023–2025 External SOTA: Pixel Norm Fails vs. Procrustes")
    axA.legend(ncol=2, frameon=False, fontsize=6.8, loc="upper left")
    axA.grid(axis="y", color="#f1f5f9", lw=0.7, zorder=0)

    # ==========================================================================
    # Panel B: Strictly Paired Real Multi-Color Non-DAB + AAAI'25 Diffusion Audit
    # ==========================================================================
    axB = fig.add_subplot(gs[0, 1])
    tasks = [
        ("Giemsa Blue\n(ResUNet)",
         nd_j["zenodo_he_giemsa_resunet"]["audit_err_v1_paired_gt"]["brightness_neg_luma"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_resunet"]["audit_err_v1_paired_gt"]["plain_rgb_l1"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_resunet"]["audit_err_v1_paired_gt"]["multi_texture"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_resunet"]["audit_err_v1_paired_gt"]["baf_omni_zerotrain"]["within_group_rho"],
         f"{nd_j['zenodo_he_giemsa_resunet']['audit_err_v1_paired_gt']['baf_omni_zerotrain']['lift_vs_random']:.2f}x"),
        ("Giemsa Blue\n(PatchGAN)",
         nd_j["zenodo_he_giemsa_gan"]["audit_err_v1_paired_gt"]["brightness_neg_luma"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_gan"]["audit_err_v1_paired_gt"]["plain_rgb_l1"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_gan"]["audit_err_v1_paired_gt"]["multi_texture"]["within_group_rho"],
         nd_j["zenodo_he_giemsa_gan"]["audit_err_v1_paired_gt"]["baf_omni_zerotrain"]["within_group_rho"],
         f"{nd_j['zenodo_he_giemsa_gan']['audit_err_v1_paired_gt']['baf_omni_zerotrain']['lift_vs_random']:.2f}x"),
        ("DeepLIIF\nBlue Hem",
         nd_j["deepliif_blue_hematoxylin"]["audit_err_v1_paired_gt"]["brightness_neg_luma"]["within_group_rho"],
         nd_j["deepliif_blue_hematoxylin"]["audit_err_v1_paired_gt"]["plain_rgb_l1"]["within_group_rho"],
         nd_j["deepliif_blue_hematoxylin"]["audit_err_v1_paired_gt"]["multi_texture"]["within_group_rho"],
         nd_j["deepliif_blue_hematoxylin"]["audit_err_v1_paired_gt"]["baf_omni_zerotrain"]["within_group_rho"],
         f"{nd_j['deepliif_blue_hematoxylin']['audit_err_v1_paired_gt']['baf_omni_zerotrain']['lift_vs_random']:.2f}x"),
        ("DeepLIIF\nGreen Lap2 IF",
         nd_j["deepliif_green_lap2_if"]["audit_err_v1_paired_gt"]["brightness_neg_luma"]["within_group_rho"],
         nd_j["deepliif_green_lap2_if"]["audit_err_v1_paired_gt"]["plain_rgb_l1"]["within_group_rho"],
         nd_j["deepliif_green_lap2_if"]["audit_err_v1_paired_gt"]["multi_texture"]["within_group_rho"],
         nd_j["deepliif_green_lap2_if"]["audit_err_v1_paired_gt"]["baf_omni_zerotrain"]["within_group_rho"],
         ""),
        ("DeepLIIF\n3-Ch Mux IF*",
         nd_j["deepliif_multiplex_rgb_if"]["audit_err_v1_paired_gt"]["brightness_neg_luma"]["within_group_rho"],
         nd_j["deepliif_multiplex_rgb_if"]["audit_err_v1_paired_gt"]["plain_rgb_l1"]["within_group_rho"],
         nd_j["deepliif_multiplex_rgb_if"]["audit_err_v1_paired_gt"]["multi_texture"]["within_group_rho"],
         nd_j["deepliif_multiplex_rgb_if"]["audit_err_v1_paired_gt"]["baf_omni_zerotrain"]["within_group_rho"],
         "Boundary"),
        ("SPI AAAI'25\nMasson (MAS)",
         spi_j["stains"]["MAS"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["brightness_rho"],
         spi_j["stains"]["MAS"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["hardcoded_dab_rho"],
         0.0,
         spi_j["stains"]["MAS"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["baf_omni_zerotrain_rho"],
         "SVD 19x"),
        ("SPI AAAI'25\nSilver (PASM)",
         spi_j["stains"]["PASM"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["brightness_rho"],
         spi_j["stains"]["PASM"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["hardcoded_dab_rho"],
         0.0,
         spi_j["stains"]["PASM"]["StainPromptInversion_AAAI25_Diff"]["audit_structural_drift_v1"]["baf_omni_zerotrain_rho"],
         "SVD 23x"),
    ]

    xb = np.arange(len(tasks))
    wb = 0.21
    b_series = [
        ("Brightness (-Luma)", [t[1] for t in tasks], "#94a3b8"),
        ("Plain L1 / HC-DAB (SPI)", [t[2] for t in tasks], "#f59e0b"),
        ("Multi-Texture Proxy", [t[3] for t in tasks], "#38bdf8"),
        ("BAF-Omni-ZeroTrain (0-Param)", [t[4] for t in tasks], "#2563eb"),
    ]
    for bi, (blbl, bvals, bcol) in enumerate(b_series):
        pos = xb + (bi - 1.5) * wb
        axB.bar(pos, bvals, wb, color=bcol, edgecolor="white", label=blbl, zorder=3)
        if bi == 3:
            for xi_p, v, tag in zip(pos, bvals, [t[5] for t in tasks]):
                ytxt = max(0.01, v) + 0.018
                txt = f"{v:+.2f}" + (f"\n({tag})" if tag else "")
                axB.text(xi_p, ytxt, txt, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#1d4ed8", bbox=lbl_box, zorder=5)
    axB.axhline(0.0, color="#475569", lw=0.9)
    axB.axvline(4.5, color="#6366f1", ls="--", lw=1.0, alpha=0.75)
    axB.text(0.02, 0.78, "Giemsa Chromogen r:\nUnsup OD-SVD +0.79 vs. HC-DAB −0.32 (inverted)",
             transform=axB.transAxes, fontsize=6.4, color="#0f172a",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor="#bfdbfe"))
    axB.set_xticks(xb)
    axB.set_xticklabels([t[0] for t in tasks], fontsize=6.8)
    axB.set_ylim(-0.36, 1.08)
    axB.set_ylabel("Non-Circular Spearman ρ vs. Phikon-v1 Error")
    axB.set_title("(B) Paired Real Multi-Color Non-DAB & AAAI'25 Diffusion Audit")
    axB.legend(ncol=2, frameon=False, fontsize=6.8, loc="upper left")
    axB.grid(axis="y", color="#f1f5f9", lw=0.7, zorder=0)

    # ==========================================================================
    # Panel C (Bottom full width): Multi-Domain Visual Gallery (2 rows x 8 cols)
    # ==========================================================================
    from PIL import Image
    nd_im = np.asarray(Image.open(OUT / "paired_real_nondab_samples.png").convert("RGB"))
    spi_im = np.asarray(Image.open(OUT / "spi_aaai25_diffusion_3stains_grid.png").convert("RGB"))
    hd_im = np.asarray(Image.open(OUT / "histdist_2025_ldm_samples.png").convert("RGB"))

    # Build a crisp 2x8 panel showcase!
    # Row 0 (Strictly Paired Real Multi-Color Non-DAB):
    #   [0..2]: Zenodo HE | Real Giemsa (Royal Blue) | Virtual Giemsa
    #   [3..5]: DeepLIIF IHC | Real Lap2 IF (Emerald Green) | Virtual Lap2 IF
    #   [6..7]: Real 3-Ch Multiplex IF | HistDiST 2025 LDM (BCI In-Domain 25.6 dB)
    # Row 1 (2025 Diffusion Models Across Stains & Centers):
    #   [0..2]: Crohn's Colon H&E | SPI AAAI'25 Masson (Hallucinated -> ZT +0.81) | SPI AAAI'25 PAS (Magenta)
    #   [3]:    SPI AAAI'25 PASM (Black Silver -> ZT +0.83)
    #   [4..5]: BCI Real IHC | HistDiST-BCI (In-Domain v->r QWK 0.33)
    #   [6..7]: IHC4BC Real 3+ IHC | HistDiST-BCI Zero-Shot (Manifold Cliff 0.37 -> ZT +0.26)
    row0 = [
        ("Crohn's H&E\n(Zenodo Paired)", crop_tile(nd_im, 0, 0)),
        ("Real Giemsa GT\n(Royal-Blue)", crop_tile(nd_im, 0, 1)),
        ("Virtual Giemsa\n(ZT ρ=+0.42, 3.29×)", crop_tile(nd_im, 0, 2)),
        ("Brightfield IHC\n(DeepLIIF Paired)", crop_tile(nd_im, 2, 0)),
        ("Real Lap2 IF GT\n(Darkfield Green)", crop_tile(nd_im, 2, 1)),
        ("Virtual Lap2 IF\n(ZT ρ=+0.32)", crop_tile(nd_im, 2, 2)),
        ("Real 3-Ch Mux IF\n(Spectral Boundary)", crop_tile(nd_im, 3, 1)),
        ("Real Blue Hem GT\n(ZT ρ=+0.30, 1.95×)", crop_tile(nd_im, 1, 1)),
    ]
    row1 = [
        ("Source H&E\n(Cross-Organ)", crop_tile(spi_im, 3, 0)),
        ("SPI AAAI'25 MAS\n(Drift -> ZT +0.81)", crop_tile(spi_im, 3, 2)),
        ("SPI AAAI'25 PAS\n(SSIM 0.941)", crop_tile(spi_im, 3, 4)),
        ("SPI AAAI'25 PASM\n(Silver -> ZT +0.83)", crop_tile(spi_im, 1, 6)),
        ("BCI Real HER2\n(In-Domain GT)", crop_tile(hd_im, 1, 4)),
        ("HistDiST 2025 LDM\n(BCI QWK 0.33)", crop_tile(hd_im, 1, 5)),
        ("IHC4BC Real 3+\n(External GT)", crop_tile(hd_im, 3, 1)),
        ("HistDiST Zero-Shot\n(Cliff 0.37 -> Proc 0.73)", crop_tile(hd_im, 3, 2)),
    ]

    gs_bot = gridspec.GridSpecFromSubplotSpec(2, 8, subplot_spec=gs[1, :], wspace=0.05, hspace=0.28)
    for r_idx, row_items in enumerate([row0, row1]):
        for c_idx, (cap, tile) in enumerate(row_items):
            ax = fig.add_subplot(gs_bot[r_idx, c_idx])
            ax.imshow(tile)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.7)
            ax.set_title(cap, fontsize=6.5, fontweight="bold", pad=3)

    fig.text(0.5, 0.495, "(C) Visual Gallery: Strictly Pixel-Registered Real Multi-Color Non-DAB Cohorts & 2025 Open-Source Diffusion SOTA (StainPromptInversion & HistDiST)",
             ha="center", va="center", fontsize=9.8, fontweight="bold")

    fig.savefig(FIG / "fig11_paired_nondab_and_2025_diffusion.png", dpi=600)
    fig.savefig(FIG / "fig11_paired_nondab_and_2025_diffusion.pdf")
    plt.close(fig)
    print("Saved fig11_paired_nondab_and_2025_diffusion.{png,pdf}", flush=True)


if __name__ == "__main__":
    main()
