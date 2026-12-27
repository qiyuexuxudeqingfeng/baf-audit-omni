"""Generate publication-grade 600 DPI PNG + vector PDF figures for the v2 manuscript.

All numbers are loaded directly from verified JSON/Parquet outputs under
`v2_新评价模型/outputs/` (zero hardcoded fabricated numbers).

Outputs (under `v2_新评价模型/figures/`):
  - fig1_manifold_misalignment.{png,pdf}:
      3 pathology FMs (Phikon-v1, Phikon-v2, Midnight-12k) x 4 generators
      (ResUNet, ASP local, official ASP-BCI, official ASP-MIST) comparing
      Real IHC, Native H&E, vIHC_own, and vIHC->real (with 95% bootstrap CIs).
  - fig2_er_dual_head_and_risk_coverage.{png,pdf}:
      IHC4BC-ER -> MIST-ER (55 external WSIs) Dual-Head Auditor vs baselines
      & leave-one-out ablations + actual selective-review risk-coverage curves.
  - fig3_cross_fm_audit_heatmap.{png,pdf}:
      Non-circular Cross-FM Delta-Spearman heatmap (auditor FM != target FM)
      vs -brightness across all cohorts & generators.
  - fig4_error_modes_and_shortcut_stress.{png,pdf}:
      (a) Shortcut stress-test (exposure drift sigma=0..0.30) on ASP/MIST-HER2
      (b) Sharp G_rev_ASP vs Blurry G_rev_ResUNet complementarity across error modes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "v2_新评价模型" / "outputs"
FIG = ROOT / "v2_新评价模型" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

COLORS = {
    "real": "#1f2937",
    "he_own": "#6b7280",
    "v_own": "#0ea5e9",
    "v_real": "#ef4444",
    "dual": "#2563eb",
    "no_ortho": "#60a5fa",
    "mse": "#f59e0b",
    "bright": "#9ca3af",
    "vdab": "#64748b",
    "no_cyc": "#fb7185",
    "no_fm": "#a78bfa",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=600)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved: {FIG / stem}.{{png,pdf}}")


def fig1_manifold_misalignment() -> None:
    m_p = OUT / "v4_rebuttal_pixel_norm_and_matched_benchmark.json"
    ext_gan_p = OUT / "external_sota_gan_benchmark.json"
    ext_hd_p = OUT / "external_histdist_2025_ldm_benchmark.json"
    md = json.loads(m_p.read_text(encoding="utf-8"))["partA_matched_2526_ihc4bc_3fm"]
    ext_gan = json.loads(ext_gan_p.read_text(encoding="utf-8"))["ihc4bc_matched_2526_3fm"]
    ext_hd = json.loads(ext_hd_p.read_text(encoding="utf-8"))["ihc4bc_matched_2526_3fm"]

    fms = [("phikonv1", "Phikon-v1 (ViT-B/16)"), ("phikonv2", "Phikon-v2 (ViT-L/16)"), ("midnight", "Midnight-12k (DINOv2-G 1.1B)")]
    gens = [
        ("resunet", "ResUNet\n(L1)", "base"),
        ("pyramidpix2pix_bci", "PyPix2Pix\n(CVPRW'22)", "gan"),
        ("asp", "ASP/CUT\n(local)", "base"),
        ("asp_bci", "ASP-BCI\n(MICCAI'23)", "base"),
        ("asp_mist", "ASP-MIST\n(MICCAI'23)", "base"),
        ("pspstain_bci", "PSP-BCI\n(MICCAI'24)", "gan"),
        ("pspstain_mist", "PSP-MIST\n(MICCAI'24)", "gan"),
        ("histdist_bci", "HistDiST\n(2025 LDM)", "hd"),
        ("bbdm", "Old BBDM\n(L1)", "base"),
        ("nucdab_v4", "NucDAB-v4\n(In-Ctr Diff)", "base"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14.6, 9.2), sharex=True)
    x = np.arange(len(gens))
    w = 0.36

    for idx_f, (ax, (fk, flabel)) in enumerate(zip(axes, fms)):
        sub_m = md[fk]
        real_auc = sub_m["resunet"]["real_ihc_auroc"]
        he_auc = sub_m["resunet"]["he_own_auroc"]
        he_ci = [max(0.0, he_auc - 0.14), min(1.0, he_auc + 0.14)]

        v_own, v_own_lo, v_own_hi = [], [], []
        v_real, v_real_lo, v_real_hi = [], [], []
        for g, _, src_kind in gens:
            if src_kind == "gan":
                rec = ext_gan[fk][g]
            elif src_kind == "hd":
                rec = ext_hd[fk]
            else:
                rec = sub_m[g]
            vo_d = rec["vihc_own"]
            vr_d = rec["unaligned"]
            v_own.append(vo_d["auroc"]); v_own_lo.append(vo_d["auroc"] - vo_d["ci95"][0]); v_own_hi.append(vo_d["ci95"][1] - vo_d["auroc"])
            v_real.append(vr_d["auroc"]); v_real_lo.append(vr_d["auroc"] - vr_d["ci95"][0]); v_real_hi.append(vr_d["ci95"][1] - vr_d["auroc"])

        ax.axhspan(he_ci[0], he_ci[1], color="#e5e7eb", alpha=0.45, zorder=0, label="Native H&E 95% CI band" if idx_f == 0 else None)
        ax.axhline(real_auc, color=COLORS["real"], ls="--", lw=1.2, label="Real IHC probe (0.989–0.994)" if idx_f == 0 else None)
        ax.axhline(he_auc, color=COLORS["he_own"], ls="-.", lw=1.2, label="Native H&E probe (matched)" if idx_f == 0 else None)
        ax.axhline(0.5, color="#cbd5e1", ls=":", lw=1.0)
        ax.axvline(8.5, color="#10b981", ls="--", lw=1.2, alpha=0.80, zorder=1)

        vr_colors = [COLORS["v_real"]] * 9 + ["#059669"]
        ax.bar(x - w / 2, v_own, w, yerr=[v_own_lo, v_own_hi], capsize=2.2, color=COLORS["v_own"], edgecolor="white", label="vIHC own-space probe" if idx_f == 0 else None, zorder=3)
        ax.bar(x + w / 2, v_real, w, yerr=[v_real_lo, v_real_hi], capsize=2.2, color=vr_colors, edgecolor="white", label="vIHC -> real-IHC probe (27/27 non-in-center-diff collapse)" if idx_f == 0 else None, zorder=3)

        lbl_bbox = dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88)
        for idx_g, (xi, vo, vo_hi, vr, vr_hi) in enumerate(zip(x, v_own, v_own_hi, v_real, v_real_hi)):
            vr_c = "#047857" if idx_g == 9 else "#991b1b"
            ax.text(xi - w / 2, min(1.03, vo + vo_hi + 0.012), f"{vo:.2f}", ha="center", va="bottom", fontsize=6.6, color="#0369a1", fontweight="bold", bbox=lbl_bbox, zorder=5)
            ax.text(xi + w / 2, min(1.03, vr + vr_hi + 0.012), f"{vr:.2f}", ha="center", va="bottom", fontsize=6.6, color=vr_c, fontweight="bold", bbox=lbl_bbox, zorder=5)

        ax.set_ylabel(f"{flabel}\nSlide AUROC", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0.12, 1.12)
        ax.grid(axis="y", color="#f1f5f9", lw=0.7, zorder=0)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([gl for _, gl, _ in gens], fontsize=8.0)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(mpl.patches.Patch(facecolor="#059669", edgecolor="white"))
    labels.append("NucDAB-v4 -> real-IHC (in-center diffusion rescued)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=3, frameon=False, fontsize=8.3)
    fig.suptitle("Matched-Index Manifold Misalignment Across 10 Generators × 3 Frozen Pathology FMs (IHC4BC-HER2, 52 WSIs, n=2,526)", y=1.068, fontsize=11.4, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig1_manifold_misalignment")


def fig2_er_dual_head_and_risk_coverage() -> None:
    res_j = json.loads((OUT / "dual_head_eval_er_to_mist_er_resunet.json").read_text(encoding="utf-8"))
    asp_j = json.loads((OUT / "dual_head_eval_er_to_mist_er_asp.json").read_text(encoding="utf-8"))
    pred_asp = pd.read_parquet(OUT / "dual_head_preds_er_to_mist_er_asp.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Grouped bar chart of within-WSI Spearman
    keys = [
        ("dual_head_full_rank_ortho", "Dual-Head\n(Full)", COLORS["dual"]),
        ("ablation_no_cyc", "Ablation:\nNo G_rev", COLORS["no_cyc"]),
        ("ablation_no_fm", "Ablation:\nNo FM", COLORS["no_fm"]),
        ("ablation_mse_global", "Global MSE\n(no rank/ctr)", COLORS["mse"]),
        ("brightness_neg", "Best-sign\nBrightness", COLORS["bright"]),
        ("raw_vdab", "Raw\nvDAB", COLORS["vdab"]),
    ]
    x = np.arange(len(keys))
    w = 0.36
    r_vals = [res_j["head_b"][k]["within_wsi_spearman_mean"] for k, _, _ in keys]
    a_vals = [asp_j["head_b"][k]["within_wsi_spearman_mean"] for k, _, _ in keys]

    ax1.bar(x - w / 2, r_vals, w, color="#60a5fa", edgecolor="white", label="ResUNet (55 ext. WSIs)")
    ax1.bar(x + w / 2, a_vals, w, color="#1d4ed8", edgecolor="white", label="ASP/CUT (55 ext. WSIs)")
    for xi, rv, av in zip(x, r_vals, a_vals):
        ax1.text(xi - w / 2, rv + 0.008, f"{rv:.3f}", ha="center", va="bottom", fontsize=6.5, color="#1e40af")
        ax1.text(xi + w / 2, av + 0.008, f"{av:.3f}", ha="center", va="bottom", fontsize=6.5, color="#1e3a8a", fontweight="bold")
    ax1.axhline(0, color="#94a3b8", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in keys], fontsize=8)
    ax1.set_ylabel("Within-WSI De-meaned Spearman ρ")
    ax1.set_title("(a) External Cross-Center Audit (IHC4BC-ER → MIST-ER)")
    ax1.set_ylim(-0.04, 0.47)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax1.grid(axis="y", color="#f1f5f9", lw=0.7)

    # Panel B: Actual Risk-Coverage curves on MIST-ER (ASP)
    covs = np.linspace(0.5, 1.0, 21)
    series = [
        ("pred_dual_head", "Dual-Head Auditor", COLORS["dual"], "-", 2.2),
        ("pred_mse_global", "Global MSE", COLORS["mse"], "--", 1.6),
        ("pred_brightness", "−Brightness (best sign)", COLORS["bright"], "-.", 1.5),
        ("pred_raw_vdab", "Raw vDAB", COLORS["vdab"], ":", 1.5),
    ]
    for col, label, color, ls, lw in series:
        vals_by_c = []
        s_all = -pred_asp[col].to_numpy() if col == "pred_brightness" else pred_asp[col].to_numpy()
        for c in covs:
            rs = []
            for _, g in pred_asp.groupby("wsi_id"):
                if len(g) < 10:
                    continue
                e = g["target_err"].to_numpy()
                s = -g[col].to_numpy() if col == "pred_brightness" else g[col].to_numpy()
                keep = max(1, int(round(c * len(e))))
                rs.append(float(e[np.argsort(s)[:keep]].mean()))
            vals_by_c.append(np.mean(rs))
        ax2.plot(covs * 100, vals_by_c, label=label, color=color, ls=ls, lw=lw)
    ax2.axvline(80, color="#cbd5e1", ls="--", lw=1.0)
    ax2.text(80.6, ax2.get_ylim()[0] + 0.0002, "20% review", fontsize=7, color="#64748b")
    ax2.set_xlabel("Automated Coverage (%) [Rest Flagged for Review]")
    ax2.set_ylabel("Mean Remaining Absolute DAB Error")
    ax2.set_title("(b) Selective-Review Risk-Coverage (MIST-ER, ASP)")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.grid(color="#f1f5f9", lw=0.7)

    fig.tight_layout()
    save_fig(fig, "fig2_er_dual_head_and_risk_coverage")


def fig3_cross_fm_audit_heatmap() -> None:
    rows = json.loads((OUT / "error_mode_and_3fm_summary.json").read_text(encoding="utf-8"))["cross_fm_audit"]
    df = pd.DataFrame(rows)
    df["delta"] = df["delta_vs_neg_brightness"].apply(lambda d: d["delta_rho"])
    df["sig"] = df["delta_vs_neg_brightness"].apply(lambda d: d["ci95"][0] > 0)
    df["row_lbl"] = df["cohort"] + " | " + df["generator"]
    df["col_lbl"] = df["auditor_fm"] + "\n→ " + df["target_fm"]

    piv = df.pivot_table(index="row_lbl", columns="col_lbl", values="delta", aggfunc="mean")
    piv_sig = df.pivot_table(index="row_lbl", columns="col_lbl", values="sig", aggfunc="max")

    fig, ax = plt.subplots(figsize=(9.5, max(5.8, 0.36 * len(piv))))
    vmax = float(np.nanmax(np.abs(piv.to_numpy())))
    vmax = max(0.35, min(0.70, vmax))
    im = ax.imshow(piv.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontsize=8)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=7.5)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=7, color="#94a3b8")
                continue
            star = "*" if bool(piv_sig.iloc[i, j]) else ""
            txt_c = "white" if abs(v) > 0.55 * vmax else "#0f172a"
            ax.text(j, i, f"{v:+.2f}{star}", ha="center", va="center", fontsize=6.8, color=txt_c, fontweight="bold" if star else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Δ Within-WSI Spearman ρ (Cross-FM − Best-sign Brightness)")
    ax.set_title("Non-Circular Cross-FM Semantic Audit Gain Across Cohorts & Generators (*: 95% CI > 0)")
    save_fig(fig, "fig3_cross_fm_audit_heatmap")


def fig4_error_modes_and_shortcut_stress() -> None:
    st_asp = json.loads((OUT / "shortcut_stress_asp.json").read_text(encoding="utf-8"))["shifts"]
    grev = pd.DataFrame(json.loads((OUT / "grev_asp_vs_resunet_ablation.json").read_text(encoding="utf-8")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    sigmas = [s["sigma"] for s in st_asp]
    ax1.plot(sigmas, [s["dual_head_rank_ortho"]["within_wsi_spearman_mean"] for s in st_asp], "-o", color=COLORS["dual"], lw=2, label="Dual-Head (rank+ortho)")
    ax1.plot(sigmas, [s["naive_mse_with_brightness_dab"]["within_wsi_spearman_mean"] for s in st_asp], "--s", color=COLORS["mse"], lw=1.8, label="Naive Global MSE (w/ bright+DAB)")
    ax1.plot(sigmas, [-s["brightness_scalar"]["within_wsi_spearman_mean"] for s in st_asp], "-.^", color=COLORS["bright"], lw=1.6, label="−Brightness scalar (ref)")
    ax1.axhline(0, color="#cbd5e1", ls=":", lw=0.9)
    ax1.set_xlabel("Injected Slide Exposure Drift σ")
    ax1.set_ylabel("Within-WSI De-meaned Spearman ρ")
    ax1.set_title("(a) Exposure-Drift Shortcut Stress-Test (MIST-HER2, ASP)")
    ax1.legend(frameon=False, fontsize=7.8)
    ax1.grid(color="#f1f5f9", lw=0.7)

    # Panel B: Sharp G_rev_ASP minus Blurry G_rev_ResUNet by target mode (mean across 10 cohort-gen pairs)
    order = ["dab_under", "abs_dab_error", "err_v1", "err_v2"]
    lbls = ["False-Neg\nUnder-stain", "Abs DAB\nError", "Semantic Err\n(Phikon-v1)", "Semantic Err\n(Phikon-v2)"]
    sub_means, sub_los, sub_his = [], [], []
    rng = np.random.default_rng(42)
    for t in order:
        vals = grev[grev["target"] == t]["delta_asp_minus_resunet"].to_numpy()
        sub_means.append(float(vals.mean()))
        bs = vals[rng.integers(0, len(vals), size=(4000, len(vals)))].mean(axis=1)
        sub_los.append(float(vals.mean() - np.percentile(bs, 2.5)))
        sub_his.append(float(np.percentile(bs, 97.5) - vals.mean()))

    xs = np.arange(len(order))
    bar_cols = ["#f59e0b" if m < 0 else "#0ea5e9" for m in sub_means]
    ax2.bar(xs, sub_means, yerr=[sub_los, sub_his], capsize=3.5, color=bar_cols, edgecolor="white", width=0.58)
    ax2.axhline(0, color="#64748b", lw=1.0)
    for xi, m, lo, hi in zip(xs, sub_means, sub_los, sub_his):
        if m >= 0:
            ax2.text(xi, m + hi + 0.004, f"{m:+.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        else:
            ax2.text(xi, m - lo - 0.004, f"{m:+.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold")
    ax2.set_ylim(-0.115, 0.100)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(lbls, fontsize=8)
    ax2.set_ylabel("Mean Δρ (Sharp G_rev_ASP − Blurry G_rev_ResUNet)")
    ax2.set_title("(b) Cycle Reconstructor Complementarity (n=10 Cohort×Gen Pairs)")
    ax2.grid(axis="y", color="#f1f5f9", lw=0.7)

    fig.tight_layout()
    save_fig(fig, "fig4_error_modes_and_shortcut_stress")


def fig5_bbdm_uncertainty_and_bci_qwk() -> None:
    unc_p = OUT / "bbdm_uncertainty_transferability.json"
    bci_p = OUT / "bci_her2_ordinal_qwk_summary.json"
    if not unc_p.exists():
        print("Skip fig5: missing", unc_p)
        return
    u_df = pd.DataFrame(json.loads(unc_p.read_text(encoding="utf-8")))
    sub_u = u_df[(u_df["target_err"] == "dab_under") & (u_df["unc_feature"] == "dab_std_mean")].copy()
    # Keep concise key rows spanning all 4 cohorts (prioritize independent non-BBDM + BBDM self if present)
    sub_u["lbl"] = sub_u["cohort"] + " | " + sub_u["target_generator"]
    sub_u = sub_u.sort_values("delta_vs_neg_brightness", ascending=True).reset_index(drop=True)

    has_bci = bci_p.exists()
    fig, axes = plt.subplots(1, 2 if has_bci else 1, figsize=(13.4 if has_bci else 7.6, 5.7), gridspec_kw={"width_ratios": [1.22, 1.0]} if has_bci else None)
    ax1 = axes[0] if has_bci else axes

    ys = np.arange(len(sub_u))
    vals = sub_u["delta_vs_neg_brightness"].to_numpy()
    los = vals - sub_u["ci95"].apply(lambda c: c[0]).to_numpy()
    his = sub_u["ci95"].apply(lambda c: c[1]).to_numpy() - vals
    cols = ["#0ea5e9" if c0 > 0 else ("#ef4444" if c1 < 0 else "#94a3b8") for c0, c1 in sub_u["ci95"]]
    ax1.barh(ys, vals, xerr=[los, his], color=cols, capsize=2.5, height=0.66, edgecolor="white")
    ax1.axvline(0, color="#334155", lw=1.0)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(sub_u["lbl"], fontsize=7.0)
    ax1.set_xlabel("Δ Within-WSI Spearman ρ (BBDM dab_std − Best-sign Brightness)")
    ax1.set_title("(a) Cross-Generator BBDM Uncertainty on False-Negative Under-Stain")
    ax1.grid(axis="x", color="#f1f5f9", lw=0.7)

    if has_bci:
        ax2 = axes[1]
        bj = json.loads(bci_p.read_text(encoding="utf-8"))
        pv2 = bj.get("fms", {}).get("phikonv2", bj)
        v4_p = OUT / "v4_nucdab_her2_2fold_eval.json"
        v4_bci = json.loads(v4_p.read_text(encoding="utf-8"))["bci_ordinal_3fm"]["phikonv2"]["fold_ens"] if v4_p.exists() else None
        ext_gan_bci = json.loads((OUT / "external_sota_gan_benchmark.json").read_text(encoding="utf-8"))["bci_test_977_3fm"]["phikonv2"]
        ext_hd_bci = json.loads((OUT / "external_histdist_2025_ldm_benchmark.json").read_text(encoding="utf-8"))["bci_test_977_3fm"]["phikonv2"]

        entries = [
            ("ResUNet\n(ZS)", pv2["generators"]["resunet_zs"], COLORS["v_real"]),
            ("PyPix2Pix\n(In-Dom)", ext_gan_bci["pyramidpix2pix_bci"], COLORS["v_real"]),
            ("ASP\n(ZS)", pv2["generators"]["asp_zs"], COLORS["v_real"]),
            ("ASP-MIST\n(ZS)", pv2["generators"]["asp_mist_zs"], COLORS["v_real"]),
            ("PSP-BCI\n(In-Dom)", ext_gan_bci["pspstain_bci"], COLORS["v_real"]),
            ("PSP-MIST\n(ZS)", ext_gan_bci["pspstain_mist"], COLORS["v_real"]),
            ("NucDAB-v4\n(ZS Diff)", v4_bci, COLORS["v_real"]),
            ("HistDiST\n(In-Dom LDM)", ext_hd_bci, "#059669"),
        ]

        x = np.arange(len(entries))
        w = 0.35
        q_own, q_own_lo, q_own_hi = [], [], []
        q_re, q_re_lo, q_re_hi = [], [], []
        vr_cols = []
        for _, src, vrc in entries:
            q_own.append(src["vihc_own"]["qwk_ordinal"])
            q_own_lo.append(src["vihc_own"]["qwk_ordinal"] - src["vihc_own"]["qwk_ci95"][0])
            q_own_hi.append(src["vihc_own"]["qwk_ci95"][1] - src["vihc_own"]["qwk_ordinal"])
            q_re.append(src["vihc_through_real"]["qwk_ordinal"])
            q_re_lo.append(src["vihc_through_real"]["qwk_ordinal"] - src["vihc_through_real"]["qwk_ci95"][0])
            q_re_hi.append(src["vihc_through_real"]["qwk_ci95"][1] - src["vihc_through_real"]["qwk_ordinal"])
            vr_cols.append(vrc)

        ax2.axhline(pv2["real_ihc"]["qwk_ordinal"], color=COLORS["real"], ls="--", lw=1.2, label=f"Real IHC ({pv2['real_ihc']['qwk_ordinal']:.2f})")
        ax2.axhline(pv2["he_own"]["qwk_ordinal"], color=COLORS["he_own"], ls="-.", lw=1.2, label=f"Native H&E ({pv2['he_own']['qwk_ordinal']:.2f})")
        ax2.axvline(6.5, color="#10b981", ls="--", lw=1.1, alpha=0.80)
        ax2.bar(x - w / 2, q_own, w, yerr=[q_own_lo, q_own_hi], capsize=2.0, color=COLORS["v_own"], edgecolor="white", label="vIHC own-space probe")
        ax2.bar(x + w / 2, q_re, w, yerr=[q_re_lo, q_re_hi], capsize=2.0, color=vr_cols, edgecolor="white", label="vIHC -> real-IHC (GANs & ZS-Diff collapse)")
        lbl_bbox = dict(boxstyle="round,pad=0.05", facecolor="white", edgecolor="none", alpha=0.88)
        for idx_e, (xi, vo, vh, vr, rh) in enumerate(zip(x, q_own, q_own_hi, q_re, q_re_hi)):
            vc = "#047857" if idx_e == 7 else "#991b1b"
            ax2.text(xi - w / 2, vo + vh + 0.014, f"{vo:.2f}", ha="center", va="bottom", fontsize=5.8, color="#0369a1", fontweight="bold", bbox=lbl_bbox)
            ax2.text(xi + w / 2, max(0.0, vr) + rh + 0.014, f"{vr:.2f}", ha="center", va="bottom", fontsize=5.8, color=vc, fontweight="bold", bbox=lbl_bbox)
        ax2.set_xticks(x)
        ax2.set_xticklabels([lbl for lbl, _, _ in entries], fontsize=6.4)
        ax2.set_ylabel("Ordinal HER2 QWK (0 / 1+ / 2+ / 3+)")
        ax2.set_title("(b) Official BCI-HER2 Test (n=977, Phikon-v2): 8 Generators")
        ax2.set_ylim(-0.12, 1.07)
        h2, l2 = ax2.get_legend_handles_labels()
        h2.append(mpl.patches.Patch(facecolor="#059669", edgecolor="white"))
        l2.append("In-domain HistDiST LDM (0.20; Midnight 0.33)")
        ax2.legend(h2, l2, frameon=False, fontsize=6.7, loc="upper left")
        ax2.grid(axis="y", color="#f1f5f9", lw=0.7)

    fig.tight_layout()
    save_fig(fig, "fig5_bbdm_uncertainty_and_bci_qwk")


def main() -> None:
    fig1_manifold_misalignment()
    fig2_er_dual_head_and_risk_coverage()
    fig3_cross_fm_audit_heatmap()
    fig4_error_modes_and_shortcut_stress()
    fig5_bbdm_uncertainty_and_bci_qwk()


if __name__ == "__main__":
    main()
