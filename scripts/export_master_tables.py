"""Export publication-ready master CSV/Markdown tables from verified JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "v2_新评价模型" / "outputs"


def main() -> None:
    em = json.loads((OUT / "error_mode_and_3fm_summary.json").read_text(encoding="utf-8"))

    # Table 1: Manifold Misalignment (3 FMs x 4 Generators)
    t1_rows = []
    for fm, gdict in em["realism_fidelity_paradox"].items():
        for gen, r in gdict.items():
            t1_rows.append({
                "FM": fm, "Generator": gen, "n_slides": r["n_slides"],
                "cos_vIHC_real": round(r["cos_vihc_real"], 4),
                "real_IHC_AUROC": round(r["real_ihc"]["auroc"], 4),
                "real_IHC_CI95": f"[{r['real_ihc']['ci95'][0]:.3f}, {r['real_ihc']['ci95'][1]:.3f}]",
                "HE_own_AUROC": round(r["he_own"]["auroc"], 4),
                "vIHC_own_AUROC": round(r["vihc_own"]["auroc"], 4),
                "vIHC_own_CI95": f"[{r['vihc_own']['ci95'][0]:.3f}, {r['vihc_own']['ci95'][1]:.3f}]",
                "vIHC_to_real_AUROC": round(r["vihc_through_real"]["auroc"], 4),
                "vIHC_to_real_CI95": f"[{r['vihc_through_real']['ci95'][0]:.3f}, {r['vihc_through_real']['ci95'][1]:.3f}]",
                "delta_v_real_minus_HE": round(r["delta_vihc_real_minus_he_own"]["delta"], 4),
                "p_v_real_vs_HE": round(r["delta_vihc_real_minus_he_own"]["p_boot_two_sided"], 4),
                "delta_v_own_minus_HE": round(r["delta_vihc_own_minus_he_own"]["delta"], 4),
                "p_v_own_vs_HE": round(r["delta_vihc_own_minus_he_own"]["p_boot_two_sided"], 4),
            })
    pd.DataFrame(t1_rows).to_csv(OUT / "table1_manifold_misalignment.csv", index=False)

    # Table 2: Cross-FM Non-Circular Audit Matrix (96 cells!)
    t2_rows = []
    for r in em["cross_fm_audit"]:
        b = r["delta_vs_neg_brightness"]
        bd = r["delta_vs_raw_vdab"]
        t2_rows.append({
            "Cohort": r["cohort"], "Generator": r["generator"],
            "Auditor_FM": r["auditor_fm"], "Target_FM": r["target_fm"],
            "n_patches": r["n_patches"], "n_wsis": r["n_wsis"],
            "rho_cross_fm": round(r["rho_cross_fm"], 4),
            "rho_neg_brightness": round(r["rho_neg_brightness"], 4),
            "rho_raw_vdab": round(r["rho_raw_vdab"], 4),
            "rho_grev_resunet": round(r["rho_cyc_l1"], 4),
            "delta_vs_neg_br": round(b["delta_rho"], 4),
            "ci95_vs_neg_br": f"[{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]",
            "sig_gt_0_vs_neg_br": bool(b["ci95"][0] > 0),
            "delta_vs_vdab": round(bd["delta_rho"], 4),
            "ci95_vs_vdab": f"[{bd['ci95'][0]:+.3f}, {bd['ci95'][1]:+.3f}]",
            "sig_gt_0_vs_vdab": bool(bd["ci95"][0] > 0),
        })
    df2 = pd.DataFrame(t2_rows)
    df2.to_csv(OUT / "table2_cross_fm_matrix.csv", index=False)

    # Table 3: Dual-Head Evaluator Summary (ER->MIST-ER + HER2->MIST + HER2->HER2match + Cross-Marker)
    t3_rows = []
    for p in sorted(OUT.glob("dual_head_eval_*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        hb = j["head_b"]
        t3_rows.append({
            "tag": j["tag"],
            "n_wsis": hb["dual_head_full_rank_ortho"]["n_wsis_scored"],
            "head_a_ood_auroc_oof": round(j.get("head_a", {}).get("ood_auroc_src_oof", float("nan")), 4),
            "full_rho": round(hb["dual_head_full_rank_ortho"]["within_wsi_spearman_mean"], 4),
            "full_red20_pct": round(hb["dual_head_full_rank_ortho"]["rel_error_reduction_20pct_review"] * 100, 2),
            "mse_rho": round(hb["ablation_mse_global"]["within_wsi_spearman_mean"], 4),
            "no_cyc_rho": round(hb.get("ablation_no_cyc", {}).get("within_wsi_spearman_mean", float("nan")), 4),
            "no_fm_rho": round(hb.get("ablation_no_fm", {}).get("within_wsi_spearman_mean", float("nan")), 4),
            "best_br_rho": round(max(hb["brightness"]["within_wsi_spearman_mean"], hb["brightness_neg"]["within_wsi_spearman_mean"]), 4),
            "vdab_rho": round(hb["raw_vdab"]["within_wsi_spearman_mean"], 4),
            "delta_vs_br": round(j["paired_vs_brightness"]["delta_rho"], 4),
            "p_vs_br": round(j["paired_vs_brightness"]["p_boot_two_sided"], 4),
            "delta_vs_mse": round(j["paired_vs_mse_global"]["delta_rho"], 4),
            "p_vs_mse": round(j["paired_vs_mse_global"]["p_boot_two_sided"], 4),
        })
    pd.DataFrame(t3_rows).to_csv(OUT / "table3_dual_head_summary.csv", index=False)

    print(f"Table 1 rows: {len(t1_rows)}")
    print(f"Table 2 rows: {len(df2)} | sig>0 vs -bright: {int(df2['sig_gt_0_vs_neg_br'].sum())}/{len(df2)} | sig>0 vs vDAB: {int(df2['sig_gt_0_vs_vdab'].sum())}/{len(df2)}")
    print(f"Table 3 rows: {len(t3_rows)}")
    print("All master CSV tables saved to", OUT)


if __name__ == "__main__":
    main()
