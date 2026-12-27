# BAF-Audit & BAF-Omni: Stain-Agnostic Reference-Free Auditing for Virtual Histological Staining

Official reproducible code and benchmark summary tables accompanying the manuscript:
**"Latent Manifold Misalignment and Stain-Agnostic Reference-Free Auditing in Virtual Histological Staining Across Generative Paradigms"** *(under peer review)*.

> **Anonymity Notice:** This repository contains no author-identifying metadata, local paths, or proprietary datasets during double-blind peer review.

## Overview

- **12 Multi-Center Cohorts · 9 Brightfield & Darkfield Stain Regimes · 12 Generators · 3 Frozen Pathology Foundation Models (`Phikon-v1`, `Phikon-v2`, `Midnight-12k`).**
- **Stage I — Cross-Modal Latent Manifold Misalignment & Pixel-Norm Refutation:** Demonstrates collapse of 27/27 non-in-center-diffusion evaluations under frozen real-stain probes (including MICCAI'24 `PSPStain`, CVPRW'22 `PyramidPix2Pix`, and zero-shot 2025 `HistDiST` LDM), showing pixel-space Reinhard LAB and Macenko OD fail whereas zero-label paired feature-space Procrustes rescues alignment.
- **Stage II — Bio-Constrained Bridge Diffusion (`NucDAB-Bridge-NCE v4`):** Step-horizon trajectory dissection ($S=1$ vs. $S=20$) exposing an exposure-stability vs. manifold-transport trade-off.
- **Stage III — `BAF-Audit` Tri-Decomposition:** Head A (Ledoit-Wolf Shrinkage-Mahalanobis slide shift gate), pure-H&E heteroscedastic $\beta$-NLL aleatoric ambiguity ($\hat{\mu}_{\text{H\&E}}, \hat{\sigma}_{\text{H\&E}}$), and Head B (brightness-orthogonalized within-WSI pairwise ranking).
- **Stage IV — Closed-Form Stain-Agnostic `BAF-Omni` & Zero-Parameter `ZeroTrain`:** Unsupervised Beer-Lambert / emission SVD + multi-scale Haralick GLCM + dense $14\times 14$ `Phikon-v2` patch-token distortion validated on strictly pixel-registered real non-DAB cohorts (`Zenodo HE+GIEMSA`, 5-modality `DeepLIIF`) and AAAI 2025 `StainPromptInversion` diffusion (`MAS`, `PAS`, `PASM`).
- **Stage V — Cross-Center Few-Shot Adaptation Trilogy (`FT-1`, `FT-2`, `FT-3`).**

## Closed-Form Equations

```text
S_ZeroTrain(i) = 0.40 * z(d_CLS) + 0.15 * z(d_Patch90) + 0.25 * z(Delta_GLCM) - 0.20 * z(std_C)
S_Omni_Sem(i)  = 0.25 * z(d_CLS) + 0.10 * z(d_Patch90) + 0.25 * z(sigma_BAF) + 0.15 * z(z_BAF) + 0.15 * z(Delta_GLCM) - 0.15 * z(std_C)
```
where `z(.)` denotes within-WSI standardization and `Delta_GLCM = 0.65 * Delta_contrast + 0.35 * Delta_homogeneity`.

## Public Benchmark Datasets

All experiments use publicly available, de-identified datasets (not redistributed here):
1. **IHC4BC (HER2 / ER)** — Akbarnejad et al. (2023)
2. **HER2match** — Zenodo `10.5281/zenodo.15797050`
3. **MIST (HER2 / ER / PR / Ki67)** — Li et al., MICCAI 2023 (official split leakage audited in `results/mist_official_split_leakage_audit.json`)
4. **BCI-HER2** — Liu et al., CVPRW 2022
5. **Pediatric Crohn's HE+GIEMSA** — Ounissi et al., Zenodo `10.5281/zenodo.16751426`
6. **DeepLIIF 5-Modality Bundles** — Ghahremani et al., *Nature Machine Intelligence* 2022
7. **MIDL'23 Liver Masson's Trichrome** — Zingman et al., MIDL 2023
8. **5-Hospital Renal Biopsies (PAS / PASM)** — Zenodo `10.5281/zenodo.20793512` (CC BY-NC 4.0, zero-training evaluation only)

## Repository Structure

- `scripts/` — Reproducible training, evaluation, cross-FM auditing, pixel-norm controls, diffusion step ablations, paired non-DAB validation, and figure-generation scripts.
- `results/` — Verified summary JSON and CSV outputs reported in the manuscript tables and figures.
- `requirements.txt` — Python package dependencies.
- `LICENSE` — MIT License.

## Quick Start

```bash
pip install -r requirements.txt
# Run evaluation scripts after placing public datasets under ./data/
python scripts/v35_validate_distilled_omni_formula.py
python scripts/eval_paired_real_nondab_giemsa_and_deepliif.py
python scripts/v4_rebuttal_pixel_norm_and_alignment.py
```
