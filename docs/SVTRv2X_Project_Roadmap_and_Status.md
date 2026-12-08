# SVTRv2X Multilingual (Latin + Indic): Project Status, Roadmap & Paper-Readiness Plan

**Date**: December 1, 2026  
**Repository**: `OpenOCR_v2X` / `AMSTR`  
**Current Milestone**: Run 2 Tier 1 (SE-Stem + 2D Positional Embeddings) Trained & Benchmarked

---

## 1. Implemented Features (Completed)

The following core architectural, data, and engineering features are **already implemented, tested, and committed** to `main`:

| Category | Feature / Module | File(s) | Status |
| :--- | :--- | :--- | :--- |
| **Base SVTRv2X** | Jumble Module (JM), Sparse MoE (Top-1, 4 experts), Self-Distillation Module (SDM), Dual Decoders (CTC + SMTR) | `openrec/modeling/encoders/svtrv2_lnconv_two33_v2x.py` | **Done** |
| **Tier 1 Injection** | `SEAugmentedStem`: 2× `ConvResidualBlock` + `SqueezeAndExcitation` (reduction=4) + `Learnable2DPosEmbed` ($8\times 64$) | `openrec/modeling/encoders/svtrv2_lnconv_two33_v2x.py` | **Done** |
| **Multi-Script Data** | `MixedScriptRatioDataSet` & `MixedScriptRatioSampler` (enforces 60% Latin / 40% Indic per batch with uniform aspect ratios) | `tools/data/mixed_script_dataset.py` | **Done** |
| **Unified Dictionary** | Merged Latin + 12 Indic scripts character dictionary (`mixed_latin_indic_dict.txt`, 1,000+ classes) | `tools/utils/mixed_latin_indic_dict.txt` | **Done** |
| **Stability & Migration** | Safe `GradScaler` scale halving on NaN skips; automatic `POPatchEmbed` $\rightarrow$ `SEAugmentedStem` weight migration; BatchNorm auto-repair | `tools/engine/trainer.py`, `tools/utils/ckpt.py` | **Done** |
| **Colab & Evaluation** | End-to-end Tier 1 training/resume/eval notebook + Unit tests (`test_svtrv2x_tier1.py`) | `SVTRv2X_Tier1_Bilingual_Training.ipynb`, `tools/test_svtrv2x_tier1.py` | **Done** |

---

## 2. Proposed Changes & Requirements (Yet To Be Done)

To move from our current prototype to a **rigorous, paper-worthy, production-grade** contribution, the following code changes and dataset/infrastructure requirements are needed:

| # | Proposed Change / Feature | Type | Necessary Requirements / Dependencies | Impact on Accuracy & Paper | Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Train/Val/Test Split for IndicSTR12** | **Data & Eval** | Split `IndicSTR12` (or add an unseen Indic benchmark like **IIIT-ILST** / **MLT-19 Indic** / held-out `IndicSTR12` test split) so Indic evaluation is **100% out-of-sample**. | **Critical for Paper Validity**: Eliminates in-sample evaluation bias and proves true zero-shot Indic generalization. | **To Be Done** |
| **2** | **Scale Up Indic Training Dataset** | **Data** | Curate/merge larger Indic datasets (e.g., **BharatSceneText**, **IndicSTR12**, **SynthIndic** / synthetic Devanagari, Tamil, Telugu, Bengali, Urdu) to grow Indic pool from **23.9k $\rightarrow$ 200k–500k+ images**. | Prevents 147× oversampling memorization; drastically improves generalization on unseen fonts and street-view distortions. | **To Be Done** |
| **3** | **Full Union14M & Common Benchmarks Eval** | **Code (Eval)** | Run `tools/eval_rec_all_en.py` across all 6 Common Benchmarks (IIIT5K, SVT, IC13, IC15, SVTP, CUTE80) + Union14M-Benchmark (Curve, Artistic, Contextless, etc.). | Enables direct, apples-to-apples comparison tables against **SVTRv2**, **SVTRv2X**, **PARSeq**, and **ABINet**. | **To Be Done** |
| **4** | **MoE Expert Routing Visualization & Analysis** | **Code (Analysis)** | Add a hook in `SparseMoEMLP` to log/plot which experts (0–3) are activated for Latin vs. Devanagari vs. Dravidian vs. Urdu tokens. | **High Paper Impact**: Provides empirical proof (t-SNE / routing heatmaps) that MoE actually separates script families. | **To Be Done** |
| **5** | **Tier 2: Script-Aware / Grapheme-Cluster Loss or Unicode Normalization** | **Code (Model)** | Normalize Indic Unicode (NFC) in `SMTRLabelEncode` / `CTCLabelDecode` and optionally add focal/label-smoothing loss for rare *matras* and conjuncts. | Fixes subtle Unicode ordering mismatches (e.g., vowel signs / *virama* sequences) and boosts rare-script accuracy. | **To Be Done** |
| **6** | **Inference-Time Dual-Head Consensus (CTC + GTC)** | **Code (Inference)** | Add confidence-weighted re-ranking between `RCTCDecoder` and `SMTRDecoder` outputs during inference. | Recovers 1–2% extra word accuracy on ambiguous words where one branch slips. | **To Be Done** |
| **7** | **Scale Up Model Size (Tiny $\rightarrow$ Small / Base)** | **Config & GPU** | Train `SVTRv2X_Tier1-Small` (`dims: [96, 192, 384]`) on a dedicated multi-GPU / A100 node with larger batch size (`256`–`512`). | Bridges the remaining gap with full-scale English SOTA (~90%+) while retaining 13-script support. | **To Be Done** |

---

## 3. Training Status: What Is Done vs. What Is Needed

### A. Training Completed So Far
1. **Run 0 — Latin-Only Baseline (`union14m_tiny/best.pth`)**:
   - **Data**: Union14M-L-Filtered (3.22M Latin images).
   - **Steps**: ~80,000 steps (Batch Size 64).
   - **Result**: **74.06% CTC / 74.49% GTC** on `CUTE80 + SVTP` (0.00% on Indic).
2. **Run 1 — Bilingual Baseline (`mixed_latin_indic_tiny/best.pth`)**:
   - **Data**: 60% Union14M-L (3.22M) + 40% IndicSTR12 (23.9k).
   - **Steps**: 70,000 steps (stopped at 108k due to LR/NaN instability, later fixed).
   - **Result**: **70.85% CTC** on `CUTE80 + SVTP` | **83.20% CTC (95.56% NED)** on `IndicSTR12`.
3. **Run 2 — Tier 1 Architecture (`mixed_latin_indic_tiny_run2_tier1/best.pth`)**:
   - **Data**: Warm-started from Run 1 `best.pth`, trained on 60% Latin + 40% Indic.
   - **Steps**: **136,000 steps** (~1.6 epochs of the 5.4M-step schedule).
   - **Result**: **76.80% CTC / 77.55% GTC (92.60% NED)** on unseen `CUTE80 + SVTP` | **95.51% CTC / 95.53% GTC (99.12% NED)** on `IndicSTR12` (in-sample).

### B. What Training Is Needed for a Paper-Worthy Contribution
1. **Controlled Ablation Runs (3-Way Fair Comparison)**:
   - Train **Run 0 (SVTRv2X Baseline)** and **Run 2 (SVTRv2X + SE + 2D Pos)** from scratch (or identical warm-start) with a **strict held-out Indic test set** (e.g., 80/10/10 split or external **IIIT-ILST** test set).
   - Report **both** Unseen Latin (`IIIT5K`, `IC13`, `IC15`, `SVTP`, `CUTE80`, `Union14M-Benchmark`) and Unseen Indic (`IndicSTR12-Test` / `IIIT-ILST`) metrics.
2. **Larger Batch Size & Full Convergence**:
   - Current runs used `batch_size=64` on a single Colab T4 GPU. Running on an **A100 / 4× RTX 4090** with `batch_size=256`–`512` for a full **10–20 epochs** will stabilize BatchNorm/SDM statistics and push Latin accuracy closer to **85–90%+**.
3. **Per-Language Breakdown**:
   - Evaluate and report accuracy **per Indic script** (Hindi, Tamil, Telugu, Bengali, Urdu, Odia, Malayalam, Kannada, Gujarati, Punjabi, Assamese, Marathi) to show where SE-Stem + 2D Pos Embeds help most (e.g., Dravidian vs. Devanagari vs. Perso-Arabic RTL).

---

## 4. Recommended Next Steps (Execution Order on Real GPU)

1. **Immediate (Code)**: Create a proper **Indic train/val/test split** (or integrate an external unseen Indic test LMDB) and add **MoE routing logging** + **full Common Benchmark evaluation** (`eval_rec_all_en.py`).
2. **Short-Term (Data)**: Expand the Indic training pool (e.g., adding synthetic Indic crops or BharatSceneText) to reduce oversampling.
3. **Training**: Launch a clean full run on a dedicated GPU (A100 / 3090 / 4090) and log per-script accuracy + MoE expert utilization plots for the final paper.
