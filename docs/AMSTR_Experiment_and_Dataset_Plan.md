# AMSTR Experiment and Dataset Plan

Snapshot of the [AMSTR Space plan](https://chatgpt.com/space/page_56cfc0f1ee588191b3254e298b3106d8) retrieved 24 December 2026. This copy requires manual updates. See [project context](AMSTR_Project_Context.md) for execution results and open issues.

Start with an evaluation replay of the reported SVTRv2X checkpoint. Then train four matched configurations to measure what the SE stem and 2D positional embeddings contribute, individually and together. Use validation data to choose subsequent routing and distillation experiments. The run sequence below is proposed work.

# Run 0 · Recover the reference and freeze the data

**Implementation.** Recover the evaluated checkpoint, repository revision, resolved configuration, vocabulary, preprocessing and scoring code. Trace which decoder output the evaluator calls GTC. Save a prediction per image with its sample ID, reference, decoded text and score. If the original artifacts cannot be recovered, assign the replacement its own baseline ID.

**Datasets.** Rebuild the evaluation manifests behind the reported 933 Latin crops (CUTE80 and SVTP combined) and 23,910 IndicSTR12 crops. Verify actual counts by constituent dataset and script, exclusions and duplicate IDs. Recover the original training and validation sources, their versions, and whether Latin and Indic used separate checkpoints. The benchmark pages establish evaluation totals only. Before training, freeze labeled train and validation manifests with image path, transcription, source, split and script where known. Group crops from the same source image together, audit cross-split duplicates, and verify vocabulary coverage and Unicode normalization on Indic examples.

**Completion.** Compare replayed CTC/GTC word accuracy against 76.80%/77.55% for Latin and 95.51%/95.53% for Indic. Reconcile discrepancies using sample counts, normalization and prediction logs. Begin the controlled runs once the data protocol and reference are documented.

# Runs 1 through 4 · Measure the Tier 1 changes

Implement independent configuration switches for the SE stem and 2D positional embeddings. Verify feature shapes and active parameters with each switch combination. Keep JM, four-expert top-1 routing, SDM, decoders and loss settings fixed. Train each configuration from the same eligible initial weights with a recorded initialization rule for new parameters. Preserve the reference language-training regime across all four runs.

| Run | Implementation | Dataset and comparison |
| --- | --- | --- |
| 1 · Base | Original stem, 2D embeddings off. Train and save the validation-selected checkpoint. | Frozen train and validation manifests from Run 0. Establish Latin and per-script Indic validation scores. |
| 2 · SE only | Enable channel reweighting in the stem. Keep embeddings off. | Repeat Run 1 with identical data, sampler and seed. Compare with Run 1 to estimate the SE effect. |
| 3 · Position only | Use the original stem and enable 2D embeddings. Check positional indexing at every supported input width. | Repeat Run 1 on the same examples. Compare with Run 1 and examine validation errors on curved or perspective text where labeled. |
| 4 · Combined | Enable both additions. Train under the same recipe as Runs 1–3. | Compare against each single-change run on paired validation images. Compare with Run 0 only where checkpoint and data protocols align. |

**Decision.** Hold optimizer, update count, image size, augmentations, batch size and checkpoint-selection rule fixed. Record CTC and GTC word accuracy, NED, parameter count and inference time. Report Latin and Indic separately, with per-script counts and scores. On each suite, the interaction in accuracy points is Run 4 − Run 2 − Run 3 + Run 1. Repeat the base and leading configuration with at least two additional matched seeds before treating a small gain as reproducible.

# Run 5 · Test agent-conditioned routing

**Implementation.** Start from the selected Tier 1 design. Trace the current router inputs and document what the proposed agent signal represents, where it comes from and whether it exists at inference. Compare the current router with conditioning enabled versus disabled using the same expert count, top-1 selection and training budget. If conditioning already exists, use the disabled path as the control.

**Datasets and decision.** Use the frozen training and validation splits. Keep script labels available for analysis and exclude ground-truth script IDs from inference unless the intended deployment supplies them. Log expert selection frequencies by script, validation accuracy and latency. Advance conditioning if its gain repeats across seeds and any script-level regressions are acceptable for the intended application.

# Run 6 · Isolate self-distillation

**Implementation.** Inspect SDM and the loss code. Record the teacher and student outputs, vocabulary alignment, gradient detachment, temperature and loss weight. Run a matched pair on the selected router with distillation weight zero and with the configured nonzero weight. Preserve all supervised decoder losses. Verify that the student receives gradients and identify which branches execute at inference.

**Datasets and decision.** Train both variants using the same labeled crops. Select the weight on validation and compare exact-word accuracy and NED for each decoder, broken down by script. Advance the student if the intended deployment decoder benefits consistently at its measured inference cost.

# Run 7 · Lock the model and evaluate deployment

**Recognition.** Freeze the checkpoint, decoder and normalization rules before final evaluation. Score the locked Latin and Indic manifests, reporting CUTE80 and SVTP individually and combined, and IndicSTR12 by script and in aggregate. Save paired predictions for the control and finalist, with counts of corrected and newly introduced errors. Disclose any prior use of these suites for model selection.

**Edge implementation and data.** Export the selected inference path and compare its decoded strings to the original runtime on identical validation crops. On the target Jetson, record model, power mode, precision, input size, runtime and warm-up. Measure batch-one median and p95 recognition latency separately from batched throughput. For the eyewear concept, collect a separate camera sequence with transcriptions across scripts, lighting and viewing angles. Measure capture-to-audio time on that sequence once detection and speech output are integrated.

**Run record.** Store the code revision, configuration, checkpoint hash, manifest hashes, seed, hardware, raw predictions, timing log and metrics together for every run. The final comparison should identify which change earned its place in the deployed model and on which data.

[Model architecture](https://chatgpt.com/space/page_55f19cfb19448191ae181dd78b476271) · [Reported benchmark results](https://chatgpt.com/space/page_6dd86b27f83c8191ba86c3ef0ba38e2e)

## Run 0 reconciliation and Run 1 implementation — 9 December 2026

The user-provided replay record identifies baseline `replacement-8162eded8bb3-54d2de5c`. Inference completed, but historical code/vocabulary/data provenance and scene grouping were not fully recovered. The manifest-exclusion log was empty. Five label-encoding exclusions explain the evaluated totals of 932 Latin and 23,906 Indic samples: `CUTE80:000000235` contains only `à`, absent from the vocabulary; Indic IDs `000001669`, `000002665`, `000008137` and `000008922` have supported-character lengths 26, 31, 30 and 26, exceeding the configured limit of 25. These findings reconcile the exclusions, not the entire historical replay. Legacy sample replacement is a possible explanation for the published totals, not a verified reconstruction of the old prediction stream.

Run 1 is the base ablation: original stem, SE off, 2D positional embeddings off, with JM, four-expert top-1 MoE, SDM and both decoders retained. `AMSTR_Run1_Local.ipynb` implements a new seeded, fresh-initialization protocol rather than loading the Tier 1 checkpoint that already saw the Indic holdouts. It freezes groups connected by known scene IDs or identical pixel hashes, protects the Latin benchmark and upstream Indic test groups, preserves upstream Indic validation groups, and hashes 2% of remaining groups into validation. Conflicting duplicate labels are quarantined. Empty, overlength and out-of-vocabulary labels are explicitly excluded without changing their references.

Missing scene IDs leave the default run exploratory and crop-grouped, not certified scene-disjoint. An optional strict scene-metadata requirement blocks training when grouping is incomplete. The inherited pooled-data vocabulary remains a disclosed fixed experimental vocabulary. Run 0 is not retroactively marked fully recovered. Default Run 1 settings are 10,000 updates, batch 16 with approximately 60/40 Latin/Indic sampling, AdamW at 0.00065, and validation selection by the mean Latin/Indic CTC accuracy. Test evaluation is disabled by default. This new recipe must be held fixed across Runs 1–4; comparisons to the old in-sample Indic scores are not controlled ablations.

The repository record is `docs/AMSTR_Run0_Reconciliation_and_Run1.md`; the notebook embeds setup, data preparation, training, resume, validation, prediction logs and export.
