# AMSTR Run 0 reconciliation and Run 1 protocol

Recorded 9 December 2026. Run numbering follows the AMSTR Experiment and Dataset Plan, not the historical checkpoint directory names.

## Run 0 evidence and interpretation

The user executed the local Run 0 notebook on 8 December 2026 using the recovered Tier 1 checkpoint. The reported baseline ID is `replacement-8162eded8bb3-54d2de5c`. This denotes incomplete authentication of the original code, vocabulary and dataset versions, not substitution of the checkpoint file. The original result directory was `C:\Users\Dell\amstr_run0_local\results_20261208T163726Z_c49ff3`; it may subsequently have been moved.

The user supplied the completion report, the five evaluation exclusions, an empty manifest-exclusion log and a label diagnostic. Full prediction files and the complete result archive were not available for independent review here.

| Sample ID | Diagnostic supplied by the user | Exclusion cause |
| --- | --- | --- |
| CUTE80:000000235 | Label `à`; supported-character length 0 | No encodable characters in the checkpoint vocabulary |
| IndicSTR12:000001669 | Supported-character length 26 | Exceeds the configured 25-code-point limit |
| IndicSTR12:000002665 | Supported-character length 31 | Exceeds the configured 25-code-point limit |
| IndicSTR12:000008137 | Supported-character length 30 | Exceeds the configured 25-code-point limit |
| IndicSTR12:000008922 | Supported-character length 26 | Exceeds the configured 25-code-point limit; displayed transcription was truncated |

These exclusions explain why evaluation covered 932 of 933 Latin images and 23,906 of 23,910 Indic images. Images and labels passed manifest reading; exclusion occurred during label encoding. Unicode code points, including combining marks, are counted rather than visual glyphs.

The replay's reported CTC/GTC accuracies were approximately 76.93%/77.47% on Latin and 95.50%/95.54% on Indic. Their differences from the historical values remain part of the record. The legacy loader can recursively substitute other samples for rejected images, and the legacy ratio sampler can duplicate samples. These are plausible explanations for historical counts but cannot establish which samples were actually scored without the original logs.

Keep the recovered checkpoint vocabulary and length limit unchanged for Run 0. Adding a vocabulary entry changes decoder indexing or dimensions; changing the length limit changes the evaluation protocol. Preserve original completion.json as evidence; the five exclusions are now reconciled in this document rather than silently deleting historical blockers.

Historical Indic images were used for both training and evaluation. CUTE80/SVTP were used as validation/model-selection data. Neither result should be presented as a new untouched test. Original code revision, ordered vocabulary provenance, historical dataset commits and scene-image grouping remain unresolved. Run 0's unconditional overlap blocker is not a training failure; the new protocol below addresses what can be addressed and labels remaining limitations.

## Run 1 implementation

`AMSTR_Run1_Local.ipynb` is a self-contained local notebook. Its embedded `tools/run1_pipeline.py` implements data preparation, training, validation, resume and export. `tools/build_run1_notebook.py` rebuilds the notebook when the runner changes.

Run 1 uses the original patch stem, with `use_se_stem=False`, `use_2d_pos_embed=False` and `use_pos_embed=False`. JM, four-expert top-1 MoE, SDM, RCTC and SMTR remain enabled with the recovered loss settings. It starts from fresh seeded random weights, never the Tier 1 checkpoint that already saw all Indic splits. `initial.pth` records these weights. For Runs 2–4, shared weights must be copied from this initialization with an explicit mapping for changed stem names, and new parameters initialized under the same recorded rule. Those subsequent runs are not implemented by this notebook.

This is a new controlled pilot recipe, not an exact continuation of the historical training run:

| Setting | Default |
| --- | --- |
| Seed / split seed | 48 / 48 |
| Update budget | 10,000 |
| Batch size | 16, rounded 60% Latin and 40% Indic |
| Optimizer | AdamW; LR 0.00065; weight decay 0.05 except bias/1D parameters |
| Scheduler | OneCycle; 10% warmup, minimum two warmup steps for tiny test budgets |
| Gradient clipping | Norm 5 |
| Augmentation / resizing | Recovered PARSeq PIL augmentation and ratio-dependent TV resize |
| Loss | Recovered CTC, SMTR, SDM and MoE weights |
| Validation / checkpoint interval | Every 1,000 / 100 updates; also at the final update |
| Selection | Mean of Latin and Indic validation CTC accuracies |
| Test evaluation | Off by default |

Every batch samples one shared aspect-ratio bucket and both domains with replacement. The ratio probabilities follow the Latin training pool. Training fails with a report if a populated ratio bucket lacks the other domain, rather than silently dropping it. This sampling and update-budget definition differs from the old epoch-based sampler and must remain fixed across the new ablations.

If augmentation rotates a crop beyond its assigned ratio bucket's resize check, the same image is retried without augmentation and recorded in `augmentation_fallbacks.jsonl`. No unrelated sample is substituted. Other transform failures stop the run. Integer training targets are explicitly converted to int64 for Windows compatibility with SMTR cross-entropy.

## Frozen data protocol

1. Read Run 0's hashed training and evaluation manifests and ordered vocabulary. Rebase image locators if the data cache was moved. Verify each included image's bytes against its Run 0 hash. Missing datasets can be downloaded at the recorded Hugging Face commits; Indic reconstruction preserves the original packing order and rules.
2. Reject empty, overlength and any out-of-vocabulary labels explicitly. Do not silently strip unsupported characters or apply Unicode normalization. Preserve references and reasons in `data_exclusions.jsonl`. This stricter rule is an intentional change from the legacy encoder.
3. Connect identical pixel hashes and all known common source-image IDs transitively. Conflicting labels on identical pixels quarantine the entire connected group.
4. Protect all CUTE80/SVTP groups and upstream Indic test groups as test. Preserve upstream Indic validation groups. Allocate 2% of remaining groups to validation by a fixed seeded hash. If a group spans roles, priority is test, then validation, then train. Thus no known group or exact duplicate crosses splits.
5. Save train, validation, test and quarantine manifests, hashes and `frozen.json`. Reuse them on resume and reject changed split settings.

When source-image IDs are absent, groups fall back to exact pixel hashes. This cannot detect different crops of the same scene, re-encoded/resized near-duplicates with changed pixels, or undocumented original-image relationships. The default run is explicitly **exploratory crop-grouped**. Set `REQUIRE_SCENE_GROUPS=True` to require complete scene IDs before training, and provide `GROUP_METADATA` JSONL entries with `sample_id` and globally unique `source_image_id` values. Do not claim scene-disjoint generalization from the default run.

The inherited vocabulary was constructed from pooled historical labels, including future holdouts. It is retained as a fixed experimental vocabulary for decoder consistency, with that provenance disclosed. A strictly training-only vocabulary would require a separately versioned experiment. CUTE80/SVTP also remain historically observed benchmarks even though they are not used for selection in this run.

## Running locally

Select any existing notebook Python kernel with pip. Set `RUN0_RESULTS` to the folder containing the completed Run 0 manifests, configuration and vocabulary. Leave `DATA_ROOT` blank when the data directory is beside the results folder; otherwise provide its current location. No checkpoint input is required. The default `WORK` is `amstr_run1_local` under the notebook's current working directory, and the notebook prints every resolved path.

Use `MODE='prepare'` for preparation only, `MODE='smoke'` for two real-data optimizer updates, or `MODE='train'` for the configured budget. Keep the same `RUN_NAME` and `RESUME=True` to continue. Use a new run name when changing model, data, budget, seed or optimizer settings. Interrupting stops the worker; its atomic `latest.pth` retains model/optimizer/scheduler/scaler state. Changing the notebook runner also invalidates old resumes by design.

Outputs include `initial.pth`, `latest.pth`, validation-selected `best.pth`, training logs, validation history, per-image predictions, per-domain/per-script metrics, timing, settings, package versions and a ZIP archive. Checkpoint loading for resume is strict. Fresh initialization is explicit. Test metrics are never used for checkpoint selection.

## Validation

Validation uses a small synthetic multilingual LMDB fixture and the actual full-size Run 1 model. It exercises data grouping, augmentation, forward/backward loss computation, optimizer updates, per-image validation, checkpoint saving and strict resume. It compares resumed and uninterrupted training weights and checks all eight supported resize shapes. No full training job or real-dataset benchmark is executed during development. The final smoke-test evidence is recorded in `docs/AMSTR_Run1_Test_Record.json`.
