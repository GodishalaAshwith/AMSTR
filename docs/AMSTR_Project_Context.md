# AMSTR project context

Updated 24 December 2026 from the local implementation and user-reported results.

AMSTR studies how changes to SVTRv2X affect Latin and Indic scene text recognition. The first controlled comparison isolates the effects of channel reweighting in the stem and 2D positional embeddings. The [experiment and dataset plan](AMSTR_Experiment_and_Dataset_Plan.md) defines Runs 0–7.

**Current priority — diagnose Run 1 before starting Run 2.** The [historical roadmap](SVTRv2X_Project_Roadmap_and_Status.md) and [older Run 2 log](Run2_Plan.md) call the combined model Run 2. In the current plan, Run 2 tests SE alone and Run 4 tests both changes. The historical checkpoint is the Run 0 reference.

## Evidence so far

| Stage | Observed outcome | Interpretation |
| --- | --- | --- |
| Run 0 replay | 932 Latin and 23,906 Indic crops scored. One unsupported label and four overlength labels excluded. | Historical data overlap and uncertain provenance limit comparison. See the [reconciliation and training protocol](AMSTR_Run0_Reconciliation_and_Run1.md). |
| Run 1 base | Seed 48, FP32, 10,000 updates from random initialization. Final batch loss 6.733. Both decoders scored zero word accuracy on both validation domains at step 10,000. | Training finished. Recognition remains unresolved. |
| Saved predictions | Both decoders returned empty strings for all 67,221 validation crops. | The runner re-evaluated the selected step 1,000 checkpoint after training. Tied scores kept the first checkpoint. The final checkpoint's raw outputs still need inspection. |

Run 1 uses the original stem with positional embeddings off. Jumble, four-expert top-1 routing, self-distillation and both decoders remain active. The frozen splits group identical crops. Missing scene IDs prevent certification of scene-level separation. Keep test data out of diagnosis and model selection.

## Resume the investigation

1. Preserve the completed folder `amstr_run1_local/run1_base_seed48_fp32_v2`, its sibling environment and cached source, and the Run 0 image data. The training artifacts live on the training machine.
2. Open [Run 1 diagnostics](../AMSTR_Run1_Diagnostics.ipynb) and verify the path under **1. Completed run folder**. The last reported blocker was VS Code kernel startup. The notebook uses the existing Run 1 environment for inference.
3. Inspect `run1_base_seed48_fp32_v2_diagnostic.json` beside the run folder. Check finite outputs and label round trips first. Compare CTC blank rates and GTC first-token end rates for both checkpoints under saved and batch statistics. The probe samples up to 96 crops. It cannot establish full validation accuracy.
4. Record findings here before committing to another training run. If the recipe changes, use a fresh run name and repeat the corrected baseline under the same conditions as later ablations. Preserve the original evidence.

## Repository entry points

- Run 0 recovery runs [locally](../AMSTR_Run0_Local.ipynb) or in the [reference notebook](../AMSTR_Run0_Reference_Recovery.ipynb).
- [Run 1 local](../AMSTR_Run1_Local.ipynb) embeds the [training pipeline](../tools/run1_pipeline.py). Rebuild with `python tools/build_run1_notebook.py` after editing the runner. Its hash participates in checkpoint compatibility.
- The [synthetic test record](AMSTR_Run1_Test_Record.json) covers pipeline execution. Real recognition quality requires validation measurements.
