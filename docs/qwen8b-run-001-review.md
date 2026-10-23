# Qwen8B run-001: verified artifacts and development scores

Verified October 20, 2026 after the complete smoke/training run was copied from Hopper. All listed result checksums pass, saved prediction scoring reproduces both Hopper reports, and the selected adapter exactly matches epoch 3. Development validation remains **8/19 correct (42.11%)**, versus **3/19 (15.79%)** for the paired untouched model and **4/19 (21.05%)** for the training-majority baseline. The adapter fails the frozen acceptance gate because finger-back and interlaced-palm rubbing still have zero correct examples.

The [verification report](../data/evaluations/qwen8b-lora-v1-run-001-verification.json) retains full class/source/episode metrics, artifact hashes, model revision, runtime, memory and verification scope. It supersedes the provisional status of the [terminal review](qwen8b-run-001-terminal-review.md), whose prediction calculations match exactly. The [selected adapter](../outputs/experiments/qwen8b-lora-v1-run-001/training/selected-adapter/adapter_model.safetensors) is preserved locally, along with all three epoch checkpoints and the disposable smoke adapter. It requires the pinned base model for inference.

## What is verified

The original transfer packet matches its preparation checksum and frozen plan. Runtime records bind smoke and training to that same launch manifest, prepared-data manifest and plan hash. Local verification rechecks the prepared PNGs, class support and locked performance/source roles. PAHO is not accessed.

Both smoke and training result manifests have exactly their listed files, and every file hash matches. All five saved adapter files contain only the expected language-model LoRA tensors: 504 finite tensors totaling 21,823,488 parameters per adapter. Their rank, alpha, dropout, target-module pattern and base revision match the plan. All three epoch adapters differ, and the selected adapter's SHA-256 equals epoch 3:

`3fb9ca68099ab052774e57678e0f63b6080c69edb3a65fa3fac5c4873d978e37`

The smoke and training records agree on the base revision and trainer-recorded four-shard weight hashes. The smoke completed before the training process started; its stress example is training-only. Its recorded saved/reloaded answer loss is identical at **0.1428626031**. This is a check of the saved smoke record and artifacts, not a new local replay of the GPU smoke.

Raw saved responses match all 38 printed log responses. Recomputed metrics exactly equal both `training/metrics.json` and `rescored-metrics.json`, including all class/source/episode breakdowns and gate checks. Recorded checkpoint selection is correct against every saved validation loss, including the untouched base:

| Epoch | Mean training answer loss | Mean validation answer loss |
| --- | ---: | ---: |
| 0, untouched base | — | 1.370057 |
| 1 | 0.771905 | 0.784437 |
| 2 | 0.364300 | 0.392322 |
| 3, selected | 0.287728 | 0.340530 |

There were 24 optimizer updates. The trainer-selected epoch-3 checkpoint is byte-identical to the saved selected adapter. The trainer code checks selected-adapter validation-loss replay before generation; local verification does not rerun that inference.

## Result and implications

| Action | Base correct / support | Selected correct / support |
| --- | ---: | ---: |
| Palm rubbing | 3/5 | 2/5 |
| Dorsum rubbing | 0/4 | 4/4 |
| Interlaced palm rubbing | 0/1 | 0/1 |
| Finger-back rubbing | 0/4 | 0/4 |
| Thumb rubbing | 0/5 | 2/5 |

Supported-class macro F1 rises from **0.0667** to **0.3263**, above the majority baseline's **0.0696**. Safe Hands improves from 1/3 to 2/3; PSKUS from 2/16 to 6/16. The equally weighted recording-episode accuracy is **0.4103** for the selected adapter. Dorsum and thumb recognition improve, while palm recognition regresses. Three palm examples become fingertip rubbing. The selected model never emits finger-back or interlaced-palm labels.

This establishes that the adapter experiment executes on the 5090 and improves this development comparison. It does not establish reliable technique recognition, unseen-source generalization, teacher adoption or deployment readiness. Validation has no actual fingertip, drying, water-contact or insufficient-visibility targets, and those abilities remain untested. Source overlays, camera differences, limited data and unverified participant independence remain confounds. The vision encoder was frozen; only language attention/MLP adapters were trained.

## Runtime and limits

Training used Python 3.12.3, Torch 2.11.0+cu128, Transformers 4.57.6, PEFT 0.17.1 and bitsandbytes 0.50.2 on the RTX 5090. The recorded training process lasts **225.45 seconds**, including model loading, validation, generation, checkpointing and score calculation. The initial base download and separate smoke are outside this duration. Training peak allocated/reserved GPU memory is **14.49 / 17.05 GiB**. These are PyTorch allocator measurements for this exact training experiment; they are not total system GPU memory, live inference latency or Jetson deployment measurements.

The full pretrained 8B base weights were not downloaded or rehashed locally. No 8B inference, teacher-forced loss or GPU smoke was independently replayed on the Mac. The run's manifests provide transfer-integrity checks; they are not an external attestation of execution. These limits are retained in the machine-readable verification report.

Preserve run-001 and the frozen acceptance rule. The next preparation should add reviewed, independent examples of the confused techniques, especially interlaced-palm training coverage, and fill missing validation classes under a new release. Reusing the same development validation for further selection remains development work. Keep PAHO reserved.

Reproduce the local artifact/score verification without the 8B base weights:

```bash
.venv-qwen8b-prep/bin/python scripts/verify_qwen8b_result.py \
  --run outputs/experiments/qwen8b-lora-v1-run-001 \
  --data outputs/datasets/qwen8b-lora-v1 \
  --packet outputs/hopper/argus-qwen8b-v1.zip \
  --preparation data/experiments/qwen8b-lora-v1/preparation.json \
  --terminal-review data/evaluations/qwen8b-lora-v1-run-001-terminal-review.json \
  --output data/evaluations/qwen8b-lora-v1-run-001-verification.json
```
