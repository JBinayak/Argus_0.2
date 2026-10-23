# Qwen8B v2 run-001: verified results

Verified October 21, 2026 from the downloaded Hopper run. The paired scores remain **16/57 for the selected epoch-3 adapter, 12/57 for the untouched base and 11/57 for training-majority**. The fixed development gate fails: finger backs are 0/8, interlaced palms 0/6 and water contact 0/1. This verifies successful execution and its recorded results, not successful technique recognition or deployment readiness.

The [verification report](../data/evaluations/qwen8b-lora-v2-run-001-verification.json) checks result manifests, all adapter weights, recorded launch controls, epoch selection, saved/logged predictions and local score recomputation. It agrees with the [earlier transcript review](qwen8b-v2-run-001-terminal-review.md). PAHO remained unopened.

## Results

| Model | Correct / 57 | Accuracy | Nine-class macro F1 |
|---|---:|---:|---:|
| Untouched Qwen3-VL-8B | 12 | 21.05% | 0.2585 |
| Selected v2 adapter | 16 | 28.07% | 0.3601 |
| Training-majority (`rub_dorsum`) | 11 | 19.30% | 0.0359 |

| Validation cohort | Untouched base | Selected v2 | Training-majority |
|---|---:|---:|---:|
| Original 19 | 3/19 | 5/19 | 4/19 |
| Added 38 | 9/38 | 11/38 | 7/38 |

On the original 19 inputs, the verified v1 adapter got 8/19; v2 gets 5/19. This is evidence against treating v2 as a clear upgrade. V1 has not been evaluated on the full expanded 57-clip set, so no full-set v1-versus-v2 claim is supported. The experiments also select checkpoints with different validation sets; the original-subset regression does not isolate a causal effect of added training data.

| Action | Selected correct / support |
|---|---:|
| Palm rubbing | 5/10 |
| Dorsum rubbing | 2/11 |
| Interlaced palms | 0/6 |
| Finger backs | 0/8 |
| Thumb rubbing | 2/11 |
| Fingertips | 3/6 |
| Water contact | 0/1 |
| Drying | 1/1 |
| Insufficient visibility | 3/3 |

The adapter predicts fingertips on 25/57 clips; only three of these predictions are correct. It never predicts finger backs, and its ten interlaced-palm predictions are all wrong. Rubbing-only accuracy is 12/52. Drying and empty-sink controls contribute perfect class F1 on narrow, tiny samples; these scores do not establish broad drying or occlusion robustness. Repeated backgrounds, scene cues and unverified participant independence remain limitations.

## Execution and verification

All smoke/training manifest files match their recorded SHA-256 values. The launch ZIP, packet/data/plan checksums and recorded runtime match the fixed v2 preparation. The recorded four base-shard hashes match those in the verified v1 run. Both stages record the pinned RTX 5090/CUDA 12.8 environment and identical model/trainable-parameter records.

The smoke, three epoch adapters and selected adapter contain 504 finite language-only LoRA tensors each, totaling 21,823,488 parameters per adapter. Their configs match the frozen rank/alpha/dropout/target settings. Epoch adapters differ from each other; the selected adapter is byte-identical to epoch 3. The result records show the disposable training-only smoke completing before the fresh training launch. Its recorded saved/reloaded losses both equal 0.11922844499349594. This parity measurement is checked for consistency, not independently executed again locally.

| Epoch | Mean training answer loss | Mean validation answer loss |
|---|---:|---:|
| Untouched base (0) | — | 1.112571 |
| 1 | 0.519667 | 0.339877 |
| 2 | 0.279773 | 0.334830 |
| 3 | 0.250031 | **0.314227** |

Epoch 3 is the minimum validation-loss entry including epoch zero, as required. All 54 optimizer updates (18 per epoch), finite printed losses/gradient norms and epoch summaries agree with the saved records. Lower answer-token loss is not classification accuracy and does not remove the observed label confusions.

Training took **524.20 seconds (8 minutes 44 seconds)**, including its base evaluation and selected-model predictions. Peak training memory was **14.49 GiB allocated / 17.05 GiB reserved**. The two JSON metric files are identical to independent local scoring, including the 19/38 cohorts and class/source/performance breakdowns. Downloaded prediction IDs and responses also match all 114 predictions retained from the user transcript.

The verifier does not download/re-hash the full 8B base weights locally, replay model inference, reconstruct every optimizer update or independently replay the GPU smoke. It verifies the supplied artifacts and recorded controls against the frozen preparation. Corrupted/extra/missing result files and non-finite/foreign adapter tensors are covered by focused rejection tests. The original v1 packet and result files remain intact.

## Reproduce and preserve

Downloaded result root: `outputs/experiments/qwen8b-lora-v2-run-001/`. The selected adapter is under `training/selected-adapter/`; inference also requires the pinned base model. Keep the full run, including every epoch, both prediction sets, smoke records and logs.

```bash
PYTHONPATH=scripts .venv-qwen8b-prep/bin/python scripts/verify_qwen8b_v2_result.py \
  --run outputs/experiments/qwen8b-lora-v2-run-001 \
  --data outputs/datasets/qwen8b-reviewed-v2 \
  --packet outputs/hopper/argus-qwen8b-v2.zip \
  --preparation data/experiments/qwen8b-lora-v2/preparation.json \
  --terminal-review data/evaluations/qwen8b-lora-v2-run-001-terminal-review.json \
  --output data/evaluations/qwen8b-lora-v2-run-001-verification.json
```

Preserve v2 as a failed-gate development experiment. Diagnose the dominant fingertip overprediction and unresolved finger-back/interlaced-palm distinctions before another frozen run; further epochs or more data alone are not established fixes by this result. Do not replace the application baseline or open PAHO for tuning.
