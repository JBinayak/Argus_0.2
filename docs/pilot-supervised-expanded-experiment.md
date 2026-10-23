# Fixed supervised probe with expanded development data

The fixed follow-up completed and was verified on October 13, 2026. Its selected head recognizes **23/62 training clips (37.10%) and 0/19 development-validation clips**. On the same validation inputs, the previous selected head and current-training-majority baseline each recognize **4/19 (21.05%)**. The new head fails every part of the frozen development-signal gate and remains a diagnostic artifact. PAHO remains reserved and unscored.

This experiment trains a fresh nine-class linear head on the combined approved releases while keeping the encoder frozen. The [plan](../data/experiments/pilot-supervised-expanded-v1/plan.json) and [launch checksums](../data/experiments/pilot-supervised-expanded-v1/launch.json) were fixed before fitting. The [run record](../data/experiments/pilot-supervised-expanded-v1/run.json) preserves the completed execution and decision.

## Fixed controls

The experiment keeps the [first probe's](pilot-supervised-experiment.md) V-JEPA 2.1 ViT-B/16 checkpoint, upstream source revision, 16 distinct endpoint-inclusive samples, 384 × 384 aspect-preserving bilinear fit, ImageNet normalization and mean/std token pooling. Feature standardization and class weights use the 62 training clips only. The optimizer remains full-batch AdamW, learning rate 0.003, weight decay 0.01, seed 17 and 250 epochs. The lowest unweighted validation cross entropy selects the checkpoint; exact ties retain the earliest trained epoch. There is no hyperparameter search.

The [original train/validation archive](pilot-text-clean-dataset.md) and [expansion archive](pilot-dataset-expansion.md) are checked against fixed SHA-256 hashes, then extracted into a separate experiment directory on Hopper. Their metadata, manifests, approvals, role locks and native-frame audits are verified before feature extraction. WHO, Johns Hopkins and METC remain training sources; Safe Hands and PSKUS remain validation sources. The loader rejects reserved-test inputs, role changes, duplicate IDs, source/group leakage, unapproved targets and changed validation coverage.

The previous selected head is pinned by checksum and evaluated on the same newly extracted frozen features for all 19 validation clips, using its original training-only normalization. The current-training-majority classifier is a second baseline. The initial untrained head is reported separately. This provides a paired comparison on common inputs; the development examples have already been inspected, and Safe Hands also selected the previous checkpoint.

## Decision rule and limits

The predeclared development-signal gate requires the selected head to beat both baselines in validation correct count and macro F1 over represented classes, and recognize at least one example in every represented validation class. Passing would support further development only; it cannot establish teacher adoption, deployment readiness or complete handwashing assessment.

Validation contains palm rubbing (5), dorsum rubbing (4), interlaced palm rubbing (1), finger-back rubbing (4) and thumb rubbing (5). Fingertips, drying, water contact and insufficient visibility have no validation support. Counts and per-class results must accompany overall percentages. Results are also grouped by source and recording episode, with an equally weighted episode-accuracy mean.

The 62 training clips represent 25 recording episodes; validation has 13 episodes from two sources. Participant identities and participant independence remain unverified. Native expansion overlays and environmental cues remain in the pixels, and hospital/training cameras differ. The pretrained encoder's public-video exposure is unknown. No side, precise-boundary, duration or compliance supervision is added. Live C270 evaluation remains separate under metadata-only logging.

## Verified results

All 250 epochs completed; the fixed validation-loss rule selected **epoch 1**. The initial untrained head is reported separately and was ineligible for selection.

| Comparison | Correct / validation clips | Macro F1 over five represented classes |
| --- | ---: | ---: |
| New selected head | 0/19 | 0 |
| Previous selected head, same new inputs | 4/19 | 0.0800 |
| Current-training-majority baseline (`rub_dorsum`) | 4/19 | 0.0696 |
| Initial untrained head | 2/19 | 0.0686 |

The selected head scores 0/3 on Safe Hands and 0/16 on PSKUS. Its predictions are **17 drying and two insufficient visibility**, although all 19 targets are rubbing actions. The previous head scores 0/3 and 4/16 respectively: it predicts finger-back rubbing for every PSKUS clip, so its four hospital successes all belong to that class. None of these results establishes broad technique recognition. The equally weighted mean recording-episode accuracy is 0 for the new head and 0.2051 for the previous head.

| Loss / runtime check | Result |
| --- | ---: |
| Untrained training / validation cross entropy | 2.2835 / 2.2402 |
| Selected epoch 1 training / validation cross entropy | 2.0213 / 3.2286 |
| Final epoch 250 training / validation cross entropy | 0.000836 / 11.7657 |
| Selected-head training macro F1 over nine represented classes | 0.3977 |
| Trainable parameters | 13,833; encoder frozen |
| Trainer elapsed time, including media checks and feature extraction | 95.37 seconds |
| Peak allocated GPU memory | 538,042,368 bytes (0.501 GiB) |

Validation loss worsens from the first trained update while training loss approaches zero. This is consistent with overfitting and poor transfer across sources. The result does not isolate the contribution of optimization, rare-class weighting, global feature pooling, visible source cues, camera differences or residual label noise. Expanding these data with this fixed configuration did not improve development validation. Do not retrospectively select another epoch or alter the gate.

The [raw result](../data/evaluations/pilot-supervised-expanded-v1/result.json), [paired predictions](../data/evaluations/pilot-supervised-expanded-v1/predictions.json), [250-epoch history](../data/evaluations/pilot-supervised-expanded-v1/history.json) and [frozen controls](../data/evaluations/pilot-supervised-expanded-v1/frozen-experiment.json) preserve full class/source/episode support and scores. The first probe's 16/27 training result uses a smaller dataset and is not a paired training-accuracy comparison.

## Execution and verification

Execution used Hopper's existing VS Code terminal, Python 3.12.3, PyTorch 2.11.0+cu128, PyAV 18.1.0 and the RTX 5090. The launcher preserved the original dataset releases and experiment, reused the existing CUDA runtime and isolated dependencies, and created `~/argus-qwen/experiments/argus-supervised-expanded-v1/run-001/`. There was one fitting run and no hyperparameter search. An initial inline launch command was corrupted by native text entry and failed to parse before launching a job; short checksum/extraction commands and the unchanged file-based launcher then succeeded.

Hopper verified all 3,985 prepared frames from the two training/validation releases before feature extraction. Outputs retain frozen controls, all 81 input references, sampled native/input hashes, cached features, every epoch's losses, the selected head, paired predictions, source/episode metrics and a result checksum manifest. Four focused tests passed for combined-data guards, the gate and equally weighted episode reporting.

Hopper replay applies both the new and previous selected heads to the cached features, checks training-only normalization and reproduces all paired predictions and probabilities. Local verification recomputes checkpoint selection, metrics, cross entropy, baselines, source/episode summaries and the gate, then matches all 81 targets and 1,296 sampled native RGB hashes to the approved release audits. The original 30 sample plans, native RGB hashes and normalized-input hashes exactly match the first run. Encoder extraction ran once; no independent encoder rerun was performed. Local verification does not replay tensor checkpoints; the verification scopes are distinguished in the [verification report](../data/evaluations/pilot-supervised-expanded-v1-verification.json).

The downloaded [result ZIP](../outputs/experiments/pilot-supervised-expanded-v1-result.zip) and [checksum](../outputs/experiments/pilot-supervised-expanded-v1-result.zip.sha256) match Hopper: **669,465 bytes**, SHA-256 `19c95c8a2190403e5b1bb3e064cc0a510ba0a8ce7468e34dc641f2209b3e545d`. ZIP integrity, unique safe member names, all eight result-file hashes and the shipped source/plan checks pass. Result-manifest SHA-256: `43002f5b9763ad33df919f846d64d628774a49d3500fb512b4a46ee9f345d6c9`.

The [selected head](../outputs/experiments/pilot-supervised-expanded-v1-result/classifier.pt) and [cached features](../outputs/experiments/pilot-supervised-expanded-v1-result/features.pt) are saved locally and on Hopper, with model artifacts outside Git. New-video inference still needs the separately retained frozen encoder. Reproduce the local metadata/reference checks with:

```bash
cd /Users/binayakgurubacharya/git/Argus_0.2
python3 scripts/verify_pilot_expanded_result.py \
  outputs/experiments/pilot-supervised-expanded-v1-result \
  --base outputs/datasets/pilot-text-clean-v1-trainval.zip \
  --expansion outputs/datasets/pilot-expansion-v1-trainval.zip
```

Add `--replay --previous-head outputs/experiments/pilot-supervised-v1-result/classifier.pt` in a compatible PyTorch environment to reproduce both head comparisons from the saved cache.

## Decision

Retain both probes for diagnosis; the expanded head is not adopted. Before another fitting experiment, audit source-dependent features and the validation-loss increase after the first update using training data, and state a specific testable change with a new frozen plan. Continue obtaining directly reviewed examples for missing validation classes and sparse interlaced-palm training coverage. The existing development scores can guide research; they cannot serve as an untouched final benchmark. C270 evaluation remains separate, and PAHO stays reserved until the final evaluation plan is frozen.
