# First supervised technique experiment

The first supervised run completed on Hopper on October 9, 2026 and was downloaded and verified on October 12. Its selected checkpoint recognizes **16/27 training clips (59.26%) and 0/3 development-validation clips**. Retain this run for diagnosis; it does not support adopting the classifier as a technique teacher or deployment model. The user authorized the fixed [plan](../data/experiments/pilot-supervised-v1/plan.json), which trains a nine-class linear classifier on frozen V-JEPA 2.1 ViT-B/16 features. This is a supervised feasibility probe, not video-backbone fine-tuning or deployment validation.

The [official V-JEPA repository](https://github.com/facebookresearch/vjepa2) provides the V-JEPA 2.1 base checkpoint and supports training probes on frozen video features. This experiment uses the official source at [commit 204698b](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812) and the official checkpoint URL, with strict encoder weight loading and file hashes. Its lightweight linear head is an Argus implementation, not Meta's attentive probe or a reproduction of their benchmark. Hopper's existing CUDA environment is retained; `timm==1.0.24` and `einops==0.8.1` are isolated in an experiment-specific package directory.

## Fixed inputs and selection rule

Only the approved [training/validation bundle](pilot-text-clean-dataset.md) is transferred: 27 WHO/Johns Hopkins training clips and three Safe Hands development-validation clips. The PAHO reserved-test archive remains local and is not accessed. The trainer rejects other performance roles, unapproved targets, unexpected release hashes and changed bundle manifests.

For each clip, 16 distinct native frames span the approved interior, including its endpoints. Each frame is fitted into a centered 384 × 384 black canvas with bilinear resizing and no crop or flip, followed by ImageNet mean/std normalization. Prepared source media are unchanged. The encoder receives pixels only, with no captions, evidence text, IDs, source clock, labels or procedure order as input features.

Final-layer token means and population standard deviations form a 1,536-dimensional feature vector. Feature standardization uses training clips only. A linear head learns nine action classes using inverse training class-frequency weighted cross entropy, full-batch AdamW, learning rate 0.003, weight decay 0.01, seed 17 and 250 epochs. The selected checkpoint has the lowest unweighted validation cross entropy; exact ties keep the earliest epoch. There is one fixed configuration and no hyperparameter search. The initial untrained head and a training-majority baseline are also reported.

The run freezes the actual trainer hash, input manifest, source release, upstream source hashes, checkpoint hash, runtime and plan before feature extraction or fitting. Outputs include the selected head, training-only normalization statistics, cached frozen features, exact frame/input audits, every epoch's losses, predictions, class-support-aware metrics and a checksum manifest. Four focused tests cover split/approval guards, distinct frame sampling, checkpoint selection and unsupported-class metric handling.

## Verified results

The single successful fitting run completed all 250 epochs. The fixed validation-loss rule selected **epoch 1**, the earliest trained checkpoint. It did not allow selecting the initial untrained head. There was no hyperparameter search or reserved-test scoring.

| Check | Result |
| --- | --- |
| Selected-checkpoint training | 16/27 correct; macro F1 over nine represented classes 0.6019 |
| Selected-checkpoint development validation | 0/3 correct; macro F1 over three represented classes 0 |
| Training-majority validation baseline | 0/3 correct (`insufficient_visibility`, first class in the frequency tie) |
| Initial untrained head, trainer-reported validation | 1/3 correct; cross entropy 2.7054 |
| Selected epoch 1 cross entropy | Training 1.0560; validation 3.5252 |
| Final epoch 250 cross entropy | Training 0.0000286; validation 11.0381 |
| Trainable parameters | 13,833; video encoder frozen |
| Total trainer elapsed time | 78.41 seconds, including media verification and feature extraction |
| Peak allocated GPU memory | 538,042,368 bytes (0.501 GiB); not a deployment-memory measurement |

Training loss falls while validation loss rises sharply. This is consistent with overfitting to the two training performances and poor transfer to Safe Hands; it does not isolate whether the main cause is limited examples, source/camera differences, feature pooling or optimization. The three Safe Hands failures at the selected checkpoint are:

| Clip | Approved target | Prediction | Target probability |
| --- | --- | --- | --- |
| `safe_hands-eval-001` | Palm rubbing | Fingertip rubbing | 0.0262 |
| `safe_hands-eval-002` | Interlaced palm rubbing | Drying hands | 0.0154 |
| `safe_hands-eval-003` | Thumb rubbing | Drying hands | 0.0632 |

The [raw result](../data/evaluations/pilot-supervised-v1/result.json), [predictions](../data/evaluations/pilot-supervised-v1/predictions.json), [250-epoch history](../data/evaluations/pilot-supervised-v1/history.json) and [frozen controls](../data/evaluations/pilot-supervised-v1/frozen-experiment.json) are preserved alongside the [run record](../data/experiments/pilot-supervised-v1/run.json).

## Verification and saved artifacts

The downloaded [result ZIP](../outputs/experiments/pilot-supervised-v1-result.zip) and [checksum](../outputs/experiments/pilot-supervised-v1-result.zip.sha256) match Hopper: `8fde3dd2d92abfda0f1b41a29951ca906e2a00a0187dd52c31f6cbe5cec59f60` (297,283 bytes). ZIP integrity, unique safe member names and all seven result-file hashes pass. The shipped trainer and plan match the local frozen launch; the final raw training-log report matches `result.json`.

Hopper replay independently applies the saved head and training-only normalization to cached features and reproduces all selected-checkpoint predictions and probabilities. Local verification recomputes metrics, cross entropy, checkpoint selection and the majority baseline, then matches all 30 targets and 480 sampled native RGB hashes to approved preparation records. It does not rerun the video encoder or independently regenerate normalized input pixels. Initial-head weights were not retained, so that comparison remains trainer-reported. See the [verification report](../data/evaluations/pilot-supervised-v1-verification.json).

The [selected classifier](../outputs/experiments/pilot-supervised-v1-result/classifier.pt) contains the linear head, normalization statistics, classes and frozen metadata; it needs the separately retained V-JEPA encoder for new video inference. The [feature cache](../outputs/experiments/pilot-supervised-v1-result/features.pt) supports replay without loading the encoder. The pretrained checkpoint stays on Hopper with SHA-256 `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`. Weights and generated artifacts remain outside Git.

Execution used the existing Hopper VS Code terminal. An earlier attempt failed during model import because `einops` was missing, before any fitting; its log is retained in the archive. Installing that isolated dependency enabled the one successful fitting run. Result verification was repaired by placing the unchanged trainer beside its verifier. Local checks can be reproduced with:

```bash
PYTHONPATH=scripts python3 scripts/verify_pilot_supervised_result.py outputs/experiments/pilot-supervised-v1-result
```

## Interpretation

Validation has only three clips, three represented classes and one performance, and it selects the checkpoint. Report correct counts alongside percentages; unsupported classes have no measured validation F1. Training performance measures fit to two demonstrations, not generalization. The public-video exposure of the pretrained encoder is unknown. These references provide no anatomical-side, precise-boundary, duration, bilateral-completion or compliance targets. Broader independent and C270-camera evaluation is still needed.

The [reviewed development expansion](pilot-dataset-expansion.md) adds 35 training and 16 validation clips, with native frames verified on both machines. WHO and Johns Hopkins stay in training, Safe Hands in development validation and PAHO reserved; entire METC and PSKUS collections receive training and validation roles respectively. Participant independence remains unverified. Combined coverage is 62 training and 19 validation clips, with fingertip and non-rubbing validation gaps still open. The [fixed follow-up probe](pilot-supervised-expanded-experiment.md) is now verified: its selected head scores 0/19, while this original head scores 4/19 on the same expanded validation inputs. Both remain diagnostic artifacts. Source-dependent features and optimization need investigation before another frozen experiment. Live C270 checks retain the metadata-only logging policy. Earlier Qwen/Gemini diagnostics used different inputs and tasks and are not a paired comparison against this run.
