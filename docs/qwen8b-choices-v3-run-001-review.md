# Qwen8B choices v3: verified run 001

Verified October 22, 2026. The selected epoch-6 adapter recognizes **24/57 development-validation clips (42.1%), macro F1 0.51749**. Its paired untouched base recognizes 12/57 and training-majority 11/57. This improves the recorded v2 result of 16/57, but the prompt, objective, inference protocol, epoch budget and selection rule changed together. This comparison does not isolate the cause of improvement.

The frozen gate still fails because finger-back rubbing remains 0/8. Training accuracy reaches 118/137 (86.1%), including 17/22 finger-back examples. The gap indicates a substantial transfer problem. Six of the eight finger-back validation examples become interlaced-palm rubbing, one becomes fingertip rubbing and one becomes thumb rubbing. More optimization alone is not established as the solution.

| Action | V2 validation | V3 validation | V3 training |
| --- | ---: | ---: | ---: |
| Dry hands | 1/1 | 1/1 | 1/1 |
| Insufficient visibility | 3/3 | 3/3 | 4/4 |
| Dorsum | 2/11 | 7/11 | 25/28 |
| Finger backs | 0/8 | 0/8 | 17/22 |
| Fingertips | 3/6 | 2/6 | 22/22 |
| Interlaced palms | 0/6 | 4/6 | 4/10 |
| Palms | 5/10 | 4/10 | 20/22 |
| Thumb | 2/11 | 2/11 | 23/25 |
| Water contact | 0/1 | 1/1 | 2/3 |

The original-19 cohort scores 8/19, matching v1's count and improving v2's 5/19. The added-38 cohort scores 16/38. Relative to v2 on all 57, thirteen previously wrong clips become correct and five previously correct clips regress. Source collections score PSKUS 21/52, Safe Hands 1/3 and CDC 2/2. The tiny CDC/control subsets and repeated people remain limitations.

## Checkpoint selection and verification

The frozen rule prioritizes macro F1. Epoch 5 recognizes 25/57 with macro F1 0.49118; epoch 6 recognizes 24/57 with macro F1 0.51749, so epoch 6 is correctly selected. All six updates produce distinct adapter artifacts. Training takes 887.31 seconds and peaks at 13.12 GiB reserved GPU memory. All adapters contain 504 finite tensors / 21,823,488 parameters.

The downloaded ZIP passes SHA-256 and CRC checks. Every snapshot and stage file matches its manifest. Local verification recomputes every epoch, base, selected and training prediction from the saved nine-logit vectors, stable cross entropy, macro F1, selection, baselines, cohorts, source/performance metrics and acceptance. Local and Hopper CPU checks agree on all 194 input/token hashes, preserving reviewed pixels and exact native timestamps.

A **fresh GPU process** reloads the selected adapter and exactly reproduces all 57 nine-logit vectors (maximum absolute difference 0). The v2 diagnostic also replays all previously saved validation predictions and verifies the 52/137 training-fit result. The local verifier checks pretrained-shard records against the smoke stage; the 8B base weights are held on Hopper and are not independently rehashed locally.

- Frozen protocol: [qwen8b-choices-v3.md](qwen8b-choices-v3.md).
- Verification: `data/evaluations/qwen8b-choices-v3-run-001-verification.json`.
- Result root: `outputs/experiments/qwen8b-refinement-v3/`.
- Selected adapter SHA-256: `899db2fa5ce521118f6f6e481e8a14cf8f6a75d28b6a65a708e29ee942fc0ac4`.
- Archive SHA-256: `79ec554bb1fc4b1de2dbb56c4b4edd4426362db996a92706ed17ea66274c3d2c`.

These results use argmax over nine option logits, not free generation. Repeated use of development validation affects generalization claims. PAHO remains reserved and unopened; no live camera recording, deployment or automatic-label approval is implied. The next bounded trial compares language-only continuation with added visual-attention LoRA using the same incumbent and training budget.
