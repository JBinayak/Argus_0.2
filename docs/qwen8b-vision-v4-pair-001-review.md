# Qwen8B v4 paired run 001: verified results

Verified October 22, 2026. The visual-attention candidate selects continuation epoch 2 and recognizes **28/57 development-validation clips (49.1%), macro F1 0.57387**, versus the paired language-only control’s **27/57 (47.4%), macro F1 0.55030** and the v3 incumbent’s 24/57. The minimum frozen development gate passes. This is a small development gain, with one seed and repeated use of the same validation set.

The two selected arms differ on only two validation predictions: `x2-105` changes from incorrect thumb rubbing to correct finger-back rubbing; `edi-083` changes from thumb rubbing to fingertip rubbing and remains incorrect. Visual adaptation contributes **one additional correct clip** beyond language-only continuation, with no lost correct clips. Both arms recognize **127/137 training clips (92.7%)**, including 20/22 finger-back training clips. A large training/validation gap remains.

| Action | V3 incumbent | Language control | Visual candidate | Visual training |
| --- | ---: | ---: | ---: | ---: |
| Dry hands | 1/1 | 1/1 | 1/1 | 1/1 |
| Insufficient visibility | 3/3 | 3/3 | 3/3 | 4/4 |
| Dorsum | 7/11 | 9/11 | 9/11 | 27/28 |
| Finger backs | 0/8 | 0/8 | 1/8 | 20/22 |
| Fingertips | 2/6 | 2/6 | 2/6 | 22/22 |
| Interlaced palms | 4/6 | 2/6 | 2/6 | 5/10 |
| Palms | 4/10 | 4/10 | 4/10 | 21/22 |
| Thumb | 2/11 | 5/11 | 5/11 | 25/25 |
| Water contact | 1/1 | 1/1 | 1/1 | 2/3 |

Finger-back recognition is still **1/8**, fingertips 2/6 and interlaced palms 2/6. Passing the gate means every supported class has at least one correct prediction and the candidate beats both paired comparators; it does not establish reliable technique recognition. The single drying/water examples and three empty-sink negatives remain weak coverage.

Both arms score 11/19 on the original cohort. The visual candidate scores 17/38 on the added cohort, versus 16/38 for the control. Source collections score visual/control: CDC 2/2 and 2/2; PSKUS 24/52 and 23/52; Safe Hands 2/3 and 2/3. The original-19 count improves on v3’s 8/19 and v2’s 5/19, under the changed nine-choice protocol.

## Fixed comparison and checks

Both arms start from the exact verified v3 epoch-6 language adapter, with identical initial validation logits. Each receives three epochs / 54 updates, learning rate 1e-5, the same clip order and the unchanged 137/57 inputs, prompt and nine-choice loss/inference. The candidate additionally trains rank-8 visual-attention LoRA on `qkv` and `proj`; visual B matrices start at zero and all pretrained parameters stay frozen. Extra visual adapters consume extra dropout randomness, so this is one paired seed. See [the frozen v4 protocol](qwen8b-vision-v4.md).

Both arms correctly select continuation epoch 2 by macro F1. For vision, epochs 2 and 3 each recognize 28/57 but macro F1 falls from 0.57387 to 0.56318 in epoch 3. For the control, epoch 3 falls to 26/57 and macro F1 0.53965. All epoch weights are distinct; selected weights exactly match the chosen epoch.

| Arm | Train-stage elapsed | Peak reserved GPU memory | Adapter parameters | Saved tensors |
| --- | ---: | ---: | ---: | ---: |
| language | 493.08 s | 13.12 GiB | 21,823,488 | 504 |
| vision | 550.11 s | 13.14 GiB | 23,316,480 | 612 |

Every file in the downloaded snapshot matches its checksum; the archive passes SHA-256 and ZIP CRC checks. Every smoke/epoch/selected adapter is finite, has the exact approved parameter names/shapes, and contains no extra base parameters. Initial language tensors exactly match v3, and initial visual B tensors are zero. Both real GPU smoke tests pass finite/nonzero gradient and save/reload checks.

The local verifier recomputes all epoch/selected/training predictions and conditional cross entropy from saved nine-logit vectors, checkpoint selection, class/source/performance/cohort scores and the paired gate. Macro F1 was also independently recomputed from TP/FP/FN counts without the shared metric helper. Both selected adapters were reloaded in **fresh GPU processes** and reproduced every saved validation logit exactly. The pretrained shard records match the verified v3 run; the 8B shards are not independently rehashed locally.

## Saved candidate and practical limits

The best verified development adapter is `outputs/experiments/qwen8b-vision-v4/vision-train-001/selected-adapter/`. Its SHA-256 is `dd1b4628f1a35ef558d53d06680ad396b50b7591dcd204506cf97290b24479c2`. The complete pointer, exact prompt, class/option mapping and limitations are saved in `data/experiments/qwen8b-development-candidate.json`. Its inference protocol is argmax over the exact nine option-token logits; these scores do not describe free-generation behavior.

- Verification report: `data/evaluations/qwen8b-vision-v4-pair-001-verification.json`.
- Full result snapshot: `outputs/experiments/qwen8b-vision-v4/`.
- Archive SHA-256: `aa59011d782c3f3d6cb19d4b488f1a10dd2cdbede794d1c214e156f086b460de`.

Refinement helps on this development set, but 49.1% overall and 1/8 finger backs are insufficient for deployment. Preserve this candidate and prioritize reviewed, varied training examples of the remaining technique confusions across viewpoints and people before another training cycle; keep validation out of fitting. A separate evaluation is still required before adoption. PAHO remains reserved and unopened. No application deployment, camera recording or automatic-label approval occurred.
