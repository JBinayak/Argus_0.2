# Qwen8B v3: direct nine-choice refinement

Started October 21, 2026 through the already authenticated VS Code SSH terminal on Hopper. The previous v1/v2 inputs, code and results stay intact. This is a bounded development experiment; PAHO remains reserved and unopened.

## Diagnosis motivating the change

A fresh process loaded the verified v2 selected adapter, generated predictions for all 137 training clips and replayed all 57 validation clips. It reproduced every saved validation prediction. V2 recognizes only **52/137 training clips** (37.96%; macro F1 0.4125), including **0/22 finger backs, 0/10 interlaced palms and 0/3 water contact**. Validation remains 16/57. This shows poor training-set fit as well as a source-generalization problem; it does not prove why fitting failed.

The new hypothesis is that a direct class-decision objective is more useful than mean loss over multi-token action names plus an end token. The old loss can improve without producing a correct full action name. The v3 experiment tests a different classification protocol; it does not establish that answer-token overlap caused v2's errors.

## Fixed experiment

- Same reviewed 137/57 data, sixteen RGB frames at 576 × 320, and exact native presentation times. Every normalized pixel tensor must match the v2 review report. No source names, target action, recording order or absolute time enter the input.
- Same pinned Qwen3-VL-8B base revision, NF4/BF16 quantization, frozen vision, language-only rank-8 LoRA (alpha 16, dropout 0.05), AdamW learning rate 2e-5, weight decay 0.01, accumulation eight, clipping 1.0 and seed 17. Start with fresh adapters rather than continuing v2.
- The constant prompt retains all nine action definitions and maps A–I to the nine classes. Each code must be one distinct, stable answer token in the actual tokenizer; the pinned IDs are 32–40.
- Cross entropy is calculated over the nine option logits at the final prompt position. It excludes action-name tokens and EOS. Inference uses argmax over those same nine logits, rather than free generation. These are conditional classification scores, not calibrated clinical confidence.
- Six epochs, 18 optimizer updates per epoch (108 total), with no class weighting or resampling. Cache the prepared CPU inputs on Hopper; no extra model or data downloads are needed.
- Select the highest validation macro F1, then correct count, then lowest nine-choice loss; ties retain the earlier epoch. Include the untouched base as epoch zero. Save all checkpoints and raw class logits. Report original-19 and added-38 cohorts separately, plus source/performance/class breakdowns.
- Repeat the existing gate: adapter selected, beat paired base and training-majority in correct count and macro F1, and at least one correct in each supported class. The 1-clip water/drying and 3-clip empty-sink controls remain weak evidence even if this gate passes.

The prompt, objective, epoch budget, scoring protocol and selection rule differ from v2. Any gain is a result of this combined refinement; it is not an isolated causal estimate for one change. Repeated use of these 57 development clips is explicitly development tuning, not an untouched generalization test.

## Implementation and checks

`scripts/refine_qwen8b_choices.py` contains the frozen experiment, choice encoding, training-only GPU smoke, training loop, checkpoint replay and complete output records. It imports the verified v2 runtime/model loader without changing it. `logits_to_keep=1` avoids computing vocabulary logits at unused prompt positions.

Three CPU tests check single-token option stability, selection ordering and an actual tiny Qwen video/LoRA backward-update-save-reload cycle. Every one of the 194 real inputs then passes the local CPU check against the reviewed normalized pixels. Hopper repeats that CPU check and runs a disposable smoke in a separate process; training requires matching code/plan hashes and starts from fresh weights after smoke exits.

Local metadata: `data/experiments/qwen8b-choices-v3/`. Local CPU check: `outputs/experiments/qwen8b-choices-v3-local-cpu-001/`. Remote root: `~/argus-qwen/experiments/qwen8b-refinement-v3/`, containing `diagnostic-001/`, `cpu-001/`, `smoke-001/`, `run-001/` and logs. The job uses `nohup`, so its work is not tied to the terminal remaining foreground.

The independent verifier in `scripts/verify_qwen8b_choices_result.py` reconstructs predictions and stable cross entropy from every stored nine-logit vector, checks all epoch/selected/majority scores and cohorts, recomputes checkpoint selection, and verifies result manifests and finite adapter weights. Its tests reject wrong argmax responses, duplicate/foreign IDs and non-finite logits.

## Status

Completed, downloaded and verified on October 22. Epoch 6 is correctly selected by macro F1: **24/57 (42.1%), macro F1 0.51749**, versus the paired base's 12/57 and majority's 11/57. Epoch 5 has a higher correct count (25/57) but lower macro F1 (0.49118); the frozen rule selects epoch 6. Training accuracy is **118/137 (86.1%)**. Original-19 performance is 8/19 and added-38 performance is 16/38.

The gate still fails: finger backs are **0/8** validation despite **17/22** training. Interlaced palms improve to 4/6 and the single water-contact clip is correct. This is development evidence of improvement under the new nine-choice protocol, with a substantial training/validation gap.

All epoch/selected adapters, stage manifests, the transfer ZIP, all saved logits and derived scores were independently checked locally. A fresh GPU process reloads the selected adapter and exactly reproduces all 57 nine-logit vectors. See [the run review](qwen8b-choices-v3-run-001-review.md) and `data/evaluations/qwen8b-choices-v3-run-001-verification.json`. PAHO remains reserved.
