# WHO Qwen3.5 comparison: verified archive review

Reviewed October 7, 2026. Run: `who_model_compare_WaOHiF1B`, received in `outputs/hopper/who_model_compare_WaOHiF1B.tar.gz`.

**Retain Qwen3-VL-32B-Instruct as the development baseline. Qwen3.5-27B partially recovers three missed techniques but increases hidden-action errors and conflicting window labels, so it fails the declared adoption rule.** The received archive confirms the earlier terminal result. Neither configuration is approved for training.

The [original Hopper comparison JSON](../data/evaluations/who-model-WaOHiF1B-comparison.json) is archived unchanged. The [verification record](../data/evaluations/who-model-WaOHiF1B-verified-review.json) preserves input hashes, completed checks, exact resource-based changes and remaining limitations. The [earlier terminal review](who-model-terminal-review.md) remains a record of the evidence available before transfer. Downloaded raw artifacts remain unchanged in the ignored output directory.

## Verification

- All 18 response files match their recorded hashes and text in the two `run.json` files. Re-parsing every response reproduces its segments, action, side, visibility, evidence, uncertainty, mapped timestamps and validation flags.
- Both proposal exports match recorded predictions. Neither model has a failed/truncated window; Qwen3.5 outputs 172–339 tokens per window against the 1,536-token limit. The baseline outputs 97–404 tokens.
- Both models' recorded controls pass the comparator: identical prompts, resolution, sampling, native frame plans, windows, NF4/BF16 quantization, SDPA and greedy-generation limits. Qwen3.5 explicitly disables thinking.
- Decoding the verified local clip reproduces the exact recorded native-frame indices, sampled timestamps and all nine window plans. Recorded inference source-file hashes match local source. This corroborates the protocol; remote input tensors were not saved for independent inspection.
- The entire saved comparison JSON reproduces locally except its calculation timestamp, including full interval diagnostics, source hashes and exact resources. The downloaded Markdown reproduces from that JSON. All terminal summary metrics agree with the full results.
- Package inventories corroborate recorded Torch 2.11.0+cu128, torchvision 0.26.0+cu128, bitsandbytes 0.50.2, qwen-vl-utils 0.0.14 and PyAV 18.1.0 for both models. Transformers is 4.57.6 for the baseline and 5.19.0 for Qwen3.5.
- Candidate provenance records official repository `Qwen/Qwen3.5-27B`, revision `fc05daec18b0a78c049392ed2e771dde82bdf654`, successful size verification and checkpoint sizes consistent with the recorded weight manifest. Remote weight/config files are absent from this archive, so their content is not independently verified.

The comparator now supports archives moved between hosts: it preserves the recorded remote inference path while verifying the substantive proposal fields. Two regression tests cover archive relocation and rejection of another condition's provenance path. No recorded response or score was changed to accommodate relocation.

## Confirmed results

Each clip second is counted once; overlapping proposals remain separate and disagreement remains a conflict. Wetting/rinsing map to the broader water-contact label for comparison only. Reference boundaries are approximate, unknown anatomical sides remain unscored, and this is one previously inspected 71-second development performance.

| Measure | Qwen3-VL-32B-Instruct | Qwen3.5-27B |
| --- | ---: | ---: |
| Unanimous correct-label seconds | 27.4 | 28.9 |
| Four missed techniques: unanimous correct seconds | 0.0 / 28.1 | 6.0 / 28.1 |
| Four missed techniques: any matching window | 0.0 / 28.1 | 11.0 / 28.1 |
| Hidden/unclear time with any claimed action | 4.8 / 7.7 | 5.2 / 7.7 |
| Hidden/unclear time with explicit insufficient visibility | 0.0 | 2.5 |
| Conflicting window seconds | 2.0 | 11.0 |
| Uncovered clip time / summed per-window gaps | 0.0 / 0.0 | 0.0 / 0.0 |
| Generation | 58.05 s | 102.47 s |
| Model load | 42.03 s | 13.05 s |
| Peak allocated GPU memory | 19.52 GiB | 17.94 GiB |

Qwen3.5's unanimous correct technique time is 3.8 seconds of dorsum rubbing, 2.0 seconds of thumb rubbing and 0.2 seconds of fingertip rubbing. Finger-back rubbing remains entirely missed. Eleven seconds with any matching window includes conflicts and must not be presented as eleven reliable seconds of recovery.

From exact recorded values, Qwen3.5 generation is 76.51% slower and peak allocation is 1.58 GiB lower. Logs confirm unoptimized reference PyTorch kernels for its linear-attention operations, so this is the speed of the tested environment. Optimized throughput remains unmeasured. Faster loading reduces the total load-plus-generation difference, but does not change the generation comparison. Sequential single runs are diagnostic, rather than repeatable latency estimates.

## What the raw evidence adds

The raw responses preserve the partial improvement, but also establish that textual explanations do not reliably resolve the conflicting labels:

- In window 3, Qwen3.5 describes fingertip rubbing at 23–26. The reviewer labels this dorsum rubbing. Window 4 describes dorsum rubbing at 24–29. These outputs disagree about the same sampled interval at 24–26, and both give explicit class-specific explanations with empty uncertainty.
- In window 6, Qwen3.5 labels 42–45 as fingertip rubbing while the reference is thumb rubbing. It correctly recovers some thumb time at 45–47, then fingertip time at 47.8–50. Window 7 instead labels 48–50 as palm rubbing and 50–53 as dorsum rubbing during the reference fingertip step. Switching to the explanation from a preferred window would conceal the inconsistency.
- In window 5, the evidence for `idle` at 32–33 says the shoulders are visible and no handwashing action is visible. Absence of visible hands does not establish inactivity. The reference marks 32–32.8 as insufficient visibility; window 4 simultaneously claims dorsum rubbing at 32–34.
- Window 2 claims palm contact across 13–18, including the reviewer's hidden-hand interval 13.3–15.4. Window 8 claims towel drying across 62–66, including towel retrieval and hidden intervals before the reference drying begins at 66.2. These interpretations continue to assign procedure-action credit to unobservable time.
- Window 4's abstention at 29–32 is a real local improvement: its evidence acknowledges that only the person's face is shown and the hands are hidden. It overlaps 2.5 seconds of the reference hidden interval, but the total hidden-action errors still increase elsewhere.
- Qwen3.5 leaves `uncertainty` empty in all 29 segments. Even clear misclassifications and conflicting technique explanations receive no uncertainty text. This is an observable output behavior, rather than a calibrated confidence score.

The explanations should therefore remain review evidence, not automatic truth labels or a basis for selecting one overlapping window. Automatic annotation remains unapproved.

## Decision and next diagnostic

The declared rule requires more unanimous correct coverage of the previously missed techniques, no increase in hidden action credit, and complete coverage without gaps. Technique coverage improves and both models cover every window, but hidden action credit increases. Qwen3.5 fails the rule; conflicts also increase substantially. The full archive gives no reason to revise the terminal decision.

The next useful accuracy diagnostic is classification of short, visibly clear reference excerpts, retaining the same model, source frames and label definitions. This removes boundary discovery from the task and tests whether the candidate can distinguish each technique before further pipeline changes. It is a development diagnostic; a separately reviewed performance remains necessary before adopting a new configuration. Kernel optimization would be a separate speed/output-equivalence experiment.

To reproduce the comparison into a separate directory while preserving downloaded files:

```bash
python3 scripts/compare_who_models.py \
  --run outputs/hopper/who_model_compare_WaOHiF1B \
  --output-dir outputs/hopper/who_model_compare_WaOHiF1B-local-comparison
```

This command verifies and scores saved artifacts; it does not load CUDA or rerun either model.
