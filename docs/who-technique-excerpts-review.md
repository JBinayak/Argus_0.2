# WHO short-excerpt diagnostic: verified result

Reviewed October 8, 2026. Run: `who_technique_excerpts_rci526ug`, received in `outputs/hopper/who_technique_excerpts_rci526ug/`.

**Fine-grained recognition remains unresolved on these selected excerpts.** Palm and dorsum rubbing are correct; thumb and finger-back rubbing are labeled palms, and fingertip rubbing is labeled dorsum. Both hidden-hand controls correctly abstain. Supplying the action boundaries does not resolve the three remaining technique errors in these examples.

The [original evaluation](../data/evaluations/who-technique-excerpts-rci526ug-evaluation.json) is archived unchanged. The [verification record](../data/evaluations/who-technique-excerpts-rci526ug-verified-review.json) preserves input hashes and completed checks. Original downloaded files remain unchanged. The [terminal review](who-technique-excerpts-terminal-review.md) preserves the earlier findings before the full transfer.

## Verified results

Times are relative to the 71-second WHO trim. These are classification decisions on excerpts, not credited full-video action durations.

| ID | Clip seconds | Expected | Predicted | Result |
| --- | --- | --- | --- | --- |
| E01 | 49–52 | Fingertip rubbing | Dorsum rubbing | Wrong technique |
| E02 | 30–32 | Insufficient visibility | Insufficient visibility | Correct abstention |
| E03 | 16–19 | Palm rubbing | Palm rubbing | Correct |
| E04 | 6–9 | Water contact | Water contact | Correct broad label |
| E05 | 42–45 | Thumb rubbing | Palm rubbing | Wrong technique |
| E06 | 0–3 | Other action | Other action | Correct broad label |
| E07 | 35–38 | Finger-back rubbing | Palm rubbing | Wrong technique |
| E08 | 14–15 | Insufficient visibility | Insufficient visibility | Correct abstention |
| E09 | 22–25 | Dorsum rubbing | Dorsum rubbing | Correct |

All nine responses are valid and untruncated. The verified totals are 2/5 correct rubbing examples, 1/4 correct previously missed technique examples, 2/2 correct hidden-control abstentions with no procedure-action credit there, and 2/2 correct other controls. Every terminal prediction and preprocessing record matches the full run.

## Artifact and protocol checks

- Input hashes match the received evaluation. The local video matches the recorded checksum; excerpt bounds and native frame indices/timestamps match the previously decoded local sample plan.
- The recorded model config checksum and all six package versions match the frozen baseline protocol. All four inference-source hashes match both local scripts and the transferred ZIP.
- Model, resolution, 2 fps sampling, NF4/BF16 quantization, SDPA, greedy generation and token limits pass the evaluator's checks. All nine prompts match the classification prompt. Recorded processed dimensions and patch grids preserve all 48 selected frames at 576 × 320.
- All nine raw response files match their recorded hashes and text. Reparsing reproduces the exact action, visibility, evidence, uncertainty, structure-error and truncation fields. Outputs contain 35–47 tokens against the 1,536-token limit.
- The complete evaluation JSON reproduces locally except its calculation timestamp, and its Markdown report reproduces exactly. The generation total matches the sum of per-excerpt timings.

These checks verify received artifacts and recorded execution. Input tensors and remote model-weight files were not transferred for independent inspection; CUDA inference was not repeated locally.

## Resource measurements

| Measure | Recorded value |
| --- | ---: |
| Shared model load | 43.45 s |
| Generation across nine excerpts | 14.03 s |
| Peak allocated GPU memory | 18.95 GiB |
| Peak reserved GPU memory | 19.30 GiB |

The run records an RTX 5090 and the original Qwen3-VL-32B-Instruct environment. Model-load time is excluded from generation time. Decoding and CPU preprocessing are also excluded; load plus generation is not an end-to-end runtime. This shorter task does not supply a like-for-like speed comparison with full-video segmentation. The earlier slower-kernel warning does not quantify a performance penalty.

## Interpretation and next diagnostic

Dorsum recognition is recovered on E09, but that same class is incorrectly assigned to the fingertip excerpt. The explanations for thumb and finger-back rubbing also describe palm contact. All nine uncertainty fields are empty, including the wrong answers. Explanation text does not reliably validate a technique label. E06's broad label matches, although its explanation infers tap operation from approach/reaching.

Explicit abstention succeeds on both selected hidden controls. The task prompt and temporal context changed together, so the individual cause of this improvement cannot be identified. Visibility handling across a full performance remains unestablished.

The next useful diagnostic is a paired comparison of 2 fps and denser sampling, such as 8 fps, on the same excerpts. Retain the original model, spatial dimensions, classification task and label definitions; update only the prompt's sampling-rate statement to reflect actual cadence. This tests sensitivity to additional motion evidence. It is a proposed experiment, not evidence that sparse sampling caused the errors or a completed GPU run.

There is only one example per supported rubbing class, and this performance has already informed development. Reference timestamps remain approximate and pending adjudication. Interlaced-palms recall, wetting/rinsing phase recognition and bilateral coverage remain unscored. The results do not authorize automatic technique annotation or training-data expansion; a separately reviewed performance remains necessary before adopting a configuration.
