# WHO Qwen3.5 comparison: terminal review

**Later update, October 7, 2026:** the full archive has been received. The [verified archive review](who-model-review.md) checks all 18 raw responses and reproduces the complete comparison. The adoption decision is unchanged. The text below preserves the earlier terminal-only review and its then-outstanding retrieval steps.

Reviewed October 7, 2026. Run: `who_model_compare_WaOHiF1B` on Hopper. **Both models completed, but Qwen3.5-27B does not meet the declared adoption rule. Keep it as an experimental candidate; retain the current development baseline.**

This review uses the user's pasted terminal output. The full pasted log, including earlier resolution/setup attempts, is preserved unchanged in `outputs/hopper/who_model_compare_WaOHiF1B-terminal.txt`. Only the final model comparison is transcribed into [terminal proposals](../data/annotations/who-model-WaOHiF1B-terminal-proposals.json). [The review JSON](../data/evaluations/who-model-WaOHiF1B-terminal-review.json) preserves hashes, printed preprocessing, locally reproduced interval scores and rounded resource values. Every printed summary metric reproduces against the existing WHO reviewer reference.

Full `run.json` files, raw responses, proposal exports, package inventories and the remote comparison JSON have not been received. Thus local scoring validates the printed intervals, rather than full remote control metadata or raw-response integrity. Anatomical side, evidence and uncertainty were not printed and have not been reconstructed.

## Completed test

The environment repair succeeded. Qwen3.5 downloaded from the official repository at printed revision `fc05daec18b0a78c049392ed2e771dde82bdf654`. The log reports CUDA availability on the RTX 5090 and successful loading of both quantized models.

All nine preprocessing windows for both models show the requested 576 × 320 dimensions and patch grids. Prompt hashes match the existing local WHO prompt. Qwen3.5 explicitly disables thinking; it uses 2,457 tokens per ordinary window versus 2,427 for the baseline, and 1,891 versus 1,861 for the final window. Different tokenizers/templates can yield different token counts for identical source frames and observation text.

Both models completed nine inference windows with zero reported structure errors. Predictions cover every window without gaps. This establishes operational feasibility for this input and configuration; valid output structure does not establish correct visual labels.

## Results against the reviewer timestamps

Each clip second is counted once. Overlap disagreements remain conflicts. Wetting/rinsing map to the model's broader water-contact label for comparison only. These are diagnostic durations on one previously inspected 71-second development clip with approximate reference boundaries.

| Measure | Qwen3-VL-32B-Instruct | Qwen3.5-27B |
| --- | ---: | ---: |
| Unanimous correct-label seconds | 27.4 | 28.9 |
| Four missed techniques: unanimous correct seconds | 0.0 / 28.1 | 6.0 / 28.1 |
| Four missed techniques: any matching window | 0.0 / 28.1 | 11.0 / 28.1 |
| Four missed techniques: any matching window, 0.5 s boundary margins | 0.0 / 24.1 | 9.3 / 24.1 |
| Hidden/unclear time with any claimed procedure action | 4.8 / 7.7 | 5.2 / 7.7 |
| Hidden/unclear time with any insufficient-visibility prediction | 0.0 | 2.5 |
| Conflicting window seconds | 2.0 | 11.0 |
| Clip time uncovered by every window | 0.0 | 0.0 |
| Missing proposal time summed over windows | 0.0 | 0.0 |

| Technique | Reference seconds | Baseline unanimous / any match | Qwen3.5 unanimous / any match |
| --- | ---: | ---: | ---: |
| Palm rubbing | 4.8 | 4.8 / 4.8 | 3.6 / 3.6 |
| Dorsum rubbing | 9.3 | 0.0 / 0.0 | 3.8 / 5.8 |
| Finger-back rubbing | 7.2 | 0.0 / 0.0 | 0.0 / 0.0 |
| Thumb rubbing | 6.3 | 0.0 / 0.0 | 2.0 / 3.0 |
| Fingertip rubbing | 5.3 | 0.0 / 0.0 | 0.2 / 2.2 |

Qwen3.5 partially recovers three previously missed techniques. The 11 seconds with any matching window includes conflicts; the conservative unanimous recovery is 6 seconds. Finger-back rubbing remains completely missed, and unanimous fingertip recovery is only 0.2 seconds. The overall unanimous match improves by 1.5 seconds because other labels and windows also regress.

Visibility improves at one interval but remains unreliable. Qwen3.5 abstains at 29–32, overlapping 2.5 seconds of the reviewer's hidden interval. It also labels the full hidden interval at 13.3–15.4 as palm rubbing, increasing action credit there from 1.4 to 2.1 seconds. It still claims dorsum rubbing at 32–32.8 while another window says idle, and retains drying credit during the later hidden-hand intervals. Total unsupported hidden action credit rises by 0.4 seconds despite the new abstention.

Window disagreements occupy 8–10, 24–26, 32–34, 40–42, 48–50 and 64–65, totaling 11 unique seconds. Examples include dorsum versus fingertip rubbing at 24–26 and fingertip versus palm rubbing at 48–50. Choosing a convenient window would conceal this instability.

Water-contact localization also regresses: window 1 claims contact at 4–6 and palm rubbing at 6–10, while window 2 claims contact at 8–10. Tap closure is partly recovered at 69–71 against reference 68.8–69.7, overlapping 0.7 seconds of closure and extending 1.3 seconds into withdrawal. Correctly emitting a class does not establish precise localization.

## Resource measurements

| Printed measure | Baseline | Qwen3.5 |
| --- | ---: | ---: |
| Model load | 42.03 s | 13.05 s |
| Generation | 58.05 s | 102.47 s |
| Condition wall time | 58.71 s | 103.20 s |
| Peak allocated GPU memory | 19.52 GiB | 17.94 GiB |
| Peak reserved GPU memory | 19.76 GiB | 18.33 GiB |

From rounded printed values, generation is 76.52% slower and peak allocation is 1.58 GiB lower. These are sequential single-run observations. Qwen3.5 logs reference PyTorch fallbacks for `causal_conv1d` and `flash-linear-attention`; optimized kernels were absent. The observed slowdown therefore describes this tested environment and does not establish optimized Qwen3.5 speed. Kernel optimization would need a separate timing and output-equivalence check and would not by itself resolve the observed labeling errors.

The per-frame pixel-cap warning did not change the printed shapes/grids or push inputs over the token limit. The existing preprocessing disables resizing and resampling. The old model's sampling-parameter warning also did not prevent greedy inference.

## Decision and next step

The declared rule requires more unanimous correct coverage of the four missed techniques, no increase in hidden action credit, and no clip/window gaps. Technique coverage improves and coverage remains complete, but hidden action credit increases; the rule fails. The increase in conflicts provides an additional reason to retain the baseline. Qwen3.5 remains useful for further technique-focused development. All outputs remain unapproved for training.

First retrieve the completed archive to verify original metadata, raw evidence, truncation flags and exports without rerunning either model. On the Mac:

```bash
scp sandb@143.226.27.44:~/argus-qwen/outputs/who_model_compare_WaOHiF1B.tar.gz /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

Attach that archive in the chat, or report when it is available at that local path. After the raw review, the next useful accuracy diagnostic is technique classification on short visibly clear reference excerpts with the same label definitions and an abstention option. This would test classification with boundary discovery removed; any improvement still needs evaluation on a separately reviewed performance before adopting a new labeling configuration.
