# Qwen8B v2 run-001: terminal review

The downloaded run has since passed [artifact and score verification](qwen8b-v2-run-001-review.md). This provisional transcript review is preserved as the earlier evidence record; the pending-retrieval statements below describe that earlier stage.

Reviewed October 21, 2026 from the user-supplied Hopper transcript. Setup, the mandatory GPU smoke and all three training epochs report completion on the RTX 5090. The two complete prediction blocks score **12/57 for the untouched base and 16/57 for the selected epoch-3 adapter**. The training-majority baseline gets 11/57. The fixed development gate fails because finger-back rubbing, interlaced palms and water contact have zero correct predictions.

On the preserved original 19 validation clips, v2 gets **5/19**, versus the verified v1 adapter's **8/19**. The aggregate 16/57 is on a different validation set and must not be presented as an improvement over 8/19. The original-subset regression also does not isolate the effect of added training data: v2 checkpoint selection uses the expanded validation set.

This is a provisional transcript review. The [machine-readable report](../data/evaluations/qwen8b-lora-v2-run-001-terminal-review.json) binds the supplied attachment and extracted transcript hashes to the frozen v2 launch/data manifests. All 114 printed predictions align exactly with the 57 validation IDs in their respective blocks, without duplicates, foreign IDs or invalid labels. The remote run records, prediction JSONs, metrics, checkpoint hashes and adapter weights have not been retrieved or independently checked. PAHO was not accessed.

## Paired development scores

| Model | Correct / 57 | Accuracy | Nine-class macro F1 |
|---|---:|---:|---:|
| Untouched Qwen3-VL-8B | 12 | 21.05% | 0.2585 |
| Reported selected epoch-3 adapter | 16 | 28.07% | 0.3601 |
| Training-majority (`rub_dorsum`) | 11 | 19.30% | 0.0359 |

| Validation cohort | Untouched base | Selected v2 | Training-majority |
|---|---:|---:|---:|
| Original 19 clips | 3/19 | 5/19 | 4/19 |
| Added 38 clips | 9/38 | 11/38 | 7/38 |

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

The adapter emits `rub_fingertips` on 25 clips, although only six targets are fingertips; just three of these 25 predictions are correct. Seven thumb targets and five dorsum targets become fingertips. Finger backs are never predicted: five of eight become interlaced palms, two become fingertips and one becomes dorsum. The model emits interlaced palms ten times but misses all six actual interlaced-palm targets. Additional examples have not resolved these contact distinctions.

The water-contact example regresses from correct in the base to fingertips. Drying remains correct; the third empty-sink control improves from water contact to insufficient visibility. Rubbing-only accuracy rises from 8/52 to 12/52, which remains poor. Drying and visibility each have perfect class F1 on very small, narrow controls, so the overall macro F1 should not imply broad visibility/drying reliability. Per-source selected counts are Safe Hands 2/3, PSKUS 13/52 and CDC 1/2. Background cues, repeated people and unverified participant independence remain limitations.

## Execution evidence

The transcript reports 21,823,488 trainable adapter parameters, all 54 sequential optimizer updates (18 per epoch), and finite printed losses/gradient norms. Validation answer loss is 0.339877 at epoch 1, 0.334830 at epoch 2 and 0.314227 at epoch 3; the printed selected epoch advances to 3. These are likelihood losses on the correct answer tokens, not classification accuracy. Lower answer loss therefore does not establish reliable technique recognition.

The initial base loss is not printed. The saved history and selection are required to independently check the minimum-loss rule including epoch zero, and the saved adapter is required to check that the reported selected checkpoint matches its weights. Smoke completion reports success but does not expose its actual loss parity, gradient checks or memory measurements here. The launch's final completion marker occurs after independent scoring returns, but the saved metrics still need retrieval and local recomputation.

The warning about ignored `temperature`, `top_p` and `top_k` did not stop execution. The fixed launch uses greedy generation (`do_sample=False`); these sampling settings do not explain the failed action distinctions. Preserve this run and the original v1 result. Do not launch more epochs or change controls based only on this log; first verify the result artifacts, then diagnose the confusion under a separately documented experiment. This run does not support deployment or teacher adoption.

## Retrieve the completed run

Run once in a **local Mac terminal**, using a fresh destination:

```bash
test ! -e /Users/binayakgurubacharya/git/Argus_0.2/outputs/experiments/qwen8b-lora-v2-run-001 && \
scp -r sandb@143.226.27.44:~/argus-qwen/experiments/argus-qwen8b-v2/run-001 \
  /Users/binayakgurubacharya/git/Argus_0.2/outputs/experiments/qwen8b-lora-v2-run-001
```

This copies adapters and run metadata, not the separately cached 8B base weights. The Hopper run stays intact. SSH authentication is performed in the user's terminal; no new remote access was established during this transcript review.
