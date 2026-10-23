# Qwen8B run-001: terminal review

The downloaded run has since passed [artifact and score verification](qwen8b-run-001-review.md). The provisional transcript review below is retained as its original evidence record.

Reviewed October 20, 2026 from the user-supplied Hopper terminal transcript. Setup, the disposable GPU smoke and all three training epochs report completion on the RTX 5090. Fine-tuning improves development validation from **3/19 to 8/19 correct**, but misses all finger-back and interlaced-palm examples and therefore fails the predeclared acceptance gate. Preserve the checkpoint as a development artifact; no deployment or teacher-adoption decision is supported.

This is a transcript-level review, not verification of the remote result archive. The [machine-readable review](../data/evaluations/qwen8b-lora-v1-run-001-terminal-review.json) binds the transcript checksum to the locally verified preparation manifest and retains all 38 printed predictions, class/source/episode metrics and the gate. The original transcript is retained under ignored `outputs/experiments/qwen8b-lora-v1-run-001-terminal.txt`. Remote `run.json`, `history.json`, predictions, checksums and adapters have not been retrieved or replayed.

## Paired development results

The two complete blocks of 19 printed predictions align exactly with the IDs in the approved preparation dataset. Invalid responses are absent. Labels and split assignments are unchanged; PAHO is not opened for this review.

| Model | Correct / 19 | Accuracy | Macro F1 over five supported classes |
| --- | ---: | ---: | ---: |
| Untouched Qwen3-VL-8B, same prepared inputs | 3 | 15.79% | 0.0667 |
| Selected epoch-3 QLoRA adapter | 8 | 42.11% | 0.3263 |
| Training-majority label (`rub_dorsum`) | 4 | 21.05% | 0.0696 |

| Validation action | Base correct / support | Selected correct / support |
| --- | ---: | ---: |
| Palm rubbing | 3/5 | 2/5 |
| Dorsum rubbing | 0/4 | 4/4 |
| Interlaced palm rubbing | 0/1 | 0/1 |
| Finger-back rubbing | 0/4 | 0/4 |
| Thumb rubbing | 0/5 | 2/5 |

The improvement is concentrated in dorsum and thumb recognition, with a regression on palm rubbing. The selected model never emits finger-back or interlaced-palm rubbing. Its four finger-back errors split between dorsum and thumb predictions; the single interlaced-palm target becomes dorsum. Three palm targets become fingertip rubbing. Actual fingertip performance is untested because no validation target belongs to that class.

Safe Hands improves from 1/3 to 2/3, and PSKUS from 2/16 to 6/16. Both baselines are exceeded in overall correct count and supported-class macro F1. The requirement to recognize every supported class fails. These development performances have already been used for selection and debugging; they are not an untouched test of generalization. Drying, water contact, insufficient visibility and fingertips have no validation support. Source overlays, camera differences and unverified participant independence remain limitations.

## Execution evidence and remaining verification

The transcript reports 21,823,488 trainable adapter parameters and 24 optimizer updates across three epochs. Validation answer loss decreases from 0.784437 at epoch 1 to 0.392322 at epoch 2 and 0.340530 at epoch 3; the selected epoch advances to 3. Initial base validation loss is absent from the transcript, so checkpoint selection against epoch zero cannot be independently checked yet. The smoke completion marker reports the mandatory gradient/update/save-reload checks passed, but its measurements and GPU peak memory require the saved smoke record.

The ignored `temperature`, `top_p` and `top_k` warning occurs during greedy generation. It did not stop the run; our launch explicitly sets `do_sample=False`. The pip messages explicitly decline to uninstall baseline packages outside the adapter environment, and imports/dependency checks complete. This transcript does not independently audit the baseline environment after installation.

Before another experiment, retrieve and verify the saved run, compare the stored metrics against this transcript calculation, check checkpoint selection and memory records, and preserve the selected adapter. The existing run must not be overwritten. Further data work should address confusion between palm, finger-back, thumb and interlaced-palm actions and fill the missing validation classes under a new reviewed release. Do not open the reserved test for tuning.

From a **Mac terminal**, copy the completed run (adapters and metadata, excluding the separately cached 8B base weights):

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/experiments/argus-qwen8b-v1/run-001 \
  /Users/binayakgurubacharya/git/Argus_0.2/outputs/experiments/qwen8b-lora-v1-run-001
```

Run this once into the fresh local destination. The live run on Hopper remains intact.
