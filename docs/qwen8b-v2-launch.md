# Qwen8B v2: launch on Hopper

The first v2 run is now [downloaded and verified](qwen8b-v2-run-001-review.md): 16/57 selected versus 12/57 untouched-base correct, with the gate failing. Preserve `run-001`; the launch instructions below document its fixed setup rather than a request to rerun it.

This packet runs a fresh QLoRA comparison on the released **137 training / 57 development-validation** clips. The previous run and its adapters stay intact. Start from the pinned untouched base, with fresh rank-8 adapters. Keep the v1 learning rate (2e-5), three epochs, seed 17, 16 frames at 576 × 320, batch one and accumulation eight. The last accumulation group has one example; there are 18 updates per epoch and 54 overall. Vision stays frozen. No new class weighting, augmentation, hyperparameter search or v1 adapter continuation is introduced.

The one input correction is explicit native presentation times: `frame.seconds` enters the pinned Qwen processor with `fps=1`, second-valued temporal coordinates and sampling/resize disabled. Every trainer input must match the 194 reviewed prompt/pixel hashes. The original 81 inputs remain equivalent to v1. The new dataset manifest is fixed at `401e08246faa6078afd5694f3e1d591bf9a03f73a07981e0991865bc0cdb9eb6`.

Selection uses minimum mean validation answer-token loss, including base epoch zero; ties retain the earlier epoch. Greedy predictions score the untouched base and selected model on identical inputs, with training-majority as another baseline. The development gate requires an adapter, improved correct count and macro F1 against both baselines, and at least one correct prediction in each of the nine supported classes. Scores report original 19 and added 38 validation clips separately, plus per-class/source/performance results. The 57-clip aggregate cannot be directly compared with the previous 8/19 result.

Drying and water contact have one validation example each; the three added visibility controls show empty sinks. Participant independence is unverified and background/branding cues remain. A passed gate is a development signal only. PAHO is neither read nor packaged; side, duration, quality, coaching and compliance remain outside training scope.

## 1. Transfer from the Mac

Run this in a **local Mac terminal**, not in the Hopper shell. Enter the existing SSH password when requested; do not paste credentials into chat.

```bash
cd /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper && \
scp argus-qwen8b-v2.zip argus-qwen8b-v2.zip.sha256 \
  sandb@143.226.27.44:~/argus-qwen/outputs/
```

## 2. Verify and start on Hopper

Run the following in the **Hopper terminal**. The extraction refuses an existing destination. The launcher refuses an existing run, even after a failed attempt; preserve its logs and choose a fresh ID only after reviewing the failure.

```bash
cd "$HOME/argus-qwen/outputs" && \
sha256sum -c argus-qwen8b-v2.zip.sha256 && \
mkdir -p "$HOME/argus-qwen/experiments/qwen8b-v2-prep" && \
test ! -e "$HOME/argus-qwen/experiments/qwen8b-v2-prep/argus-qwen8b-v2" && \
unzip argus-qwen8b-v2.zip -d "$HOME/argus-qwen/experiments/qwen8b-v2-prep" && \
cd "$HOME/argus-qwen/experiments/qwen8b-v2-prep/argus-qwen8b-v2" && \
bash scripts/hopper/setup_qwen8b_v2.sh "$HOME/argus-qwen" && \
bash scripts/hopper/run_qwen8b_v2.sh "$HOME/argus-qwen" run-001
```

Setup reuses the existing `.venv-qwen8b` from the completed first run. It does not reinstall or change dependencies. It checks dependencies, all packet files/pixels, all 194 trainer inputs against reviewed processor hashes, the CUDA/BF16 runtime, pinned versions and at least 20 GiB free GPU memory. At least 22 GB free disk is required before model loading. The model uses the existing `weights/hf-qwen8b` cache at the same immutable model revision; missing assets can download from Hugging Face.

The GPU smoke uses only training clips and must pass finite loss, nonzero finite gradients, an optimizer update and adapter save/reload parity. Training starts in a separate process from pristine weights/adapters after the matching smoke passes. Failed smoke, input, dependency or memory checks stop the launch. There is no automatic reduction of frames/resolution or interrupted-run resume. Keep the SSH session open while the foreground command runs.

The runtime remains Torch `2.11.0+cu128`, Torchvision `0.26.0+cu128`, Transformers `4.57.6`, PEFT `0.17.1`, bitsandbytes `0.50.2`, Accelerate `1.11.0`, NumPy `2.2.6`, Pillow `11.3.0`. Other versions stop preflight so the experiment is not silently changed.

## 3. Return the results

After completion, run on the **Mac**:

```bash
scp -r sandb@143.226.27.44:~/argus-qwen/experiments/argus-qwen8b-v2/run-001 \
  /Users/binayakgurubacharya/git/Argus_0.2/outputs/experiments/qwen8b-lora-v2-run-001
```

Hopper results live at `~/argus-qwen/experiments/argus-qwen8b-v2/run-001/`: smoke/training logs, full runtime/model hash records, all epoch adapters, validation losses, base/selected predictions, selection, metrics and result manifests. `selected-adapter` exists only if an adapter wins validation loss. If epoch zero wins, selected predictions explicitly retain the base.

Independent scoring after completion (from the extracted packet on Hopper):

```bash
"$HOME/argus-qwen/.venv-qwen8b/bin/python" scripts/score_qwen8b_v2.py \
  --data data --run "$HOME/argus-qwen/experiments/argus-qwen8b-v2/run-001/training"
```

## Local checks and packaging

The new versioned scripts preserve the original v1 source files. The v2 common module imports only shared v1 label/masking/scoring helpers and copies its plan before changes. `experiment-plan.json` must exactly equal the new fixed controls. The launch manifest checks every input/code/processor file and ignores generated `__pycache__` files only.

```bash
PYTHONPATH=scripts .venv-qwen8b-prep/bin/python -m unittest scripts/test_qwen8b_v2.py
.venv-qwen8b-prep/bin/python scripts/prepare_qwen8b_v2.py build
.venv-qwen8b-prep/bin/python scripts/run_qwen8b_v2.py cpu-check \
  --packet outputs/hopper/argus-qwen8b-v2 \
  --processor outputs/hopper/argus-qwen8b-v2/processor \
  --output outputs/hopper/argus-qwen8b-v2-cpu-check.json
.venv-qwen8b-prep/bin/python scripts/prepare_qwen8b_v2.py package
```

The CPU checks do not load the 8B weights or establish GPU fit. A smoke for this packet is required even though v1 fit the same RTX 5090.
