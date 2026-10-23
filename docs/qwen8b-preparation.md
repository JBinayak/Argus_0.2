# Qwen8B fine-tuning preparation

Prepared October 16, 2026 for a first supervised QLoRA comparison on Hopper. GPU access is currently unavailable. Preparation and CPU verification do not establish CUDA compatibility, GPU memory fit, training speed or recognition quality. Those checks run first when access returns.

The portable packet is `outputs/hopper/argus-qwen8b-v1.zip`, with its adjacent `.sha256` file. It contains the training code, controls, evaluation, instructions, pinned tokenizer/processor configurations and 1,296 prepared RGB PNGs from 62 approved training clips and 19 development-validation clips. Neither reserved-test media nor model weights are included. The original two released datasets remain intact. Model inputs contain only the prepared video and a constant classification prompt; IDs, source descriptions, labels and procedure order are audit/scoring metadata.

Local verification passed: all 3,985 native source frames matched their release RGB/timing audits; all 81 prepared clips passed the actual Qwen processor, answer-only token mask and EOS checks at 1,736–1,740 input tokens. Eight focused tests pass, including a tiny randomly initialized Qwen video model's adapter backward pass, frozen vision parameters, save/reload logits and generation. This tiny-model check uses no pretrained 8B weights and does not establish CUDA/bitsandbytes behavior. Sampled contact-sheet review across all five sources found the expected padding/masks and visible hand regions; it is not a new annotation audit.

## Start when Hopper is available

First transfer the ZIP and checksum **from a terminal on the Mac**, outside the Hopper SSH session. The prepared files exist on the Mac; creating the destination directory on Hopper does not transfer them. This uses the Hopper address recorded in the earlier experiment guides; authenticate using the existing SSH method.

```bash
cd /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper && \
scp argus-qwen8b-v1.zip argus-qwen8b-v1.zip.sha256 sandb@143.226.27.44:~/argus-qwen/outputs/
```

After the copy completes, run the commands below **on Hopper**. They expect the reviewed baseline environment at `~/argus-qwen/.venv/`; setup checks its Torch/CUDA versions. The ZIP expands into a new `argus-qwen8b-v1` folder. Use a fresh extraction destination; do not overwrite an existing packet or run. Stop if any command fails. This Mac transfer clarification was added October 20; the original packet and its checksum remain unchanged.

```bash
cd ~/argus-qwen/outputs
sha256sum -c argus-qwen8b-v1.zip.sha256
mkdir -p ../experiments/qwen8b-prep
unzip argus-qwen8b-v1.zip -d ../experiments/qwen8b-prep
cd ../experiments/qwen8b-prep/argus-qwen8b-v1
bash scripts/hopper/setup_qwen8b.sh "$HOME/argus-qwen"
bash scripts/hopper/run_qwen8b.sh "$HOME/argus-qwen" run-001
```

Setup creates `.venv-qwen8b`, a separate dependency overlay that reads the baseline environment's existing Torch/CUDA packages without editing them. It installs pinned adapter dependencies into the overlay, runs dependency/import checks, verifies the packet and repeats all 81 processor/masking checks using the shipped tokenizer. Internet access is needed for package installation and for the first model download. The launch downloads the model once into `~/argus-qwen/weights/hf-qwen8b/`, pinned to revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. Allow at least 22 GB free disk for the model and adapters, plus the packet/extracted files. At least 20 GiB free GPU memory is an initial preflight threshold, not a demonstrated fit estimate.

The launcher performs a disposable, training-only GPU smoke first: finite forward loss, nonzero finite adapter gradients, one optimizer step, and adapter save/reload loss parity. Training proceeds only after that smoke succeeds with the same packet, package versions and GPU. The training process reloads pristine model weights and fresh adapters, so the smoke update is discarded. Failures stop the launch and retain logs; no automatic reduction of resolution, sequence length or batch size occurs. If runtime or memory controls need changing, preserve this packet and create a documented new experiment.

## Frozen first comparison

- Model: `Qwen/Qwen3-VL-8B-Instruct`, 4-bit NF4 base with double quantization and BF16 compute; SDPA attention. Vision weights are frozen. Rank-8 LoRA adapters target only language attention/MLP projections (alpha 16, dropout 0.05). This adapts how visual evidence is used but does not fine-tune the visual encoder itself.
- Inputs: 16 distinct, uniformly sampled native frames per approved interior, endpoints included. All native frames are decoded against release RGB audits and timestamps during preparation. Selected frames are fit with Pillow bilinear resizing into a centered 576 × 320 black canvas. Qwen's processor neither resamples nor resizes them. Native indices and FPS supply clip-relative video timestamps.
- Task: emit exactly one of nine approved action labels, including `insufficient_visibility`. Loss covers the assistant label and end token only. No separately supervised visibility score, left/right, clinical-quality, duration, error or compliance targets are invented.
- Training: seed 17, three epochs, microbatch one, gradient accumulation eight (the final six examples use their actual batch size), AdamW at 2e-5, weight decay 0.01, gradient clipping 1.0. All approved clips appear once per epoch; no resampling, augmentation, class weighting or search.
- Selection: minimum mean per-clip validation answer loss, with the untouched base eligible as epoch zero and earlier epochs winning ties. Greedy generation scores the untouched base and the selected model on identical validation inputs. Invalid responses count as wrong; they are never rewritten using the target.
- Gate: a selected adapter must beat both the paired base and training-majority baselines in correct count and macro F1 over supported validation classes, and get at least one example correct in each supported class. Passing supports development only. Results include class support, source/episode breakdowns and equal-weight episode accuracy.

WHO, Johns Hopkins and METC stay in training. Safe Hands and PSKUS stay in development validation. Reposted/derived clips and recording groups retain their roles. PAHO remains reserved and is not read or packaged. The prepared inputs preserve the reviewed base masks. Expansion overlays, clocks/branding and environmental cues remain a known confound; no new text-clean approval is claimed for them. Participant independence remains unverified. Validation supports only palm, dorsum, interlaced-palm, finger-back and thumb rubbing; fingertips, drying, water contact and insufficient visibility remain untested there.

## Outputs and inspection

Results live in `~/argus-qwen/experiments/argus-qwen8b-v1/run-001/`: smoke/training logs, run and environment records, model revision and weight hashes, every epoch's adapter and losses, base/selected raw predictions, independent metrics and artifact checksums. `training/selected-adapter/` exists only when an adapter beats the base validation loss; if epoch zero wins, the result explicitly retains the base and fails the adapter gate. Future inference requires the pinned base plus adapter; the adapter alone is not a model. This is a new model experiment, not a paired comparison against the old V-JEPA head.

To independently recompute scores after a completed run:

```bash
"$HOME/argus-qwen/.venv-qwen8b/bin/python" scripts/score_qwen8b.py \
  --data data \
  --run "$HOME/argus-qwen/experiments/argus-qwen8b-v1/run-001/training"
```

An interrupted run is preserved; automated resume is not implemented. Review the failure before assigning a fresh run ID. Keep reserved test out of debugging. The next data improvement should add independent performances and missing validation/negative classes under a new reviewed release. Volunteer recording retention needs its own authorization under the existing project policy; live-camera operation still stores metadata only.

## Local reproduction

Use the isolated `.venv-qwen8b-prep` environment for media preparation. Its pinned media libraries are PyAV 16.0.1, Pillow 11.3.0 and NumPy 2.2.6. Processor/adapter CPU checks use Transformers 4.57.6, PEFT 0.17.1, Accelerate 1.11.0 and CPU Torch 2.9.1/Torchvision 0.24.1. The CPU Torch build is intentionally distinct from Hopper's reviewed CUDA runtime.

```bash
.venv-qwen8b-prep/bin/python scripts/prepare_qwen8b.py build
.venv-qwen8b-prep/bin/python scripts/prepare_qwen8b.py verify
PYTHONPATH=scripts .venv-qwen8b-prep/bin/python -m unittest scripts/test_qwen8b.py
.venv-qwen8b-prep/bin/python scripts/prepare_qwen8b.py package
```

Build/package refuse existing destinations. After extracting the transfer packet, `scripts/run_qwen8b.py verify --packet /absolute/path/to/argus-qwen8b-v1` verifies its checksums and pixels. `cpu-check --packet ... --processor /path/to/pinned/tokenizer-and-processor --output /path/to/report.json` checks all 81 examples with the actual processor, including strict answer masking, EOS supervision, context size and video grid, without model weights.

Official references: [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), [Qwen fine-tuning framework](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune), [PEFT quantized adapter training](https://huggingface.co/docs/peft/en/developer_guides/quantization), and [pinned Transformers video processor](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py). The custom minimal trainer uses Transformers and PEFT directly; it does not claim to execute Qwen's upstream trainer.
