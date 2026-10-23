# WHO Qwen3.5 comparison

Prepared October 7, 2026. **The first GPU comparison and archive review completed:** see the [verified review](who-model-review.md) of `who_model_compare_WaOHiF1B`. All 18 raw responses pass integrity checks and the full comparison reproduces locally. Qwen3.5 fails the adoption rule because hidden action credit increases; retain the current development baseline. The protocol below compares a fresh Qwen3-VL-32B-Instruct control with official Qwen3.5-27B weights on Hopper's RTX 5090 using the verified 71-second WHO trim.

## Transfer and run

On the Mac, upload the prepared bundle (SSH will ask for your normal authentication):

```bash
scp /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/who-model-experiment.zip sandb@143.226.27.44:~/argus-qwen/
```

In Hopper's terminal:

```bash
cd ~/argus-qwen
mkdir -p experiments
unzip -o who-model-experiment.zip -d experiments
bash experiments/who-model-v1/scripts/hopper/setup_qwen35.sh &&
bash experiments/who-model-v1/scripts/hopper/run_qwen35_comparison.sh
```

The setup checks the recorded baseline package versions, creates `~/argus-qwen/.venv-qwen35` with `--without-pip`, and uses the baseline's pip `--python` option to install pip into the new environment. This supports Debian/Ubuntu Python installations without `ensurepip` and repairs the partial environment left by the original bundle. No system package installation is needed; baseline pip must be 22.3 or newer. See the [official pip documentation](https://pip.pypa.io/en/stable/topics/python-option/). Setup marks the environment ready only after dependencies and the model download succeed; the run script refuses incomplete setup before creating a comparison directory.

Setup downloads the official BF16 checkpoint into `models/Qwen3.5-27B`. Expect roughly 55–60 GB of weights plus disk space for a separate Torch environment. The downloader computes the exact checkpoint size and checks free space, records an immutable Hugging Face revision, and verifies file sizes after download. Downloads can be resumed by rerunning setup. The original `.venv`, existing model and previous experiment outputs remain available. Python 3.10 or newer is required by the new Transformers environment.

The baseline must match the reviewed package versions: Torch 2.11.0+cu128, torchvision 0.26.0+cu128, Transformers 4.57.6, bitsandbytes 0.50.2, qwen-vl-utils 0.0.14 and PyAV 18.1.0. The candidate pins Transformers 5.19.0 and retains those Torch, torchvision, bitsandbytes, vision utility and PyAV versions. Other installed package versions are saved in each run's package inventory. Setup stops on baseline drift so a changed environment cannot silently become the control.

The run script checks all nine windows through each model's actual processor before loading either model. It then runs baseline and candidate in separate processes, releasing baseline GPU memory first, and scores the completed runs. It prints a `Return archive:` path ending in `.tar.gz`. Attach that archive in the chat, or download it from the Mac using the exact printed filename:

```bash
scp sandb@143.226.27.44:~/argus-qwen/outputs/PRINTED_ARCHIVE_NAME.tar.gz /Users/binayakgurubacharya/git/Argus_0.2/outputs/hopper/
```

If preprocessing, loading or generation fails, return the archive anyway; it includes logs and partial diagnostics. A failed or truncated run is never presented as a successful accuracy comparison. Rerunning creates a fresh result directory. If setup itself fails, return its terminal error because no comparison archive exists yet.

## Protocol

- Identical verified clip hash, native frame indices and timestamps, 2 fps, nine overlapping 10-second windows (2-second overlap), final window 64–71 seconds.
- Identical 576 × 320 full-frame images, 16-pixel patches, temporal patch size 2, spatial merge size 2. Processor shapes and grids are asserted, with frame resampling and resizing disabled.
- Identical WHO observation prompt and action definitions; no reviewer labels are passed to inference.
- Both use NF4 double quantization, BF16 compute, GPU 0, SDPA full attention, greedy generation and a 1,536-token output limit. The candidate's hybrid linear-attention implementation is model-specific.
- Qwen3.5 thinking is explicitly disabled through its official chat template. The rendered template must confirm this. This tests its direct-answer configuration; a thinking-enabled experiment would be separate.
- Model, tokenizer, chat template, processor normalization and Transformers version differ. This is a comparison of deployable model configurations; it does not isolate weights alone.

Official compatibility references: [Qwen3.5-27B model card](https://huggingface.co/Qwen/Qwen3.5-27B), [model configuration](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json), [video processor configuration](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/video_preprocessor_config.json), [chat template](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/chat_template.jinja), and [Transformers Qwen3.5 documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5). The completed Hopper archive records successful NF4 inference and passing preprocessing checks, with lower memory use but slower generation for Qwen3.5. Raw outputs and recorded controls have been verified; remote model-weight contents remain outside the received archive. The hybrid model used slower fallback kernels; this first test does not install optional custom CUDA kernels.

## Outputs and decision

Each model saves `run.json`, separate raw responses and `proposals.json`, with generation timings, GPU memory, package versions, model configuration checksum, candidate download revision and input/source provenance. Existing weights are not independently hashed; candidate download file sizes and revision are recorded. The comparator verifies raw response hashes, parsed predictions, exported proposals, frame/window plans, prompts and controls before scoring.

`comparison/report.md` provides technique coverage, hidden-action errors, gaps/conflicts and resource costs. `comparison/comparison.json` also includes full interval comparisons, confusion tables, event timing and hidden-hand diagnostics. Overlap predictions remain separate; each clip second is counted once, and conflicting windows are not voted or stitched. Wetting/rinsing map to water contact for comparison only, so this does not establish phase recognition.

The candidate-improvement rule requires more unanimous correct seconds for the four previously missed techniques, no increase in hidden action credit, complete clip coverage and zero per-window gaps for both models. Boundary timing, conflicts, evidence text and resource costs still need inspection. One previously inspected development performance with approximate reviewer boundaries cannot establish general accuracy. A separately reviewed performance remains necessary before adoption. All outputs have `training_approved: false`.

## Local verification

CPU tests check scoring on explicitly synthetic predictions, protocol drift, thinking control, metadata mutation, response integrity, truncation and the real local clip's decoding. They do not demonstrate GPU feasibility or Qwen3.5 accuracy. Run packaged tests with:

```bash
cd ~/argus-qwen/experiments/who-model-v1
~/argus-qwen/.venv/bin/python -m unittest discover -s scripts -p 'test_who_model_experiment.py' -v
```

The real-clip local test is skipped in the bundle because it contains neither videos nor weights; the run script validates the actual Hopper clip and processors.
