# Johns Hopkins reviewed baseline diagnostic

This diagnostic tests whether the original Qwen3-VL baseline’s WHO technique failures also appear in a second reviewed performance. The [assistant-adjudicated references](pilot-adjudication-review.md) were frozen before inference. This is selected development footage with embedded instructional captions; results cannot establish held-out accuracy or automatic-label reliability.


**October 9 follow-up:** The [curated training-label subset](pilot-training-label-approval.md) now has scoped approval. The [caption/visibility comparison](jhu-caption-visibility.md) runs the next focused diagnostic; prior frozen files and baseline evidence remain intact.

## Fixed protocol

The label-free [inference plan](../data/experiments/jhu-reviewed-excerpts-v1.json) contains 13 excerpts: nine rubbing examples spanning all six techniques, two water-contact examples, one drying example, and one hidden-hands control. Every eligible single-label atomic reference interval contributes one excerpt in chronological order. Visible intervals require 0.5-second boundary margins; starts align to half seconds, with whole-second durations of one to three seconds. The hidden control has no boundary margin. The plan captures 44 native frames at 2 fps from the 30000/1001-fps source. Sample times select the first native frame at or after each target time. All 13 preview sheets were visually inspected before inference.

The model, prompt, label definitions, full-frame 576 × 320 input, 2 fps cadence, NF4 double quantization, BF16 compute, SDPA attention, greedy decoding and 1536-token output cap match the prior WHO short-excerpt baseline. The original Hopper environment and model configuration checksum are required. The source’s native frame rate and 9.6-second original-time offset are the video-specific changes. Wetting and rinsing map to `water_contact` under the existing classifier.

| ID | Clip seconds | Expected action |
| --- | --- | --- |
| J01 | 2.5–4.5 | water_contact |
| J02 | 8.5–10.5 | rub_palms |
| J03 | 12.5–14.5 | rub_dorsum |
| J04 | 16.5–17.5 | rub_dorsum |
| J05 | 20–22 | rub_interlaced_palms |
| J06 | 24–26 | rub_finger_backs |
| J07 | 28–29 | rub_finger_backs |
| J08 | 31.5–32.5 | rub_thumb |
| J09 | 36.5–37.5 | rub_fingertips |
| J10 | 40–41 | rub_fingertips |
| J11 | 44–47 | water_contact |
| J12 | 51–54 | dry_hands |
| J13 | 59–60 | insufficient_visibility |

Expected labels live outside the inference plan and are read by the separate scorer after inference. The frozen 18.4–19.4-second dual-label overlap, transitions, and intervals too short for the sampling rule are recorded as unscored. In particular, the second thumb interval, soap application and towel-mediated closure are not tested. Receiving side, bilateral coverage, full-video boundary detection and procedure compliance are not scored.

## Reproduction

The prepared packet is `outputs/hopper/jhu-reviewed-excerpts-v1.zip`, with adjacent checksum file. Its archive SHA-256 is `6c89adaaf11ce728da4bb79c1ff27fd1abfd5f997a4943098428638c91475be6`; manifest SHA-256 is `b26afbc25a9fb23096467b582d562d4ce321a79fcb4b0a198b306bcb84c185a0`. It includes the frozen references, pinned source code, label-free plan and local preparation evidence. Local RGB hashes are evidence of local decoding, not an assumption of cross-machine pixel equality.

On Hopper, with the packet extracted under `~/argus-qwen/experiments/jhu-reviewed-excerpts-v1`:

```bash
cd ~/argus-qwen
source .venv/bin/activate
bash experiments/jhu-reviewed-excerpts-v1/scripts/hopper/run_jhu_reviewed_excerpts.sh "$PWD"
```

The wrapper checks all 13 processed shapes and temporal grids before loading weights, runs inference into a fresh output directory, saves 44 captured input PNGs and 13 raw responses, invokes the separate scorer, then archives results with a checksum. Run `python3 -m unittest discover -s scripts -p test_pilot_adjudication.py -v` in an environment with Pillow for reference and scorer integrity checks.

The scorer verifies packet and reference hashes, reconstructs the sampling plan, checks native timestamps, source/environment/prompt controls, preprocessing shapes, all captured PNG file and pixel hashes, raw response hashes and reparsed classifications. Invalid or truncated responses count as unsuccessful classifications, including on hidden controls. Captions remain visible in this unchanged full-frame protocol; a correct response may use text despite the prompt’s instruction to ignore it.

## October 9 verified result

Inference completed on Hopper’s RTX 5090 as `jhu_reviewed_excerpts_7fkt36ng`. All 13 responses are structurally valid; 10/13 actions are correct, including 7/9 rubbing excerpts. The [scored evaluation](../data/evaluations/jhu-reviewed-excerpts-7fkt36ng.json) and [archive verification](../data/evaluations/jhu-reviewed-excerpts-7fkt36ng-verified-review.json) preserve the complete result and evidence hashes.

| Class | Correct / excerpts |
| --- | --- |
| Palm rubbing | 1/1 |
| Dorsum rubbing | 2/2 |
| Interlaced palms | 1/1 |
| Finger backs | 2/2 |
| Thumb rubbing | 1/1 |
| Fingertip rubbing | 0/2 |
| Water contact | 2/2 |
| Drying | 1/1 |
| Hidden-hands abstention | 0/1 |

Both fingertip excerpts, J09 and J10, are mislabeled `rub_finger_backs`. Their captured frames show fingertip contact in the opposing palm. J13 is labeled `idle` with `clear` visibility even though its evidence says “no hands are visible.” This is a failed abstention, while procedural-action credit on hidden hands is zero. These are separate measures; zero action credit does not make the idle response correct.

Correct labels also contain unsupported explanations. J04 repeats the wrong receiving hand. J03, J04 and J08 describe contact under running water, although the rubbing views show hands beside the stream; J08 adds “vice versa” beyond its single-side excerpt. All uncertainty fields are empty. Action accuracy does not validate these explanations, side judgments, or confidence.

Model loading took 42.46 seconds; generation took 20.44 seconds across 13 excerpts, with 0.22 seconds of recorded per-excerpt preprocessing. Peak allocated memory was 18.94 GiB, and reserved memory was 19.13 GiB. These are measured run resources, not an on-device or live-coaching latency benchmark.

The 6,700,153-byte result archive has SHA-256 `5fca1c4d95a819532a3294c663fd98d53800ae80c7e26ee488c9f88424521c92`. It and its checksum were downloaded through VS Code into `outputs/hopper/`. All 60 files were preserved: 44 input PNGs, 13 raw responses, `run.json`, and two evaluation files. Local scoring exactly reproduces the Hopper evaluation except its generated timestamp, and the Markdown report is identical. Every captured frame was visually inspected in four contact sheets; all PNG pixel hashes match the frames recorded for Hopper inference.

The source checksum and native sample indices agree across Mac and Hopper. All 44 native RGB hashes and all 44 resized RGB hashes differ across the machines, consistent with the earlier decoder discrepancy. This does not invalidate the internally verified Hopper run, but cross-machine pixel equivalence remains unresolved.

## Decision

Keep the full-frame 2 fps baseline for development and keep automatic training labels unapproved. The second performance gives more correct rubbing labels than the earlier selected WHO diagnostic (7/9 versus 2/5), but different views, examples, durations and visible captions prevent treating that difference as a model improvement. Fingertip confusion persists across both videos, and the second-video hidden control fails.

The next focused diagnostic should compare the same frozen examples with their caption band masked, keeping sampling, hand pixels, model and prompt fixed, and test the absent-hands abstention rule. This would isolate text dependence before scaling annotation. The frozen assistant references can support development review now; they do not establish bilateral completion, procedure compliance or training readiness.
