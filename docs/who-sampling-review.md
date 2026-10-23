# WHO paired sampling experiment: verified archive review

Reviewed October 8, 2026. Run: `who_sampling_5fqp7itc`, received in `outputs/hopper/who_sampling_5fqp7itc.tar.gz`.

**Retain 2 fps as the development baseline. Increasing sampling to 8 fps recovers none of the three remaining technique errors, loses one correct hidden-control abstention, takes 36.65% longer for generation and uses 0.74 GiB more peak allocated GPU memory.** The full archive confirms the earlier terminal decision. Automatic technique annotation and training labels remain unapproved.

The [verification record](../data/evaluations/who-sampling-5fqp7itc-verified-review.json) preserves received-file hashes, completed checks, exact resource changes and limitations. Original downloaded files remain unchanged. The [terminal review](who-sampling-terminal-review.md) preserves the earlier findings before the full transfer.

## Verification

- All 18 raw response files match their recorded hashes and text. Reparsing reproduces predictions, evidence, uncertainty, structure errors and truncation flags. All responses are valid and untruncated, using 35–58 tokens against the unchanged 1,536-token limit.
- Both recorded conditions pass the frozen protocol: Qwen3-VL-32B-Instruct, 576 × 320 full frame, original package versions and model config checksum, NF4/BF16, SDPA, greedy generation and token ceilings. Prompts differ only in their sampling-rate statement. All inference-source hashes match local scripts and the transferred bundle.
- The excerpt plan and separate scoring reference match the transfer bundle. Reference provenance checks pass. Expected labels remain separate from the inference plan and prompts.
- Fresh local decoding of the verified WHO video reproduces all 18 native-frame plans, timestamps and metadata. Local RGB hashes reproduce the local preparation, but differ from Hopper's recorded RGB hashes. Within the Hopper run, all 48 control hashes match the corresponding members of the 192 dense samples. Recorded processor dimensions and patch grids retain the requested frame count and 576 × 320 dimensions in both conditions.
- The complete comparison JSON reproduces locally except its calculation timestamp, and the Markdown report reproduces exactly. All terminal predictions, preprocessing records and summaries agree with the received artifacts.
- Shared load/decode measurements and per-excerpt resource values are finite and consistent. Each condition's generation and preprocessing totals equal the sum of its rows; memory peaks equal the corresponding per-excerpt maximum. Received files remain unchanged after verification.

These checks verify received artifacts, recorded execution and correspondence to local native frame selection. Exact cross-machine selected-frame pixels remain unverified: PyAV is recorded as 18.1.0 on both hosts, but the run does not record Pillow or full native decoder/resizer provenance. The archive contains no remote images or tensors with which to inspect the difference, so its cause is unresolved. The paired Hopper comparison remains internally consistent because shared frame hashes match within that run. Remote weight/config contents and processor tensors were not transferred for independent inspection; CUDA inference was not repeated locally. The alternating execution schedule and resource values are recorded telemetry rather than independent hardware measurements.

## Confirmed results

These are classification counts on selected development excerpts, not general accuracy estimates or credited action durations.

| Measure | Fresh 2 fps | 8 fps |
| --- | ---: | ---: |
| Valid, untruncated responses | 9/9 | 9/9 |
| Correct rubbing examples | 2/5 | 2/5 |
| Correct previously missed examples | 1/4 | 1/4 |
| Correct thumb/finger-back/fingertip examples | 0/3 | 0/3 |
| Correct hidden-control abstentions | 2/2 | 1/2 |
| Hidden controls with claimed procedure action | 0 | 0 |
| Correct other controls | 2/2 | 2/2 |
| Generation across nine excerpts | 13.61 s | 18.59 s |
| CPU preprocessing across nine excerpts | 0.20 s | 0.60 s |
| Peak allocated GPU memory | 18.95 GiB | 19.68 GiB |
| Peak reserved GPU memory | 19.30 GiB | 20.33 GiB |

The run records an RTX 5090. Shared model loading took 43.07 seconds and shared video decoding took 6.58 seconds. Generation excludes those shared costs, CPU preprocessing, transfer and other overhead; these values are not end-to-end inference latency. From exact recorded values, 8 fps generation is 36.65% longer, with allocated memory higher by 0.73746 GiB and reserved memory higher by 1.02930 GiB. One alternating paired run is not a repeatable speed benchmark. The slower-kernel warning does not independently quantify a timing penalty.

## Raw responses and decision

All nine fresh baseline prediction objects match the earlier verified short-excerpt run. Both cadences label the fingertip example E01 as dorsum rubbing, thumb example E05 as palm rubbing, and finger-back example E07 as palm rubbing. The explanations also describe the wrong class's geometry. All 18 uncertainty fields are empty, including the wrong answers.

The conditions differ in one class: 8 fps labels hidden-hand E02, clip seconds 30–32, as `idle` with `visibility: clear`. Its explanation says the woman looks down with no visible hand movement. The 2 fps control correctly returns `insufficient_visibility`. Hidden hands do not establish inactivity. `idle` is excluded from procedure-action credit, so the zero credit count remains accurate while abstention regresses.

The candidate gate fails three checks: the remaining three examples do not improve, a previously correct excerpt regresses, and both hidden controls do not abstain. All-valid responses and zero hidden procedure-action credit pass their individual checks. The original gate and received scores need no revision.

This result establishes that the tested denser input does not improve these selected examples. It does not identify the cause of recognition errors or establish that sampling rate is irrelevant to other clips or configurations. There is only one example per supported rubbing class, on a previously inspected performance with approximate reference boundaries pending adjudication. Interlaced-palms recall, bilateral coverage, wetting/rinsing phase and full-video localization remain unscored.

## Next diagnostic

Inspect discriminating hand detail in the three failed excerpts before preparing a hand-focused input comparison. Retain a fresh full-frame 2 fps control and the same model, task and definitions. Define crops from visible hand locations independently of expected technique labels, retain hidden intervals as abstention controls, and record all crop/resizing transforms. This would test another input representation; success here would still require evaluation on a separately reviewed performance before adoption. Human annotation adjudication remains necessary before training.

To reproduce this comparison while preserving downloaded outputs:

```bash
python3 scripts/compare_who_sampling.py \
  --run outputs/hopper/who_sampling_5fqp7itc \
  --output-dir outputs/hopper/who_sampling_5fqp7itc-local-comparison
```

This verifies and scores saved artifacts without loading CUDA or running inference again.
