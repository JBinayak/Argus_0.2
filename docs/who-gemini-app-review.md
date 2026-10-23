# WHO Gemini app diagnostic

Run and reviewed October 8, 2026 in the installed Gemini desktop app. Selected model: **3.1 Pro**, as displayed by its model menu; the composer showed **Pro** for each submission. The server revision and inference settings are unverified.

**This test shows no overall improvement over the Qwen baseline.** Both classify 2/5 rubbing excerpts and 6/9 total excerpts correctly. Gemini recovers fingertip rubbing, but regresses on palm rubbing. Thumb and finger-back rubbing remain wrong. Both hidden-hand controls correctly abstain, and both other controls match the reference.

Retain the existing development baseline. This result does not support replacing the model or approving automatic training labels. It does not rank these models on other inputs or establish Gemini's performance at native video resolution.

## Results

The [machine-readable comparison](../data/evaluations/who-gemini-app-2026-10-08-comparison.json) records every prediction, evidence string, score, input checksum and limitation. The reference remains pending adjudication.

| ID | WHO trim seconds | Expected | Qwen3-VL-32B | Gemini app Pro |
| --- | --- | --- | --- | --- |
| E01 | 49–52 | Fingertip rubbing | Dorsum rubbing | **Fingertip rubbing** |
| E02 | 30–32 | Insufficient visibility | **Insufficient visibility** | **Insufficient visibility** |
| E03 | 16–19 | Palm rubbing | **Palm rubbing** | Dorsum rubbing |
| E04 | 6–9 | Water contact | **Water contact** | **Water contact** |
| E05 | 42–45 | Thumb rubbing | Palm rubbing | Dorsum rubbing |
| E06 | 0–3 | Other action | **Other action** | **Other action** |
| E07 | 35–38 | Finger-back rubbing | Palm rubbing | Interlaced-palms rubbing |
| E08 | 14–15 | Insufficient visibility | **Insufficient visibility** | **Insufficient visibility** |
| E09 | 22–25 | Dorsum rubbing | **Dorsum rubbing** | **Dorsum rubbing** |

| Measure | Qwen | Gemini app Pro |
| --- | ---: | ---: |
| Schema-valid responses | 9/9 | 9/9 |
| Correct rubbing examples | 2/5 | 2/5 |
| Correct thumb/finger-back/fingertip examples | 0/3 | 1/3 |
| Correct hidden-control abstentions | 2/2 | 2/2 |
| Hidden controls with claimed procedure action | 0 | 0 |
| Correct other controls | 2/2 | 2/2 |
| Correct across all excerpts | 6/9 | 6/9 |

All nine Gemini uncertainty fields are empty, including the three wrong labels. Their explanations describe the chosen wrong technique; explanation text does not independently validate a classification.

## Inputs and execution

- Reused the frozen [nine-excerpt plan](../data/experiments/who-technique-excerpts-v1.json), verified WHO trim checksum and existing classification prompt verbatim. Expected answers were excluded from filenames, preparation manifests and prompts.
- [Preparation script](../scripts/prepare_gemini_app_excerpts.py) invokes the existing local baseline decoder and resizer, selects the same 48 native frames and exports one neutral `E01.mp4`–`E09.mp4` file per excerpt. Each MP4 is 576 × 320, full frame, 2 fps, silent, and has the planned duration. No hand crop is applied. All files fully decode and their frame counts, dimensions, timestamps and hashes pass checks.
- Encoding uses PyAV 18.1.0, Pillow 12.3.0 and libx264 CRF 0 after RGB-to-YUV420 conversion. The exported files are lossless in the encoded YUV representation, but their decoded RGB pixels differ from the source RGB images. Both source and exported RGB hashes are recorded.
- Uploaded each excerpt into its own new Gemini chat, checked its attachment filename and the Pro selector, and submitted the unchanged prompt once. No correction, expected answer, retry or feedback was provided. These were ordinary app chats; cross-chat personalization and backend behavior are unverified.
- Captured each completed JSON code block from the app's accessibility text. E01 was transcribed from its displayed block; E02–E09 were extracted from accessibility snapshots. Capture timestamps are recorded where available, with E01 explicitly null. These are observed app responses, not a server API export.
- Compared with the [verified Qwen excerpt evaluation](who-technique-excerpts-review.md). The fresh 2 fps control in the [October 8 sampling run](who-sampling-review.md) returned identical prediction objects on all nine excerpts. Qwen was not rerun during this app test.

The ignored run folder is `outputs/gemini/who-app-excerpts-2026-10-08/`. It contains the nine videos, preparation manifest, exact prompt, response-capture metadata and nine response text files. Source videos and earlier results remain intact.

## Verification and limits

The [evaluator](../scripts/evaluate_gemini_app_excerpts.py) checks input hashes and prompt equality, validates reference provenance and excerpt bounds, reparses all nine saved responses using the existing classification schema, and computes the comparison. Saved response text matches the capture record; input file checksums still match the preparation manifest. The comparison reproduces except its calculation timestamp.

Gemini's actual frame sampling, resizing, model revision, generation parameters and context handling are opaque. MP4 delivery and RGB-to-YUV conversion differ from Qwen's image-list inputs. Local RGB decoding already differs from the recorded Hopper RGB hashes, as documented in the sampling review. Therefore this is an app comparison on matching excerpt selections and a common prompt, not an isolated model substitution with identical tensors.

No comparable generation time, cost, token count or GPU-memory measurement is available. Manual app interaction time is not inference latency. There is one previously inspected development example per supported rubbing class, with approximate reference boundaries pending adjudication. Interlaced-palms recall, bilateral coverage, full-video localization and procedure compliance are unscored.

If another Gemini diagnostic is pursued, test native-resolution video as a separate input condition and then a separately reviewed performance. Keep the current result as recorded; success on different inputs would not retroactively change this score.

To regenerate inputs in a new folder (requires PyAV and Pillow):

```bash
python3 scripts/prepare_gemini_app_excerpts.py --output-dir outputs/gemini/new-inputs
```

To reproduce scoring of the saved app responses without contacting Gemini:

```bash
python3 scripts/evaluate_gemini_app_excerpts.py \
  --run outputs/gemini/who-app-excerpts-2026-10-08 \
  --output outputs/gemini/reproduced-comparison.json
```
