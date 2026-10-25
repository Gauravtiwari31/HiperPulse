# Validation

## 1. Automated tests (synthetic signals)

`backend/tests/test_dsp.py` injects a known pulse into realistic colour traces (illumination drift, sensor noise, irregular frame timing, dropped frames, intensity motion) and checks the pipeline:

| Test | Result |
|---|---|
| Face POS recovers 52, 64, 72, 88, 105, 130 bpm | within ±3 bpm |
| Irregular 24 fps timestamps | within ±3 bpm |
| Fingertip mode recovers 55, 70, 95, 140 bpm | within ±3 bpm, quality Good |
| Noise only (no pulse) | not graded Good; most windows rejected |
| Head motion above threshold | estimate withheld, "hold still" shown |
| Dark scene | "too dark" shown |
| POS vs GREEN under intensity motion | POS error lower |
| Browser JS vs Python per-window HR (`frontend/tests`) | median difference < 1 bpm |

### Browser end-to-end test with a real face tracker
A still portrait (MediaPipe's public test image) was turned into an uncompressed 640×480 30 fps video with a pulse injected along the skin blood-volume colour direction, then fed to Chrome as the camera. The full browser pipeline (MediaPipe landmarks → ROI → skin filter → POS → server re-analysis) produced:

| Injected pulse | HiperPulse result |
|---|---|
| 72 bpm | 72 bpm (middle 50% of windows 71.7–72) |
| 96 bpm | 96 bpm (95.4–95.9) |
| none | **withheld** (SNR below 0 dB) |

These tests show the software works as designed. **They say nothing about accuracy on real people** — that needs the protocol below.

## 2. Accuracy on real people (protocol)

**Reference:** fingertip pulse oximeter with heart-rate display, on the hand not used for fingertip mode.

**Per participant (4 people):**
1. Sit ~50 cm from the laptop webcam, rest 1 minute.
2. Face mode, 30 s, **good front light** (window or lamp in front). When it ends, read the oximeter and enter it on the Results tab ("Save to log").
3. Face mode, 30 s, **normal room light** (ceiling light only).
4. Face mode, 30 s, **slight motion / talking** — shows the quality gate.
5. Fingertip mode on an Android phone, 30 s.
6. Repeat steps 2–5 once more → ~16 sessions per person, ~64 in total.

Export the CSV from the Validation tab into `validation/data/sessions.csv`, then:

```bash
python validation/analyze.py validation/data/sessions.csv
```

This writes `validation/out/report.md` and `validation/out/bland_altman.png` (MAE, RMSE, MAPE, Pearson r, bias ± 1.96 SD, % within ±5 bpm, and the RMSE ≤ max(5 bpm, 10%) yardstick). Put your face/finger MAE into `VALIDATION_MAE_FACE` / `VALIDATION_MAE_FINGER` so Gemma quotes your measured uncertainty.

Report withheld sessions alongside the error numbers: hiding a bad estimate is the intended behaviour, not a failure.

## 3. Our results

_To be filled in with the team's measured numbers (do not invent them)._

| Mode · condition | n | MAE | RMSE | r | Bias (95% LoA) | withheld |
|---|---|---|---|---|---|---|
| face · good light | | | | | | |
| face · room light | | | | | | |
| face · motion/talking | | | | | | |
| fingertip | | | | | | |
