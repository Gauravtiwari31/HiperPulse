# Validation

There are three levels of testing here. Only the third one says how accurate HiperPulse is on people, and it is still open.

1. Automatic tests: does the software do what it should?
2. Benchmark on simulated recordings: did a change make the heart rate better or worse?
3. Comparison with a real device on real people.

## 1. Automatic tests

100 Python tests and 13 JavaScript tests, all passing on 22 December 2026.

| Test | Result |
|---|---|
| Face mode finds 52, 64, 72, 88, 105 and 130 bpm in synthetic signals | within ±3 bpm |
| Irregular 24 fps timestamps | within ±3 bpm |
| Fingertip mode finds 55, 70, 95 and 140 bpm | within ±3 bpm, quality Good |
| Noise without a pulse | no Good grade, most windows rejected |
| Head motion above the limit | number hidden, "hold still" shown |
| Dark scene | "too dark" shown |
| POS against GREEN when the light moves | POS error is lower |
| A small accuracy benchmark (`backend/tests/test_accuracy.py`) | fails if a change makes the engine clearly worse |
| Browser code against Python code | same heart rate per window, median difference below 1 bpm |

### In the browser with a real face tracker

We replaced the camera with a drawn face that has a known pulse, and ran the complete live measurement in the browser: face tracking, skin colour, live number and server analysis (22 December 2026, 30 seconds each).

| Simulated person in front of the camera | HiperPulse result |
|---|---|
| 96 bpm | 96 bpm, all 18 checks passed |
| 54 bpm, weak pulse, light flickering at 111 bpm on one cheek | 54 bpm, Fair grade. The flickering cheek was outvoted |
| No pulse | number hidden |

An earlier version passed the same kind of test with a photo of a real face (MediaPipe's test portrait) at 72 bpm, at 96 bpm and without a pulse.

## 2. Benchmark on simulated recordings

`validation/simulator.py` creates recordings with a known heart rate. It includes camera noise, changing light, head movement, talking, darker skin and slow cameras. We set the difficulty with published errors of the POS method on real datasets.

```bash
python validation/benchmark.py                                      # about a minute
python validation/benchmark.py --compare <other version>/backend/app  # two versions, same recordings
```

Result for version 3.0.0 on 840 recordings that were not used for tuning (`--sessions 40 --first-seed 30000`):

| Simulated condition | n | Error before any check (bpm) | Within 5 bpm before any check | Number shown | Error when shown (bpm) | Shown and off by > 5 bpm |
|---|---|---|---|---|---|---|
| bright, still | 40 | 2.30 | 98% | 88% | 0.24 | 0 |
| dim, still | 40 | 3.04 | 92% | 50% | 0.39 | 0 |
| darker skin | 40 | 3.46 | 92% | 38% | 0.30 | 0 |
| one face area disturbed | 40 | 0.35 | 100% | 72% | 0.25 | 0 |
| talking | 40 | 0.42 | 100% | 88% | 0.32 | 0 |
| small movements | 40 | 0.34 | 100% | 88% | 0.26 | 0 |
| light from a screen | 40 | 1.49 | 98% | 52% | 0.35 | 0 |
| slow camera | 40 | 1.47 | 95% | 68% | 0.32 | 0 |
| **all 8 conditions** | 320 | **1.61** | **97%** | **68%** | **0.29** | **0** |
| slow heart, 44–58 bpm | 104 | 4.28 | 88% | 39% | 0.39 | 0 |
| fast heart, 110–170 bpm | 104 | 5.48 | 93% | 43% | 0.30 | 0 |
| one region covered | 104 | 5.10 | 88% | 53% | 0.35 | 0 |
| falling rate, 45 s | 104 | 2.97 | 95% | 59% | 1.45 | 2 |
| no heartbeat at all | 104 | – | – | 1% | – | 1 |

What this tells us:

- A number that is shown is almost always right in the simulation. The price is that dim light and darker skin often get no number.
- When the heart rate is falling, the average of the recording and the last seconds differ. For a comparison with a device, use the last 10 seconds (0.64 bpm error in the falling group).

What it doesn't tell us: the accuracy on people. The simulator only contains problems we thought of.

`validation/compare_versions.py` runs v1, v2 and v3 on the same recordings. In the 8 usual conditions, the average error before any check was 5.3 bpm for v1, 7.5 bpm for v2 and 1.6 bpm for v3. The simulator was written while building v3, so it favours v3. v2 uses GREEN, a simple baseline that its documents describe as weak against light changes and movement.

## 3. Comparison with a real device

**Reference:** a chest strap that measures the heart electrically (Polar H10). Until it arrives, a fingertip pulse oximeter works for first tests.

**For each person:**

1. Explain the test and get written consent. We store colour averages and heart rates, no video.
2. Put on the strap, sit about 50 cm from the camera and rest for one minute.
3. Record 30 seconds for each condition: good front light, normal room light, dim light, talking, and after light exercise (only if the person is healthy and wants to).
4. With an oximeter or a strap app: read the heart rate at the moment the recording ends and save it on the Results tab with "as the recording ended". HiperPulse compares it with its last 10 seconds.
5. Record fingertip mode once on an Android phone.

Export the CSV from the Validation tab to `validation/data/sessions.csv`, then:

```bash
python validation/analyze.py validation/data/sessions.csv
```

This writes `validation/out/report.md` and `validation/out/bland_altman.png` with the average error (MAE), RMSE, bias, limits of agreement and the share within ±5 bpm. Put the face and finger errors into `VALIDATION_MAE_FACE` and `VALIDATION_MAE_FINGER`, so the explanations quote the measured uncertainty.

Always report how many recordings got no number, next to the error. Hiding a bad number is what the app should do, but hiding too many makes it useless.

## Our results on real people

_To be filled in with measured numbers only._

| Condition | People | Recordings | Average error | RMSE | Within ±5 bpm | Number shown |
|---|---|---|---|---|---|---|
| good front light | | | | | | |
| room light | | | | | | |
| dim light | | | | | | |
| talking | | | | | | |
| after exercise | | | | | | |
| fingertip | | | | | | |
