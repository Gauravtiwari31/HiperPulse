# Validation

There are three levels of testing here. Only the third one says how accurate HiperPulse is on people, and it is still open.

1. Automatic tests: does the software do what it should?
2. Benchmark on simulated recordings: did a change make the heart rate better or worse?
3. Comparison with a real device on real people.

## 1. Automatic tests

138 Python tests and 17 JavaScript tests, all passing on 28 December 2026.

| Test | Result |
|---|---|
| Face mode finds 52, 64, 72, 88, 105 and 130 bpm in synthetic signals | within ±3 bpm |
| Irregular 24 fps timestamps | within ±3 bpm |
| Fingertip mode finds 55, 70, 95 and 140 bpm | within ±3 bpm, quality Good |
| Noise without a pulse | no Good grade, most windows rejected |
| Head motion above the limit | number hidden, "hold still" shown |
| Dark scene | "too dark" shown |
| The app's method against GREEN when the brightness moves | the app's error is lower |
| Coloured lamp that pulses on the face and the wall | taken out, the true rate is shown |
| Heart rate that rises or falls | can still count as one clear rate |
| Light that suddenly changes, a strobe light, or missing pictures | the analysis always finishes, without a wrong number |
| Rough estimate | only for a faint pulse, never when the rhythm could be a lamp or the head |
| A small accuracy benchmark (`backend/tests/test_accuracy.py`) | fails if a change makes the engine clearly worse |
| Browser code against Python code | same heart rate per window, median difference below 1 bpm |

### In the browser with a real face tracker

We replaced the camera with a drawn face that has a known pulse, and ran the complete live measurement in the browser: face tracking, skin colour, live number, server analysis with the automatic length, and the camera switching itself off (28 December 2026).

| Simulated person in front of the camera | HiperPulse result |
|---|---|
| 96 bpm | 96 bpm after 30 seconds, all 21 checks passed |
| 54 bpm, weak pulse, light flickering at 111 bpm on one cheek | 54 bpm after 30 seconds, Fair grade. The flickering cheek was outvoted |
| 72 bpm, coloured lamp pulsing at 100 bpm on the face and the wall | 72 bpm after 30 seconds. The lamp was taken out |
| 70 bpm, extremely faint pulse | 70 bpm after 30 seconds, Fair grade |
| 80 bpm, weak light, 10 pictures per second, a lamp goes on after 14 seconds | 80 bpm after 30 seconds, Fair grade |
| 72, 78 and 66 bpm, three measurements in a row on one page | 72, 78 and 66 bpm |
| No pulse | number hidden after 90 seconds |
| No pulse, the light changes | number hidden after 90 seconds |

An earlier version passed the same kind of test with a photo of a real face (MediaPipe's test portrait) at 72 bpm, at 96 bpm and without a pulse.

## 2. Benchmark on simulated recordings

`validation/simulator.py` creates recordings with a known heart rate. It includes camera noise, changing light, head movement, talking, darker skin and slow cameras.

For version 3.1 we made it harder. Recordings from a real laptop camera had much more colour noise than we had assumed, so the simulator now copies that noise. The heart rate also rises and falls by a few bpm, as it does in people at rest. Numbers from older versions of this page can't be compared with the ones below.

```bash
python validation/benchmark.py                                      # about a minute
python validation/benchmark.py --compare <other version>/backend/app  # two versions, same recordings
```

**Version 3.1.3 against 3.1.2.** With the automatic length, as in the app, on 256 recordings (`--first-seed 300000` and `310000`). 3.1.2 stopped after at most 60 seconds, 3.1.3 stops after at most 90.

| | 3.1.2 | 3.1.3 |
|---|---|---|
| Recordings with an exact number | 65% | **70%** |
| Recordings with a rough estimate instead | – | **7%** |
| Recordings with any number | 65% | **77%** |
| Average error of the exact numbers | 0.7 bpm | **0.7 bpm** |
| Average error of the rough estimates | – | **1.0 bpm** |
| Numbers off by more than 5 bpm | 0 | **0** |
| Average recording time | 45 s | **55 s** |
| 256 recordings without a heartbeat: numbers shown | 0 | **0 exact, 1 rough** |

By condition, exact plus rough: bright 91%, slow camera 88%, light from a screen 81%, talking 78%, small movements 78%, one face area disturbed 75%, dim 72%, darker skin 53%.

With 30 seconds, 3.1.3 gives the same numbers as 3.1.2 or hides a few more of them, because the lamp check got stricter (36% → 35% shown).

**Version 3.1.1 against 3.0.0.** Result on 1536 recordings that were not used for tuning (`--sessions 48 --first-seed 160000`). Each cell shows version 3.0.0 → 3.1.1 on the same recordings.

| Simulated condition | n | Error before any check (bpm) | Within 5 bpm before any check | Number shown | Error when shown (bpm) | Shown and off by > 5 bpm |
|---|---|---|---|---|---|---|
| **automatic length, as in the app** | 128 | **8.4 → 2.5** | **66 → 91%** | **11 → 63%** | **1.3 → 0.6** | **0 → 0** |
| automatic length, no heartbeat at all | 128 | – | – | 0 → 0% | – | 0 → 0 |
| **30 seconds, all 8 conditions** | 384 | **12.4 → 5.4** | **61 → 82%** | **11 → 36%** | **1.3 → 0.7** | **0 → 0** |
| bright, still | 48 | 7.5 → 4.4 | 71 → 92% | 21 → 67% | 1.2 → 0.7 | 0 → 0 |
| dim, still | 48 | 15.8 → 3.8 | 56 → 85% | 4 → 35% | 0.4 → 0.5 | 0 → 0 |
| darker skin | 48 | 23.5 → 12.7 | 35 → 63% | 2 → 6% | 0.9 → 0.7 | 0 → 0 |
| one face area disturbed | 48 | 11.8 → 5.0 | 69 → 85% | 13 → 44% | 1.0 → 0.6 | 0 → 0 |
| talking | 48 | 9.3 → 3.0 | 67 → 88% | 10 → 40% | 1.6 → 0.9 | 0 → 0 |
| small movements | 48 | 7.2 → 6.2 | 75 → 73% | 17 → 23% | 1.9 → 0.7 | 0 → 0 |
| light from a screen | 48 | 13.0 → 1.5 | 58 → 94% | 6 → 35% | 1.3 → 1.0 | 0 → 0 |
| slow camera | 48 | 11.1 → 6.4 | 54 → 79% | 13 → 38% | 1.1 → 0.3 | 0 → 0 |
| no heartbeat at all | 128 | – | – | 1 → 0% | – | 1 → 0 |
| slow heart, 44–58 bpm | 128 | 18.0 → 14.4 | 44 → 60% | 2 → 10% | 0.8 → 1.4 | 0 → 0 |
| fast heart, 110–170 bpm | 128 | 30.8 → 7.8 | 52 → 88% | 4 → 47% | 0.6 → 0.5 | 0 → 0 |
| one region covered | 128 | 16.0 → 11.3 | 45 → 68% | 4 → 16% | 1.8 → 0.7 | 0 → 0 |
| falling rate, 45 s | 128 | 21.1 → 6.0 | 51 → 79% | 7 → 50% | 2.0 → 1.1 | 0 → 0 |
| lamp that pulses like a heart | 128 | 27.6 → 15.2 | 12 → 47% | 43 → 20% | 26.6 → 0.7 | 52 → 0 |
| moving to music | 128 | 13.2 → 12.3 | 50 → 57% | 9 → 14% | 1.7 → 0.6 | 0 → 0 |

What this tells us:

- Measuring for longer helps most. After 30 seconds 36% of the recordings have a number, after at most 60 seconds 63%. The average recording time went down from 57 to 46 seconds, because the app stops as soon as the rate is clear.
- A number that is shown is almost always right in the simulation. The price is that many recordings get no number. It happens most often with darker skin: with the automatic length, 6 of 16 got a number (3.0.0: none).
- Slow hearts are still the weak point. The app hides 90% of those numbers after 30 seconds, so they need the longer recording.
- None of the 256 recordings without a heartbeat got a number here. In an earlier round 1 of 240 did, and we made the rule for short recordings stricter because of that. It can still happen.
- When the heart rate is falling, the average of the recording and the last seconds differ. For a comparison with a device, use the last 10 seconds (1.4 bpm error in the falling group).
- Between 10 and 30 frames per second, the frame rate makes little difference. Below 9 the app hides the number.

**Lamp flicker.** In the first test next to a smartwatch, the watch showed 75–76 bpm and version 3.1.1 showed 176 bpm. Lamps on 50 Hz mains flicker 100 times per second. The camera took 10.29 pictures per second in weak light, and at that speed the flicker looks like a steady rhythm of 175 bpm. Version 3.1.2 works out from the camera speed where the flicker would show up, takes it out, and never reports a rate that could be the lamp. The same recording now gives 74 bpm. On 120 simulated recordings with a flickering lamp and a slow camera, wrong numbers went down from 17 to 2. The two that are left have a lamp with almost the same colour as the pulse. The table above is unchanged: 160 of 160 usual recordings gave the same result in both versions.

Version 3.1.3 goes further. A lamp flickers perfectly evenly, but a heart always speeds up and slows down a little, so an even rhythm where a lamp could show up is no longer accepted. The app also uses the mains frequency of your region, and it notices when the camera changes its speed during the recording. In a new test with slow cameras (64 recordings per group), wrong numbers went from 5 to 0 with a lamp in the room, and from 6 to 0 with a lamp and no heartbeat at all. The price: with a lamp and a slow camera, 42% (3.1.2: 53%) of the 40-second recordings get an exact number. More light on the face avoids the problem.

**Changing light.** The first live tests also showed that one switch of a lamp could spoil a whole recording. If the number would be hidden, 3.1.3 now also tries the longest calm part of at least 25 seconds. We found two crashes with extreme test recordings (sudden light changes, long camera pauses) and fixed both. 256 extreme recordings now all finish.

**Several measurements in a row.** Since 3.1 the camera switches itself off after each measurement. When it started again, old frame times stayed in memory. The app then said "Moving" all the time and hid good numbers from the second measurement on. 3.1.3 starts with a clean clock every time.

**Best guess for weak signals.** Since 3.1.4 a recording that fails the checks still shows a small number, marked as a best guess. We tested 256 new recordings (`first seed 540000`, half with the automatic length, half with 30 seconds). 107 of them only got a guess:

| How clear the signal was | Guesses | Within 5 bpm |
|---|---|---|
| at least 65% | 39 | 87% |
| below 65%, shown as "very uncertain" | 68 | 60% |

A guess is no measurement. Without any heartbeat the app now shows a guess as well, and it means nothing then. 31 of 32 such recordings were marked "very uncertain". If a pulsing lamp or nodding hides the number, that rhythm is taken out before guessing: in 73 such recordings the guess was right 61 times, before that 2 times. The benchmark and the accuracy table on the Validation tab don't count guesses.

If the face is only visible for part of the recording, the guess uses that part. In 64 simulated recordings with the face visible for 30-70% of the time, every one got a number. In fingertip mode, 13 of the 13 clearer guesses were within 5 bpm, and 25 of the 49 marked "very uncertain" (64 simulated recordings with 0-3% of the normal pulse strength).

What it doesn't tell us: the accuracy on people. The simulator only contains problems we thought of, and its colour noise comes from one camera.

`validation/compare_versions.py` runs v1, v2 and v3 on the same recordings. In the 8 usual conditions with 30 seconds, the average error before any check was 14.3 bpm for v1, 14.8 bpm for v2 and 5.8 bpm for v3 (`--first-seed 110000`). The simulator was written while building v3, so it favours v3. v2 uses GREEN, a simple baseline that its documents describe as weak against light changes and movement.

## 3. Comparison with a real device

**Reference:** a chest strap that measures the heart electrically (Polar H10). Until it arrives, a fingertip pulse oximeter works for first tests.

**For each person:**

1. Explain the test and get written consent. We store colour averages and heart rates, no video.
2. Put on the device, sit about 50 cm from the camera and rest for one minute. Put a lamp in front of the face. In weak light a webcam slows down to about 10 pictures per second, and the app then says "add light".
3. Record 30 seconds for each condition: good front light, normal room light, dim light, talking, and after light exercise (only if the person is healthy and wants to).
4. With an oximeter or a strap app: read the heart rate at the moment the recording ends and save it on the Results tab with "as the recording ended". HiperPulse compares it with its last 10 seconds. Save it also when the app shows no number, so we can count those too.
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
