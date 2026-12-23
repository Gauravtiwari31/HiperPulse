# HiperPulse

**Experimental camera heart-rate estimation with a signal-quality gate, transparent evidence checks and Gemma 4 explanations.**
Built for Open Science Labs.

**Version 3 combines two HiperPulse projects.** It keeps the interface, live camera and POS/CHROM engine of v1, which started in this repository. It adds the evidence-first ideas of v2 ([sg721642/hiperpulse](https://github.com/sg721642/hiperpulse), MIT): named quality checks that can hide the number, agreement between face regions, artifact challenges, guided retakes, local video input and SHA-256 evidence receipts. New in v3 is a more accurate heart-rate engine and a benchmark to test it. [ATTRIBUTION.md](ATTRIBUTION.md) lists what was adopted from v2.

> ⚠️ HiperPulse is an experimental wellness prototype. It is **not a medical device**, does not diagnose anything, and does not estimate blood pressure, blood oxygen (SpO₂) or heart rhythm.

**Live demo:** https://hiperpulse-mhj6j.ondigitalocean.app/

## What it does

| | |
|---|---|
| **Face mode** | Front camera → MediaPipe Face Landmarker (in the browser) → skin colour of the forehead and each cheek → **POS** pulse signal per region, clearer regions count more → live pulse waveform and heart-rate estimate |
| **Fingertip mode** | Rear camera + flash → contact PPG from the inverted red channel (stronger signal, higher accuracy) |
| **Sample trace mode** | Replays a saved or synthetic colour trace through the same pipeline — works without a camera |
| **Recorded video (optional)** | The live camera is the main way to measure. For testing without a camera you can choose a video file: it is decoded and analysed in the browser with its own frame timestamps, never uploaded. Playback slows down automatically if face tracking can't keep up |
| **Signal-quality gate** | Every 10 s window is graded Good / Fair / Poor from SNR, face presence, head motion, brightness, over-exposure and POS-vs-CHROM agreement. **Poor → the number is hidden** and the user is told what to fix |
| **Evidence checks** | Every face result lists 18 named checks (12 for fingertip) with the measured value, the rule and what to do when it fails: recording length, frame rate, longest frame gap, timing steadiness, face presence, head stillness, brightness, over-exposure, even light on both cheeks, spectral-peak clarity, beat-to-beat repetition (autocorrelation), spectrum vs autocorrelation, first vs second half, POS vs CHROM, **forehead / left cheek / right cheek consensus**, pulse signal strength, windows accepted and search range. A weak signal is shown only if every cross-check agrees. *Critical* checks hide the number; the others can only lower the grade |
| **Next attempt** | One prioritised retake tip (timing → light → stillness → agreement → signal) and a comparison with your previous attempt: estimate, checks passed, what got fixed or broke |
| **Stress-test lab** | Re-analyses a deliberately corrupted copy of your recording: *frame dropout* is caught and hidden; *one-sided artifact* is outvoted by the two clean regions, or hidden if they cannot; *flickering lamp* shows POS holding the estimate while the GREEN baseline is fooled; *pulse-coloured light* passes every check on purpose — an honest demonstration that clean checks cannot prove a heartbeat |
| **Evidence receipt** | Downloadable JSON with a SHA-256 hash of the exact numbers analysed, algorithm and build revision, declared (unauthenticated) provenance, every check, stress-test outcomes and the AI text |
| **Gemma 4 recording coach** | One still frame + quality metrics → Gemma 4 (multimodal) reviews lighting and framing and returns concrete fixes |
| **Gemma 4 session explainer** | Plain-language summary of the result with explicit uncertainty; grounded Q&A about the method |
| **Validation tab** | Log the camera estimate next to a pulse-oximeter reading (by default the last 10 seconds against a reading taken as the recording ends) → MAE, RMSE, MAPE, Pearson r, Bland–Altman plot, CSV export |

### Privacy by design
Video never leaves the device. The browser sends only per-frame colour averages, timestamps and quality metrics; the server re-analyses them and stores nothing. The optional setup check sends a single still frame to the AI provider, only when the user presses the button.

## Architecture

```
Browser (HTTPS)
  getUserMedia ─► MediaPipe Face Landmarker (WASM, vendored) ─► ROI skin RGB + timestamps
  └► JS DSP: resample 30 Hz ─► POS per region ─► quality-weighted fusion ─► Welch ─► rate tracking ─► SQI
     └► live waveform + gated BPM (canvas)
  POST /api/analyze   {t[], rgb[][], regions{forehead,left_cheek,right_cheek}, motion[], luma[], clip[]}  (no video)
  POST /api/challenge {kind, trace}          (stress test on a modified copy)
  POST /api/coach     {one JPEG frame, metrics}                     (opt-in)
  POST /api/explain   {summary numbers}      POST /api/ask {question}
        │
FastAPI on DigitalOcean App Platform (Docker)
  NumPy/SciPy re-analysis (authoritative numbers, same algorithms as the browser)
  Evidence layer: named checks · critical gates withhold the number · SHA-256 receipt
  Gemma 4 (gemma-4-26b-a4b-it) via Gemini API ─ or ─ Gemma 4 on DigitalOcean Serverless Inference
  Guardrails: JSON-schema validation · medical-term blocklist · "no invented numbers" check
              · timeout + cache + rule-based fallback · per-IP rate limit
```

| Path | Purpose |
|---|---|
| `backend/app/dsp.py` | POS, CHROM, GREEN, filtering, per-region signals and their fusion, rate tracking over the whole recording, SNR, beat counting, template-matching SQI, quality grading, session analysis |
| `backend/app/evidence.py` | Named evidence checks, honest withholding, retake advice, SHA-256 receipts, stress-test transformations |
| `backend/app/llm.py` | Gemma 4 prompts, providers, guardrails, fallbacks |
| `backend/app/main.py` | API, validation of payloads, rate limiting, security headers, static hosting |
| `frontend/js/dsp.js` | Browser mirror of `dsp.py` for the live view (cross-tested against Python) |
| `frontend/js/roi.js` | Face ROI polygons (overall and per region), pixel selection relative to the person's own skin colour, fingertip sampling |
| `frontend/js/app.js` | Camera, optional video file, recording loop, live gating, replay, results, evidence, stress tests, receipts, AI calls, validation UI |
| `validation/analyze.py` | Accuracy report + Bland–Altman plot from the exported CSV |
| `validation/benchmark.py`, `simulator.py` | Error of the heart-rate engine on simulated recordings with a known answer; compares two versions of the code |
| `validation/compare_versions.py` | v1, v2 and v3 on the same simulated recordings |

## Run locally

Requirements: Python 3.11+ (3.10 works), a browser with camera access. Node 20+ only for the JS tests.

```bash
git clone https://github.com/Gauravtiwari31/HiperPulse.git && cd HiperPulse
python -m venv backend/.venv
# Windows: backend\.venv\Scripts\activate   macOS/Linux: source backend/.venv/bin/activate
pip install -r backend/requirements-dev.txt
cp .env.example .env          # add GEMINI_API_KEY (optional - without it you get rule-based text)
cd backend && uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. Camera access needs `localhost` or HTTPS. To test on a phone, deploy (below) or use a tunnel such as `cloudflared tunnel --url http://localhost:8000`.

### With Docker
```bash
docker build -t hiperpulse .
docker run -p 8080:8080 --env-file .env hiperpulse      # http://localhost:8080
```

### Check your Gemini API key reaches Gemma 4
```bash
python scripts/test_gemma.py            # reads GEMINI_API_KEY from env or .env
```

### Tests
```bash
cd backend && pytest -q                 # DSP accuracy, evidence checks, stress tests, API, guardrails
node --test frontend/tests/*.test.mjs   # browser DSP vs. Python reference
python scripts/make_samples.py          # regenerate synthetic samples + JS reference
python validation/benchmark.py          # accuracy on simulated recordings, about a minute
```

### Protecting the AI quota on a public demo
Set `AI_ACCESS_TOKEN` (v2's `DEMO_TOKEN` also works). Gemma 4 is then used only for requests that carry the key; the header chip shows *key needed* and lets visitors enter it. Without the key, everyone still gets measurements and rule-based explanations.

## Deploy to Render
`render.yaml` is a ready Blueprint (Docker, health check `/health`). In Render choose *New → Blueprint*, pick this repo, then set `GEMINI_API_KEY` and optionally `AI_ACCESS_TOKEN` as secrets.

## Deploy to DigitalOcean App Platform

1. Push this repo to GitHub.
2. Edit `.do/app.yaml` → set `github.repo` to `Gauravtiwari31/HiperPulse` (already set).
3. `doctl apps create --spec .do/app.yaml` (or *Create App → GitHub → this repo*; the root `Dockerfile` is detected automatically).
4. In *Settings → App-Level Environment Variables*, add `GEMINI_API_KEY` and tick **Encrypt**.
5. App Platform serves HTTPS by default, so the camera works on phones.

The image has no OpenCV/MediaPipe server dependencies (tracking runs in the browser), so it avoids the common `libGL.so.1` build failure and fits a 1 GiB instance.

### Gemma 4 providers
| `LLM_PROVIDER` | Needs | Notes |
|---|---|---|
| `gemini` (default when `GEMINI_API_KEY` is set) | `GEMINI_API_KEY` | `gemma-4-26b-a4b-it`; text + image |
| `do` | `DO_MODEL_ACCESS_KEY`, `DO_MODEL` | Gemma 4 on DigitalOcean Serverless Inference (OpenAI-compatible) |
| `none` | – | Deterministic rule-based explanations; no network |

## How accurate is it?

**On real people we don't know yet.** The comparison with a chest strap and a pulse oximeter comes next, and [VALIDATION.md](VALIDATION.md) has the protocol.

On 320 simulated recordings in 8 usual conditions, the average error before any check is 1.6 bpm (v1: 5.3, v2: 7.5). A number is shown for 68% of them, with an average error of 0.3 bpm and none off by more than 5 bpm. These recordings tell us if a change is better or worse. They don't tell us the accuracy on people.

For context, in the rPPG-Toolbox benchmark (Liu et al., NeurIPS 2023) POS reaches a mean absolute error of 3.67 bpm (PURE), 4.00 (UBFC-rPPG) and 4.51 (UBFC-Phys), but 12.36 bpm on MMPD, a phone-video dataset with motion and varied lighting — which is why HiperPulse gates on signal quality and hides unreliable numbers.

## Limitations
- Experimental wellness estimate only; not validated for any clinical use.
- Published studies report substantially higher camera-pulse errors for darker skin tones (Fitzpatrick V–VI). We haven't measured this on people yet.
- Sensitive to dim, uneven or flickering light, motion, talking, video compression, beards, makeup and glasses glare.
- Heart-rate variability, rhythm, blood pressure and SpO₂ are deliberately out of scope.
- Synthetic sample traces are generated test signals, not recordings of people.

## Credits and licence
Original implementation by the HiperPulse contributors. Methods, libraries and models we build on are listed in [ATTRIBUTION.md](ATTRIBUTION.md). Code is released under the [MIT licence](LICENSE).
