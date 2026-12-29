# HiperPulse

**Experimental camera heart-rate estimation with a signal-quality gate and Gemma 4 explanations.**
Built by team KhattaJoos at Hacktoberfest Hack Day KodeKurrent S2 (Jais × Open Science Labs), problem statement *HiperPulse — Experimental Camera Heart Rate*.

> ⚠️ HiperPulse is an experimental wellness prototype. It is **not a medical device**, does not diagnose anything, and does not estimate blood pressure, blood oxygen (SpO₂) or heart rhythm.

**Live demo:** https://hiperpulse-mhj6j.ondigitalocean.app/ · **Demo video:** https://drive.google.com/file/d/1u0lEQ72J1lrtpn9HoiwiS1dmeqzDvGiF/view?usp=drivesdk · **Slides:** https://docs.google.com/presentation/d/1k1gLSulaJgYT4ODqZB7leYHAwoEBVH0F/edit?usp=drivesdk&ouid=101675666630432896970&rtpof=true&sd=true

## What it does

| | |
|---|---|
| **Face mode** | Front camera → MediaPipe Face Landmarker (in the browser) → forehead + cheek skin colour → **POS** algorithm → live pulse waveform and heart-rate estimate |
| **Fingertip mode** | Rear camera + flash → contact PPG from the inverted red channel (stronger signal, higher accuracy) |
| **Sample trace mode** | Replays a saved or synthetic colour trace through the same pipeline — works without a camera |
| **Signal-quality gate** | Every 10 s window is graded Good / Fair / Poor from SNR, face presence, head motion, brightness, over-exposure and POS-vs-CHROM agreement. **Poor → the number is hidden** and the user is told what to fix |
| **Gemma 4 recording coach** | One still frame + quality metrics → Gemma 4 (multimodal) reviews lighting and framing and returns concrete fixes |
| **Gemma 4 session explainer** | Plain-language summary of the result with explicit uncertainty; grounded Q&A about the method |
| **Validation tab** | Log the camera estimate next to a pulse-oximeter reading → MAE, RMSE, MAPE, Pearson r, Bland–Altman plot, CSV export |

### Privacy by design
Video never leaves the device. The browser sends only per-frame colour averages, timestamps and quality metrics; the server re-analyses them and stores nothing. The optional setup check sends a single still frame to the AI provider, only when the user presses the button.

## Architecture

```
Browser (HTTPS)
  getUserMedia ─► MediaPipe Face Landmarker (WASM, vendored) ─► ROI skin RGB + timestamps
  └► JS DSP: resample 30 Hz ─► POS / CHROM / GREEN ─► detrend ─► band-pass ─► Welch ─► SQI
     └► live waveform + gated BPM (canvas)
  POST /api/analyze  {t[], rgb[][], motion[], luma[], clip[]}      (no video)
  POST /api/coach    {one JPEG frame, metrics}                     (opt-in)
  POST /api/explain  {summary numbers}      POST /api/ask {question}
        │
FastAPI on DigitalOcean App Platform (Docker)
  NumPy/SciPy re-analysis (authoritative numbers, same algorithms as the browser)
  Gemma 4 (gemma-4-26b-a4b-it) via Gemini API ─ or ─ Gemma 4 on DigitalOcean Serverless Inference
  Guardrails: JSON-schema validation · medical-term blocklist · "no invented numbers" check
              · timeout + cache + rule-based fallback · per-IP rate limit
```

| Path | Purpose |
|---|---|
| `backend/app/dsp.py` | POS, CHROM, GREEN, smoothness-priors detrending, Butterworth band-pass, Welch HR with harmonic guard, SNR, beat counting, template-matching SQI, quality grading, session analysis |
| `backend/app/llm.py` | Gemma 4 prompts, providers, guardrails, fallbacks |
| `backend/app/main.py` | API, validation of payloads, rate limiting, security headers, static hosting |
| `frontend/js/dsp.js` | Browser mirror of `dsp.py` for the live view (cross-tested against Python) |
| `frontend/js/roi.js` | Face ROI polygons, YCrCb skin filter, fingertip sampling |
| `frontend/js/app.js` | Camera, recording loop, live gating, replay, results, AI calls, validation UI |
| `validation/analyze.py` | Accuracy report + Bland–Altman plot from the exported CSV |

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
cd backend && pytest -q                 # DSP accuracy on synthetic signals, API, guardrails
node --test frontend/tests/*.test.mjs   # browser DSP vs. Python reference
python scripts/make_samples.py          # regenerate synthetic samples + JS reference
```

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

See [VALIDATION.md](VALIDATION.md) for the protocol and our measured results against a fingertip pulse oximeter. For context, in the rPPG-Toolbox benchmark (Liu et al., NeurIPS 2023) POS reaches a mean absolute error of 3.67 bpm (PURE), 4.00 (UBFC-rPPG) and 4.51 (UBFC-Phys), but 12.36 bpm on MMPD, a phone-video dataset with motion and varied lighting — which is why HiperPulse gates on signal quality and hides unreliable numbers.

## Limitations
- Experimental wellness estimate only; not validated for any clinical use.
- Published studies report substantially higher camera-pulse errors for darker skin tones (Fitzpatrick V–VI). Our small team test cannot rule this out.
- Sensitive to dim, uneven or flickering light, motion, talking, video compression, beards, makeup and glasses glare.
- Heart-rate variability, rhythm, blood pressure and SpO₂ are deliberately out of scope.
- Synthetic sample traces are generated test signals, not recordings of people.

## Credits and licence
Original implementation by team KhattaJoos during the Hack Day. Methods, libraries and models we build on are listed in [ATTRIBUTION.md](ATTRIBUTION.md). Code is released under the [MIT licence](LICENSE).
