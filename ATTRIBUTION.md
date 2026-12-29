# Attribution

HiperPulse is an original implementation written during the Hack Day. The signal-processing code (`backend/app/dsp.py`, `frontend/js/dsp.js`) was written from the published papers below; no source code was copied from other rPPG projects.

## Methods (papers)
| Method | Reference | Used in |
|---|---|---|
| POS | W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic principles of remote PPG," *IEEE TBME* 64(7):1479–1491, 2017 | primary pulse extraction |
| CHROM | G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG," *IEEE TBME* 60(10):2878–2886, 2013 | agreement check; SNR definition |
| GREEN | W. Verkruysse, L. O. Svaasand, J. S. Nelson, "Remote plethysmographic imaging using ambient light," *Optics Express* 16(26), 2008 | teaching baseline |
| Detrending | M. P. Tarvainen, P. O. Ranta-aho, P. A. Karjalainen, "An advanced detrending method with application to HRV analysis," *IEEE TBME* 49(2), 2002 | pre-filtering |
| PBV skin vector | G. de Haan, A. van Leest, "Improved motion robustness of remote-PPG by using the blood volume pulse signature," *Physiol. Meas.* 35(9), 2014 | synthetic test signals only |
| Skin colour model | D. Chai, K. N. Ngan, "Face segmentation using skin-color map in videophone applications," *IEEE TCSVT* 9(4), 1999 | YCrCb skin filter ranges |
| Benchmarks & default parameters | X. Liu et al., "rPPG-Toolbox: Deep Remote PPG Toolbox," NeurIPS 2023 Datasets & Benchmarks — https://github.com/ubicomplab/rPPG-Toolbox | parameter choices (1.6 s window, λ = 100, 0.7–3 Hz), benchmark numbers quoted in the docs. Used as a reference only; no toolbox code is included (its RAIL licence is respected). |
| Skin-tone bias evidence | "Demographic bias in public remote photoplethysmography datasets," *npj Digital Medicine* 8:593, 2025 (and works cited therein) | limitations |
| Smartphone HR yardstick | Yan et al., "Resting and Postexercise Heart Rate Detection From Fingertip and Facial Photoplethysmography Using a Smartphone Camera," *JMIR mHealth uHealth*, 2017 | validation criterion wording |

## Software
| Component | Licence | Notes |
|---|---|---|
| [MediaPipe Tasks Vision](https://github.com/google-ai-edge/mediapipe) `@mediapipe/tasks-vision@0.10.35` (vendored in `frontend/vendor/mediapipe`) | Apache-2.0 | face landmarks in the browser |
| MediaPipe Face Landmarker model `face_landmarker.task` (float16, v1) (vendored in `frontend/models`) | Apache-2.0 | |
| FastAPI, Starlette, Pydantic, Uvicorn | MIT / BSD-3-Clause | API server |
| NumPy, SciPy | BSD-3-Clause | signal processing |
| google-genai (Google Gen AI Python SDK) | Apache-2.0 | Gemini API client |
| httpx | BSD-3-Clause | DigitalOcean Inference client |
| [Instrument Serif](https://github.com/Instrument/instrument-serif) (vendored in `frontend/fonts`, licence in `frontend/fonts/OFL.txt`) | SIL Open Font License 1.1 | display type for numbers and headings |
| Matplotlib (dev only) | PSF-based (Matplotlib licence) | validation plots |

## AI model
- **Gemma 4** (`gemma-4-26b-a4b-it`), Google DeepMind, open weights under **Apache-2.0**, accessed through the Gemini API (or DigitalOcean Serverless Inference). Used for the recording coach, session explanations and method Q&A. All numbers shown to users are computed by our own code; the model only explains them, and its output passes our guardrails.

## Hosting
- DigitalOcean App Platform.

## Development tools
- AI coding assistants were used during development, as permitted by the event rules. The team reviewed, tested and is responsible for all code.
