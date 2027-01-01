# Attribution

HiperPulse is an original implementation. The signal-processing code (`backend/app/dsp.py`, `frontend/js/dsp.js`) was written from the published papers below; no source code was copied from other rPPG projects.

## The two HiperPulse projects
HiperPulse 3 merges v1, which started in this repository, with v2, a second HiperPulse project: [github.com/sg721642/hiperpulse](https://github.com/sg721642/hiperpulse) (MIT licence, © 2026 HiperPulse Contributors). From v2 we adopted, and re-implemented for the POS/CHROM pipeline, these ideas: an explicit list of named quality gates with honest withholding (`BPM: null`), cheek-to-cheek (here forehead/left/right) consensus, an autocorrelation cross-estimator, half-split stability, timing-gap and jitter gates, artifact challenge experiments (timing dropout, conflicting patch, shared periodic light), guided retake advice with comparison to the previous attempt, local video ingestion, SHA-256 signal receipts with provenance labels, an optional demo access key for the AI endpoints, a request-size limit, build provenance in the health endpoint, CI and a Render blueprint. The interface, face tracking and signal processing come from v1 and were developed further for v3.

## Methods (papers)
| Method | Reference | Used in |
|---|---|---|
| POS | W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic principles of remote PPG," *IEEE TBME* 64(7):1479–1491, 2017 | primary pulse extraction |
| CHROM | G. de Haan, V. Jeanne, "Robust pulse rate from chrominance-based rPPG," *IEEE TBME* 60(10):2878–2886, 2013 | agreement check; SNR definition |
| GREEN | W. Verkruysse, L. O. Svaasand, J. S. Nelson, "Remote plethysmographic imaging using ambient light," *Optics Express* 16(26), 2008 | teaching baseline |
| Detrending | M. P. Tarvainen, P. O. Ranta-aho, P. A. Karjalainen, "An advanced detrending method with application to HRV analysis," *IEEE TBME* 49(2), 2002 | pre-filtering |
| Colour change of blood (PBV) | G. de Haan, A. van Leest, "Improved motion robustness of remote-PPG by using the blood volume pulse signature," *Physiol. Meas.* 35(9), 2014 | adaptive colour mix; synthetic test signals |
| Background as a reference for the light | X. Li, J. Chen, G. Zhao, M. Pietikäinen, "Remote heart rate measurement from face videos under realistic situations," *CVPR* 2014 | idea behind using the wall in the adaptive colour mix |
| Weighting face regions by signal quality | M. Kumar, A. Veeraraghavan, A. Sabharwal, "DistancePPG: Robust non-contact vital signs monitoring using a camera," *Biomed. Opt. Express* 6(5), 2015 | idea behind the fusion of forehead and cheeks |
| Tracking the rate over time | Q. Zhu, M. Chen, C.-W. Wong, M. Wu, "Adaptive multi-trace carving for robust frequency tracking in forensic applications," *IEEE TIFS* 16, 2021 | idea behind the path search through all windows |
| Certainty of the tracked rate | L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proc. IEEE* 77(2):257–286, 1989 | forward–backward algorithm behind the "One clear rate" check |
| Separate weights for every frequency | J. Capon, "High-resolution frequency-wavenumber spectrum analysis," *Proc. IEEE* 57(8):1408–1418, 1969 | joint mixes of two regions and the wall (server only) |
| Natural changes of a resting heart rate | D. Nunan, G. R. H. Sandercock, D. A. Brodie, "A quantitative systematic review of normal values for short-term heart rate variability in healthy adults," *PACE* 33(11):1407–1417, 2010 | size of the changes in the simulator |
| Head movement caused by the heartbeat | G. Balakrishnan, F. Durand, J. Guttag, "Detecting pulse from head motions in video," *CVPR* 2013 | why the head-rhythm check tolerates very small movements |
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
- AI coding assistants were used during development. The contributors reviewed and tested the code and are responsible for it.
