"""HiperPulse API: authoritative re-analysis of colour traces + Gemma 4 explanations.

No video is ever uploaded; the browser sends per-frame colour averages and timestamps.
"""
from __future__ import annotations

import base64
import logging
import mimetypes
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator


def _load_dotenv():
    """Minimal .env loader for local development (production uses real env vars)."""
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            if value.strip():
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

from . import dsp, llm  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("hiperpulse")

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")

MAX_FRAMES = 6000  # ~100 s at 60 fps
FRONTEND = Path(os.getenv("FRONTEND_DIR", Path(__file__).resolve().parents[2] / "frontend"))

app = FastAPI(title="HiperPulse API", version="1.0.0",
              description="Experimental camera-based pulse estimation. Not a medical device.")


# --------------------------------------------------------------------------- middleware

CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
       "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
       "style-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; "
       "frame-ancestors 'none'")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


_hits: dict[tuple[str, str], deque] = defaultdict(deque)
LIMITS = {"analyze": (30, 60), "ai": (int(os.getenv("AI_RATE_PER_MIN", "10")), 60)}


def client_ip(request: Request) -> str:
    # DigitalOcean App Platform forwards the real client address in this header.
    for h in ("do-connecting-ip", "x-forwarded-for"):
        v = request.headers.get(h)
        if v:
            return v.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request, bucket: str):
    n, window = LIMITS[bucket]
    q = _hits[(bucket, client_ip(request))]
    now = time.monotonic()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= n:
        raise HTTPException(429, "Too many requests - please wait a minute.")
    q.append(now)


# --------------------------------------------------------------------------- models

class Trace(BaseModel):
    mode: Literal["face", "finger"] = "face"
    t: list[float] = Field(..., min_length=30, max_length=MAX_FRAMES)
    rgb: list[list[float]] = Field(..., min_length=30, max_length=MAX_FRAMES)
    face_present: list[float] | None = Field(None, max_length=MAX_FRAMES)
    motion: list[float] | None = Field(None, max_length=MAX_FRAMES)
    luma: list[float] | None = Field(None, max_length=MAX_FRAMES)
    clip: list[float] | None = Field(None, max_length=MAX_FRAMES)
    sat: list[float] | None = Field(None, max_length=MAX_FRAMES)
    reference_bpm: float | None = Field(None, ge=30, le=220)
    synthetic: bool = False

    @model_validator(mode="after")
    def _shapes(self):
        n = len(self.t)
        if len(self.rgb) != n or any(len(px) != 3 for px in self.rgb):
            raise ValueError("rgb must be a list of [R, G, B] with one entry per timestamp")
        for name in ("face_present", "motion", "luma", "clip", "sat"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError(f"{name} must have one entry per timestamp")
        if (max(self.t) - min(self.t)) > 120_000:
            raise ValueError("recording longer than 120 s")
        return self


class Summary(BaseModel):
    hr_bpm: float | None = None
    hr_iqr: list[float] | None = None
    accepted_fraction: float | None = None
    level: Literal["good", "fair", "poor"]
    duration_s: float | None = None
    snr_db_last30s: float | None = None
    pos_chrom_median_diff: float | None = None
    top_issues: list[str] = Field(default_factory=list, max_length=8)


class WindowLite(BaseModel):
    level: Literal["good", "fair", "poor"]


class ExplainRequest(BaseModel):
    mode: Literal["face", "finger"] = "face"
    summary: Summary
    windows: list[WindowLite] = Field(default_factory=list, max_length=200)
    reference_bpm: float | None = Field(None, ge=30, le=220)


class CoachRequest(BaseModel):
    image_jpeg_b64: str = Field(..., max_length=600_000)
    luma: float | None = Field(None, ge=0, le=255)
    clip: float | None = Field(None, ge=0, le=1)
    motion: float | None = Field(None, ge=0, le=10)
    face_present: float | None = Field(None, ge=0, le=1)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=300)
    summary: Summary | None = None
    mode: Literal["face", "finger"] = "face"


# --------------------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": llm.provider(), "model": llm.model_name()}


@app.get("/api/config")
def config():
    return {"thresholds": dsp.THRESHOLDS, "hr_band_hz": dsp.HR_BAND,
            "llm_provider": llm.provider(), "model": llm.model_name(),
            "validation_mae": {"face": llm._validation_mae("face"),
                               "finger": llm._validation_mae("finger")},
            "disclaimer": llm.DISCLAIMER}


@app.post("/api/analyze")
def analyze(trace: Trace, request: Request):
    rate_limit(request, "analyze")
    try:
        if trace.mode == "face":
            out = dsp.analyze_face(trace.t, trace.rgb, face_present=trace.face_present,
                                   motion=trace.motion, luma=trace.luma, clip=trace.clip)
        else:
            out = dsp.analyze_finger(trace.t, trace.rgb, sat=trace.sat)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    out["reference_bpm"] = trace.reference_bpm
    out["synthetic"] = trace.synthetic
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.post("/api/explain")
async def explain(req: ExplainRequest, request: Request):
    rate_limit(request, "ai")
    analysis = {"mode": req.mode, "summary": req.summary.model_dump(),
                "windows": [w.model_dump() for w in req.windows],
                "reference_bpm": req.reference_bpm}
    facts, allowed = llm.explain_inputs(analysis)
    out = await llm.generate("explain", llm.explain_prompt(facts), llm.EXPLAIN_SCHEMA,
                             llm.explain_template(facts), allowed_numbers=allowed)
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.post("/api/coach")
async def coach(req: CoachRequest, request: Request):
    rate_limit(request, "ai")
    try:
        img = base64.b64decode(req.image_jpeg_b64.split(",")[-1], validate=True)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, "image must be base64-encoded JPEG") from e
    if not img.startswith(b"\xff\xd8"):
        raise HTTPException(422, "image must be a JPEG")
    metrics = {k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in req.model_dump(exclude={"image_jpeg_b64"}).items()}
    # The frame is only forwarded to the model and never written to disk or logs.
    out = await llm.generate("coach", llm.coach_prompt(metrics), llm.COACH_SCHEMA,
                             llm.coach_template(metrics), image=img)
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.post("/api/ask")
async def ask(req: AskRequest, request: Request):
    rate_limit(request, "ai")
    facts, allowed = (llm.explain_inputs({"mode": req.mode, "summary": req.summary.model_dump(),
                                          "windows": []})
                      if req.summary else (None, [0, 0.7, 3.0, 3.7, 4, 4.5, 5, 12, 13, 14, 30, 42, 180]))
    out = await llm.generate("ask", llm.ask_prompt(req.question.strip(), facts), llm.ASK_SCHEMA,
                             llm.ask_template(), allowed_numbers=allowed)
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.exception_handler(ValueError)
async def value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# --------------------------------------------------------------------------- frontend

if FRONTEND.is_dir():
    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")

    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
