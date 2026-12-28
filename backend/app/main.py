"""HiperPulse API: authoritative re-analysis of colour traces + Gemma 4 explanations.

No video is ever uploaded; the browser sends per-frame colour averages and timestamps.
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import mimetypes
import os
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, model_validator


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

from . import dsp, evidence, llm  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("hiperpulse")

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/javascript", ".js")

MAX_FRAMES = 6000  # ~100 s at 60 fps
MAX_BODY_BYTES = 2_500_000  # a 100 s trace with per-region colours is well under 1 MB
ROOT = Path(__file__).resolve().parents[2]
FRONTEND = Path(os.getenv("FRONTEND_DIR", ROOT / "frontend"))
APP_VERSION = "3.1.4"

app = FastAPI(title="HiperPulse API", version=APP_VERSION,
              description="Experimental camera-based pulse estimation. Not a medical device.")


def _git_sha() -> str:
    """Build revision for evidence receipts: GIT_SHA env, build_info.json, or git."""
    sha = os.getenv("GIT_SHA", "").strip()
    if sha:
        return sha
    info = ROOT / "build_info.json"
    if info.is_file():
        try:
            sha = str(json.loads(info.read_text(encoding="utf-8")).get("git_sha", "")).strip()
        except (OSError, ValueError):
            sha = ""
        if sha:
            return sha
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=2)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


GIT_SHA = _git_sha()


def _access_token() -> str:
    """Optional shared key that protects the AI quota on a public demo."""
    return os.getenv("AI_ACCESS_TOKEN", "").strip() or os.getenv("DEMO_TOKEN", "").strip()


def ai_unlocked(request: Request) -> bool:
    token = _access_token()
    if not token:
        return True
    given = request.headers.get("x-access-token", "")
    return hmac.compare_digest(given.encode(), token.encode())


# --------------------------------------------------------------------------- middleware

CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
       "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
       "style-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; "
       "frame-ancestors 'none'")


@app.middleware("http")
async def body_limit(request: Request, call_next):
    # Count the bytes actually received, so chunked uploads without a Content-Length are
    # bounded too. Starlette replays the cached body to the route handler.
    if request.method == "POST":
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "Request too large."}, status_code=413)
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_BODY_BYTES:
                return JSONResponse({"detail": "Request too large."}, status_code=413)
        request._body = bytes(body)
    return await call_next(request)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["Content-Security-Policy"] = CSP
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    elif not request.url.path.startswith(("/vendor/", "/models/", "/fonts/")):
        # Browsers re-check pages, scripts and styles on every visit (cheap: 304 when unchanged),
        # so an update can never mix old and new files. The large vendored files may be cached.
        resp.headers["Cache-Control"] = "no-cache"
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

Region = Literal["forehead", "left_cheek", "right_cheek"]
Label = Annotated[str, StringConstraints(max_length=80)]


class Trace(BaseModel):
    mode: Literal["face", "finger"] = "face"
    t: list[float] = Field(..., min_length=30, max_length=MAX_FRAMES)
    rgb: list[list[float]] = Field(..., min_length=30, max_length=MAX_FRAMES)
    face_present: list[float] | None = Field(None, max_length=MAX_FRAMES)
    motion: list[float] | None = Field(None, max_length=MAX_FRAMES)
    luma: list[float] | None = Field(None, max_length=MAX_FRAMES)
    clip: list[float] | None = Field(None, max_length=MAX_FRAMES)
    sat: list[float] | None = Field(None, max_length=MAX_FRAMES)
    # Optional per-region colour (forehead and each cheek): the pulse is measured in each region
    # and combined by signal quality, and the regions have to agree.
    regions: dict[Region, list[list[float]]] | None = None
    # Optional references without a heartbeat: the colour of the wall behind the person and the
    # head position (in outer eye distances, relative to the start). They expose false rhythms.
    background: list[list[float]] | None = Field(None, max_length=MAX_FRAMES)
    head: list[list[float]] | None = Field(None, max_length=MAX_FRAMES)
    # Lamps flicker at twice the mains frequency. The browser knows it from its time zone.
    mains_hz: Literal[50, 60] | None = None
    reference_bpm: float | None = Field(None, ge=30, le=220)
    synthetic: bool = False
    # Where the trace came from, recorded in the evidence receipt (declared, not verified).
    source: Literal["camera", "video", "sample", "import"] | None = None

    @model_validator(mode="after")
    def _shapes(self):
        n = len(self.t)
        if len(self.rgb) != n or any(len(px) != 3 for px in self.rgb):
            raise ValueError("rgb must be a list of [R, G, B] with one entry per timestamp")
        for name in ("face_present", "motion", "luma", "clip", "sat"):
            v = getattr(self, name)
            if v is not None and len(v) != n:
                raise ValueError(f"{name} must have one entry per timestamp")
        for name, arr in (self.regions or {}).items():
            if len(arr) != n or any(len(px) != 3 for px in arr):
                raise ValueError(f"regions.{name} must be [R, G, B] with one entry per timestamp")
        for name, size in (("background", 3), ("head", 2)):
            v = getattr(self, name)
            if v is not None and (len(v) != n or any(len(px) != size for px in v)):
                raise ValueError(f"{name} must have {size} values per timestamp")
        if any(not -100 <= v <= 100 for xy in (self.head or []) for v in xy):
            raise ValueError("head positions must be between -100 and 100 eye distances")
        for arr in [self.rgb, *(self.regions or {}).values(), self.background or []]:
            if any(not 0 <= v <= 255 for px in arr for v in px):
                raise ValueError("colour values must be between 0 and 255")
        if (max(self.t) - min(self.t)) > 120_000:
            raise ValueError("recording longer than 120 s")
        return self

    def as_dict(self) -> dict:
        return self.model_dump(exclude={"reference_bpm", "synthetic", "source"})


class Summary(BaseModel):
    hr_bpm: float | None = None
    rough_bpm: float | None = None
    # Best guess when the number is hidden. It failed the checks and may be far off.
    weak_bpm: float | None = None
    weak_certainty: float | None = None
    hr_iqr: list[float] | None = None
    accepted_fraction: float | None = None
    level: Literal["good", "fair", "poor"]
    duration_s: float | None = None
    snr_db_last30s: float | None = None
    certainty: float | None = Field(None, ge=0, le=1)
    pos_chrom_median_diff: float | None = None
    top_issues: list[str] = Field(default_factory=list, max_length=8)
    failed_checks: list[Label] = Field(default_factory=list, max_length=24)
    withheld_by: list[Label] = Field(default_factory=list, max_length=24)
    checks_passed: int | None = Field(None, ge=0, le=50)
    checks_total: int | None = Field(None, ge=0, le=50)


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


class ChallengeRequest(BaseModel):
    kind: Literal["dropout", "one_sided", "flicker", "coloured_light"]
    trace: Trace


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=300)
    summary: Summary | None = None
    mode: Literal["face", "finger"] = "face"


# --------------------------------------------------------------------------- routes

@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok", "version": APP_VERSION, "algorithm": evidence.ALGORITHM,
            "git_sha": GIT_SHA, "llm_provider": llm.provider(), "model": llm.model_name()}


@app.get("/api/config")
def config():
    return {"thresholds": dsp.THRESHOLDS, "evidence_rules": evidence.RULES, "hr_band_hz": dsp.HR_BAND,
            "llm_provider": llm.provider(), "model": llm.model_name(),
            "ai_key_required": bool(_access_token()),
            "version": APP_VERSION, "algorithm": evidence.ALGORITHM, "git_sha": GIT_SHA,
            "challenges": {k: {kk: vv for kk, vv in v.items() if kk != "modes"} | {"modes": list(v["modes"])}
                           for k, v in evidence.CHALLENGES.items()},
            "validation_mae": {"face": llm._validation_mae("face"),
                               "finger": llm._validation_mae("finger")},
            "disclaimer": llm.DISCLAIMER}


def _run_analysis(trace_dict: dict) -> dict:
    try:
        return evidence.analyze(trace_dict)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def _stamp(out: dict, trace: Trace) -> dict:
    out["reference_bpm"] = trace.reference_bpm
    out["synthetic"] = trace.synthetic
    out["source"] = trace.source
    out["receipt"].update({"app_version": APP_VERSION, "git_sha": GIT_SHA,
                           "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.post("/api/analyze")
def analyze(trace: Trace, request: Request):
    rate_limit(request, "analyze")
    return _stamp(_run_analysis(trace.as_dict()), trace)


@app.post("/api/challenge")
def challenge(req: ChallengeRequest, request: Request):
    """Re-analyse a deliberately corrupted copy of a trace (the original is untouched)."""
    rate_limit(request, "analyze")
    try:
        modified = evidence.apply_challenge(req.trace.as_dict(), req.kind)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    out = _stamp(_run_analysis(modified), req.trace)
    out["synthetic"] = True
    spec = evidence.CHALLENGES[req.kind]
    out["challenge"] = {"kind": req.kind, "title": spec["title"], "description": spec["description"],
                        "expect": spec["expect"]}
    return out


@app.post("/api/explain")
async def explain(req: ExplainRequest, request: Request):
    rate_limit(request, "ai")
    analysis = {"mode": req.mode, "summary": req.summary.model_dump(),
                "windows": [w.model_dump() for w in req.windows],
                "reference_bpm": req.reference_bpm}
    facts, allowed = llm.explain_inputs(analysis)
    out = await llm.generate("explain", llm.explain_prompt(facts), llm.EXPLAIN_SCHEMA,
                             llm.explain_template(facts), allowed_numbers=allowed,
                             locked=not ai_unlocked(request))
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
                             llm.coach_template(metrics), image=img, locked=not ai_unlocked(request))
    out["disclaimer"] = llm.DISCLAIMER
    return out


@app.post("/api/ask")
async def ask(req: AskRequest, request: Request):
    rate_limit(request, "ai")
    facts, allowed = (llm.explain_inputs({"mode": req.mode, "summary": req.summary.model_dump(),
                                          "windows": []})
                      if req.summary else (None, [0, 0.7, 3.0, 3.7, 4, 4.5, 5, 12, 13, 14, 30, 42, 180]))
    out = await llm.generate("ask", llm.ask_prompt(req.question.strip(), facts), llm.ASK_SCHEMA,
                             llm.ask_template(), allowed_numbers=allowed, locked=not ai_unlocked(request))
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
