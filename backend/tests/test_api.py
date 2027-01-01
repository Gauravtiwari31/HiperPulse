import base64
import json

import pytest
from fastapi.testclient import TestClient

from app import llm, main
from app.synthetic import face_trace, finger_trace


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    main._hits.clear()
    llm._cache.clear()
    yield


client = TestClient(main.app)


def _payload(tr):
    return {k: tr[k] for k in ("mode", "t", "rgb", "face_present", "motion", "luma", "clip", "sat")
            if k in tr}


def test_health_and_headers():
    r = client.get("/health")
    assert r.status_code == 200
    assert "camera=(self)" in r.headers["permissions-policy"]
    assert "wasm-unsafe-eval" in r.headers["content-security-policy"]


def test_analyze_face_roundtrip():
    r = client.post("/api/analyze", json=_payload(face_trace(hr_bpm=70, seed=2)))
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["summary"]["hr_bpm"] - 70) <= 3
    assert "not a medical device" in body["disclaimer"]
    assert len(body["waveform"]["t"]) == len(body["waveform"]["y"])
    json.dumps(body)


def test_analyze_finger_roundtrip():
    r = client.post("/api/analyze", json=_payload(finger_trace(hr_bpm=90, seed=3)))
    assert r.status_code == 200, r.text
    assert abs(r.json()["summary"]["hr_bpm"] - 90) <= 3


def test_analyze_rejects_mismatched_lengths():
    p = _payload(face_trace())
    p["luma"] = p["luma"][:-5]
    assert client.post("/api/analyze", json=p).status_code == 422


def test_analyze_rejects_short():
    p = _payload(face_trace(duration_s=4))
    assert client.post("/api/analyze", json=p).status_code == 422


def test_explain_template_when_no_model():
    a = client.post("/api/analyze", json=_payload(face_trace(hr_bpm=64, seed=4))).json()
    r = client.post("/api/explain", json={"mode": "face", "summary": a["summary"],
                                          "windows": [{"level": w["level"]} for w in a["windows"]]})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "template"
    assert str(a["summary"]["hr_bpm"]) in body["result"]["headline"]


def test_coach_requires_jpeg():
    bad = base64.b64encode(b"\x89PNG....").decode()
    assert client.post("/api/coach", json={"image_jpeg_b64": bad}).status_code == 422
    ok = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode()
    r = client.post("/api/coach", json={"image_jpeg_b64": ok, "luma": 40, "motion": 0.1})
    assert r.status_code == 200
    assert any("light" in f.lower() for f in r.json()["result"]["fixes"])


def test_rate_limit(monkeypatch):
    monkeypatch.setitem(main.LIMITS, "ai", (2, 60))
    for _ in range(2):
        assert client.post("/api/ask", json={"question": "how does POS work?"}).status_code == 200
    assert client.post("/api/ask", json={"question": "how does POS work?"}).status_code == 429


# ---------------------------------------------------------------- guardrails with a fake model

def _fake_model(monkeypatch, payload: dict):
    async def fake(prompt, schema, image):
        return json.dumps(payload)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(llm, "_call_gemini", fake)


GOOD = {"headline": "Estimated pulse about 64 bpm", "summary": "Clear signal.",
        "uncertainty": "Windows ranged 63-65 bpm.", "quality_explanation": "Stable.",
        "tips": ["Stay still"]}


def _explain(hr=64.0):
    s = {"hr_bpm": hr, "hr_iqr": [63.0, 65.0], "accepted_fraction": 1.0, "level": "good",
         "duration_s": 30.0, "top_issues": []}
    return client.post("/api/explain", json={"mode": "face", "summary": s, "windows": []}).json()


def test_model_output_accepted(monkeypatch):
    _fake_model(monkeypatch, GOOD)
    body = _explain()
    assert body["source"] == "model"
    assert body["result"]["headline"] == GOOD["headline"]


@pytest.mark.parametrize("bad", [
    "This suggests tachycardia.", "Your blood pressure looks fine.", "SpO2 is 98%.",
    "You may have atrial fibrillation.", "This is a normal resting heart rate.",
    "You seem healthy.", "No diagnosis can be made.",
])
def test_guardrail_blocks_medical_language(monkeypatch, bad):
    _fake_model(monkeypatch, {**GOOD, "summary": bad})
    body = _explain()
    assert body["source"] == "template"
    assert "safety" in body["note"]


def test_guardrail_blocks_invented_numbers(monkeypatch):
    _fake_model(monkeypatch, {**GOOD, "uncertainty": "Typical error is 1.2 bpm."})
    assert _explain()["source"] == "template"


def test_guardrail_blocks_schema_violation(monkeypatch):
    _fake_model(monkeypatch, {"headline": "x"})
    assert _explain()["source"] == "template"


def test_model_json_in_code_fence(monkeypatch):
    async def fake(prompt, schema, image):
        return "```json\n" + json.dumps(GOOD) + "\n```"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setattr(llm, "_call_gemini", fake)
    assert _explain()["source"] == "model"


def test_model_timeout_falls_back(monkeypatch):
    import asyncio

    async def slow(prompt, schema, image):
        await asyncio.sleep(5)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_TIMEOUT_S", "0.1")
    monkeypatch.setattr(llm, "_call_gemini", slow)
    body = _explain()
    assert body["source"] == "template" and "too long" in body["note"]


def test_static_frontend_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "HiperPulse" in r.text
    w = client.get("/vendor/mediapipe/wasm/vision_wasm_internal.wasm")
    assert w.headers["content-type"] == "application/wasm"


def test_updates_never_mix_old_and_new_scripts():
    for path in ("/", "/js/app.js", "/js/config.js", "/css/style.css"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache" and r.headers["etag"]
    again = client.get("/js/app.js", headers={"If-None-Match": client.get("/js/app.js").headers["etag"]})
    assert again.status_code == 304
    assert "cache-control" not in client.head("/vendor/mediapipe/vision_bundle.mjs").headers
