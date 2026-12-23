"""Evidence checks, honest withholding, receipts, stress tests and API wiring."""
import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import evidence, llm, main
from app.synthetic import face_trace, finger_trace


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.delenv("AI_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("DEMO_TOKEN", raising=False)
    main._hits.clear()
    llm._cache.clear()
    yield


client = TestClient(main.app)

KEYS = ("mode", "t", "rgb", "face_present", "motion", "luma", "clip", "sat", "regions")


def _payload(tr):
    return {k: tr[k] for k in KEYS if k in tr}


def _checks(a):
    return {c["id"]: c for c in a["evidence"]["checks"]}


# ------------------------------------------------------------------ checks

@pytest.mark.parametrize("hr,seed", [(48, 5), (55, 1), (72, 2), (96, 3), (130, 4)])
def test_clean_face_passes_every_check(hr, seed):
    a = evidence.analyze(face_trace(hr_bpm=hr, seed=seed))
    failed = [c["id"] for c in a["evidence"]["checks"] if not c["pass"]]
    assert failed == []
    assert a["evidence"]["status"] == "accepted"
    assert abs(a["summary"]["hr_bpm"] - hr) <= 3
    assert {"region_consensus", "even_light", "periodicity", "largest_gap", "signal_strength"} <= set(_checks(a))


def test_clean_finger_passes_every_check():
    a = evidence.analyze(finger_trace(hr_bpm=80, seed=5))
    assert all(c["pass"] for c in a["evidence"]["checks"])
    assert "finger_coverage" in _checks(a)


def test_every_check_is_explained():
    a = evidence.analyze(face_trace(hr_bpm=70, seed=6))
    for c in a["evidence"]["checks"]:
        assert c["label"] and c["rule"] and c["action"] and c["group"] in evidence.GROUPS


def test_noise_only_is_withheld():
    a = evidence.analyze(face_trace(hr_bpm=72, amp=0.0, seed=21))
    assert a["summary"]["hr_bpm"] is None
    assert a["evidence"]["status"] == "withheld"
    assert a["summary"]["withheld_by"]


def test_advisory_failure_downgrades_but_keeps_number():
    tr = face_trace(hr_bpm=72, seed=8)
    tr["motion"] = [0.05] * len(tr["t"])  # advisory head-motion check fails, windows stay fair
    a = evidence.analyze(tr)
    assert _checks(a)["head_motion"]["pass"] is False
    assert a["summary"]["level"] in ("fair", "poor")


def test_uneven_light_flagged():
    tr = face_trace(hr_bpm=72, seed=9)
    tr["regions"]["left_cheek"] = [[r * 0.6, g * 0.6, b * 0.6] for r, g, b in tr["regions"]["left_cheek"]]
    c = _checks(evidence.analyze(tr))["even_light"]
    assert c["pass"] is False and "shadow" in c["action"]


def test_without_regions_consensus_is_skipped():
    tr = face_trace(hr_bpm=72, seed=10, regions=False)
    a = evidence.analyze(tr)
    assert "region_consensus" not in _checks(a)
    assert a["summary"]["hr_bpm"] is not None


# ------------------------------------------------------------------ stress tests

def test_challenges_never_modify_the_original():
    tr = face_trace(hr_bpm=72, seed=11)
    before = copy.deepcopy(tr)
    for kind in evidence.CHALLENGES:
        evidence.apply_challenge(tr, kind)
    assert tr == before


def test_dropout_trips_timing_and_withholds():
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=72, seed=11), "dropout"))
    assert a["summary"]["hr_bpm"] is None
    assert _checks(a)["largest_gap"]["pass"] is False


def test_finger_dropout_withholds():
    a = evidence.analyze(evidence.apply_challenge(finger_trace(hr_bpm=66, seed=13), "dropout"))
    assert a["summary"]["hr_bpm"] is None


@pytest.mark.parametrize("hr,seed", [(64, 1), (72, 11), (84, 3)])
def test_one_sided_artifact_is_outvoted(hr, seed):
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=hr, seed=seed), "one_sided"))
    assert abs(a["summary"]["hr_bpm"] - hr) <= 3  # the 111 bpm flicker on one cheek is not reported
    w = a["summary"]["region_weights"]
    assert w["right_cheek"] < 0.2 < min(w["forehead"], w["left_cheek"])


def test_two_corrupted_regions_never_give_a_wrong_number():
    tr = face_trace(hr_bpm=72, seed=11)
    ts = np.array(tr["t"]) / 1000
    for k, hz in (("right_cheek", 1.85), ("left_cheek", 2.4)):
        wave = 0.03 * np.sin(2 * np.pi * hz * ts)
        tr["regions"][k] = (np.array(tr["regions"][k]) * (1 + wave[:, None] * evidence.PBV_DIR)).tolist()
    hr = evidence.analyze(tr)["summary"]["hr_bpm"]
    assert hr is None or abs(hr - 72) <= 3


@pytest.mark.parametrize("region", ["forehead", "left_cheek", "right_cheek"])
def test_covered_region_does_not_spoil_the_result(region):
    tr = face_trace(hr_bpm=72, seed=14)
    n = len(tr["t"])
    tr["regions"][region] = (60 + np.random.default_rng(1).normal(0, 0.05, (n, 3))).tolist()  # hair: dark and still
    a = evidence.analyze(tr)
    assert abs(a["summary"]["hr_bpm"] - 72) <= 3
    assert a["summary"]["region_weights"][region] < 0.1


@pytest.mark.parametrize("seed", range(30, 36))
def test_no_heartbeat_gives_no_number(seed):
    a = evidence.analyze(face_trace(amp=0.0, noise=0.003, motion=0.004, seed=seed))
    s = a["summary"]
    assert s["hr_bpm"] is None and s["hr_iqr"] is None and s["hr_end_bpm"] is None


def test_weak_signal_needs_every_cross_check():
    def check(cid, ok=True):
        return {"id": cid, "label": cid, "pass": ok}
    every = [check(c) for c in evidence.CONFIRMATIONS]
    strong, weak = ({"windows": [{"snr_db": v}] * 5} for v in (2.0, -0.6))
    assert evidence._strength_check(strong, [])["pass"]
    assert evidence._strength_check(weak, every)["pass"]
    assert not evidence._strength_check(weak, every[:-1])["pass"]
    assert not evidence._strength_check(weak, every[:-1] + [check(evidence.CONFIRMATIONS[-1], False)])["pass"]


def test_flicker_is_rejected_by_pos_but_fools_green():
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=72, seed=11), "flicker"))
    assert abs(a["summary"]["hr_bpm"] - 72) <= 3
    assert abs(a["summary"]["hr_green_last30s"] - 90) <= 3


def test_coloured_light_documents_the_limitation():
    """A periodic light with the pulse's colour signature passes - this must stay visible."""
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=72, seed=11), "coloured_light"))
    assert abs(a["summary"]["hr_bpm"] - 105) <= 3
    assert a["evidence"]["status"] == "accepted"


def test_one_sided_needs_regions_and_face_mode():
    with pytest.raises(ValueError):
        evidence.apply_challenge(face_trace(seed=1, regions=False), "one_sided")
    with pytest.raises(ValueError):
        evidence.apply_challenge(finger_trace(seed=1), "flicker")
    with pytest.raises(ValueError):
        evidence.apply_challenge(face_trace(seed=1), "nope")


# ------------------------------------------------------------------ receipts & advice

def test_signal_hash_is_stable_and_sensitive():
    tr = face_trace(hr_bpm=72, seed=12)
    h = evidence.signal_sha256(tr)
    assert h == evidence.signal_sha256(copy.deepcopy(tr)) and len(h) == 64
    tr2 = copy.deepcopy(tr)
    tr2["rgb"][100][1] += 0.01
    assert evidence.signal_sha256(tr2) != h
    tr3 = copy.deepcopy(tr)
    tr3["rgb"][100][1] += 0.0001  # below the 3-decimal canonical rounding
    assert evidence.signal_sha256(tr3) == h


def test_retake_advice_priorities():
    def chk(cid):
        return {"id": cid, "label": cid, "pass": False, "action": "do x", "critical": False}
    assert evidence.retake_advice([chk("brightness"), chk("largest_gap")])["category"] == "timing"
    assert evidence.retake_advice([chk("head_motion"), chk("even_light")])["category"] == "light"
    assert evidence.retake_advice([chk("region_consensus")])["category"] == "agreement"
    assert evidence.retake_advice([])["category"] == "none"


# ------------------------------------------------------------------ API

def test_api_analyze_returns_evidence_and_receipt():
    r = client.post("/api/analyze", json={**_payload(face_trace(hr_bpm=70, seed=2)), "source": "sample"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["evidence"]["total"] == len(body["evidence"]["checks"]) > 10
    assert body["receipt"]["algorithm"] == evidence.ALGORITHM
    assert len(body["receipt"]["signal_sha256"]) == 64
    assert body["source"] == "sample"
    assert not [k for k in body if k.startswith("_")]


def test_api_challenge_roundtrip():
    tr = _payload(face_trace(hr_bpm=72, seed=11))
    r = client.post("/api/challenge", json={"kind": "one_sided", "trace": tr})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["challenge"]["kind"] == "one_sided"
    assert body["synthetic"] is True and abs(body["summary"]["hr_bpm"] - 72) <= 3
    tr.pop("regions")
    assert client.post("/api/challenge", json={"kind": "one_sided", "trace": tr}).status_code == 422


def test_api_rejects_bad_regions_and_colours():
    p = _payload(face_trace(seed=3))
    p["regions"]["left_cheek"] = p["regions"]["left_cheek"][:-3]
    assert client.post("/api/analyze", json=p).status_code == 422
    p = _payload(face_trace(seed=3))
    p["rgb"][5] = [300, 10, 10]
    assert client.post("/api/analyze", json=p).status_code == 422


def test_body_limit():
    big = b'{"t": [' + b"1," * 1_400_000 + b"1]}"
    r = client.post("/api/analyze", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_health_reports_build():
    body = client.get("/api/health").json()
    assert body["algorithm"] == evidence.ALGORITHM and body["version"]
    assert client.get("/api/config").json()["ai_key_required"] is False


def test_ai_access_key(monkeypatch):
    monkeypatch.setenv("AI_ACCESS_TOKEN", "s3cret")
    a = client.post("/api/analyze", json=_payload(face_trace(hr_bpm=64, seed=4))).json()
    req = {"mode": "face", "summary": a["summary"], "windows": []}
    assert client.get("/api/config").json()["ai_key_required"] is True
    locked = client.post("/api/explain", json=req).json()
    assert locked.get("locked") is True and locked["source"] == "template"
    ok = client.post("/api/explain", json=req, headers={"X-Access-Token": "s3cret"}).json()
    assert not ok.get("locked")


def test_explain_mentions_failed_checks_when_withheld():
    tr = evidence.apply_challenge(face_trace(hr_bpm=72, seed=11), "dropout")
    a = client.post("/api/analyze", json=_payload(tr)).json()
    r = client.post("/api/explain", json={"mode": "face", "summary": a["summary"], "windows": []}).json()
    assert "longest frame gap" in r["result"]["uncertainty"].lower()
