"""Evidence checks, honest withholding, receipts, stress tests and API wiring."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import dsp, evidence, llm, main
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

KEYS = ("mode", "t", "rgb", "face_present", "motion", "luma", "clip", "sat", "regions", "background", "head")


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
    assert {"region_consensus", "even_light", "periodicity", "largest_gap", "signal_strength",
            "rate_certainty", "light_rhythm", "head_rhythm"} <= set(_checks(a))
    assert a["evidence"]["total"] == 21


def test_clean_finger_passes_every_check():
    a = evidence.analyze(finger_trace(hr_bpm=80, seed=5))
    assert all(c["pass"] for c in a["evidence"]["checks"])
    assert "finger_coverage" in _checks(a) and a["evidence"]["total"] == 13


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


def test_a_short_pause_only_lowers_the_grade():
    tr = face_trace(hr_bpm=72, seed=11)
    keep = [i for i, t in enumerate(tr["t"]) if not 12000 < t < 12600]  # the camera skips 0.6 s
    cut = lambda v: [v[i] for i in keep]  # noqa: E731
    tr = {k: {r: cut(x) for r, x in v.items()} if k == "regions" else cut(v) if isinstance(v, list) else v for k, v in tr.items()}
    a = evidence.analyze(tr)
    assert abs(a["summary"]["hr_bpm"] - 72) <= 2 and a["summary"]["level"] == "fair"
    assert _checks(a)["largest_gap"]["pass"] is False and not _checks(a)["largest_gap"]["critical"]


def test_a_slow_camera_only_lowers_the_grade():
    """Cameras often fall to about 12 frames per second in dim light. Far fewer are not enough."""
    a = evidence.analyze(face_trace(hr_bpm=72, fps=12, seed=11))
    assert abs(a["summary"]["hr_bpm"] - 72) <= 2 and a["summary"]["level"] == "fair"
    assert _checks(a)["frame_rate"]["pass"] is False and not _checks(a)["frame_rate"]["critical"]
    b = evidence.analyze(face_trace(hr_bpm=72, fps=7, seed=11))
    assert b["summary"]["hr_bpm"] is None and "Camera frame rate" in b["summary"]["withheld_by"]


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
        tr["regions"][k] = (np.array(tr["regions"][k]) * (1 + wave[:, None] * dsp.PBV_DIR)).tolist()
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


def test_weak_pulse_needs_a_longer_recording():
    tr = face_trace(hr_bpm=72, amp=0.0005, noise=0.002, duration_s=60, seed=8)
    early = {k: {r: x[:600] for r, x in v.items()} if k == "regions" else v[:600] if isinstance(v, list) else v for k, v in tr.items()}
    a, b = evidence.analyze(early), evidence.analyze(tr)
    assert a["summary"]["hr_bpm"] is None and "One clear rate" in a["summary"]["withheld_by"]
    assert abs(b["summary"]["hr_bpm"] - 72) <= 2 and b["summary"]["certainty"] > a["summary"]["certainty"]


def _lamp_recording(pulse_bpm=75.0, amp=0.003, flicker=0.006):
    """A camera with 10.29 pictures per second and a lamp on 50 Hz mains: the flicker looks like 174 bpm."""
    rng = np.random.default_rng(4)
    t = np.arange(420) / 10.29
    pulse = amp * np.sin(2 * np.pi * pulse_bpm / 60 * t)[:, None] * [0.33, 0.77, 0.53]
    lamp = flicker * np.cos(2 * np.pi * 100 * t)[:, None] * [0.7, 1.0, 2.5]
    skin = lambda s: ([170, 120, 100] * (1 + s * pulse + lamp) * (1 + rng.normal(0, 0.002, (420, 3)))).tolist()  # noqa: E731
    regions = {"forehead": skin(1.0), "left_cheek": skin(1.1), "right_cheek": skin(0.9)}
    return {"mode": "face", "t": (1000 * t).tolist(), "rgb": np.mean(list(regions.values()), axis=0).tolist(),
            "regions": regions, "background": (150 * (1 + rng.normal(0, 0.001, (420, 3)))).tolist()}


def test_lamp_flicker_is_removed_and_never_reported():
    """Happened in the first test next to a smartwatch: 176 bpm instead of 75."""
    a = evidence.analyze(_lamp_recording())
    assert abs(a["summary"]["hr_bpm"] - 75) <= 2
    assert "removed" in _checks(a)["lamp_flicker"]["detail"]
    assert evidence.analyze(_lamp_recording(amp=0.0))["summary"]["hr_bpm"] is None
    same = evidence.analyze(_lamp_recording(pulse_bpm=173))["summary"]  # can't be told apart
    assert same["hr_bpm"] is None and same["rough_bpm"] is None


def test_only_the_undisturbed_part_counts_when_the_light_changes():
    """Happened too: the lamp was visible for 22 s, then the room got brighter and the rate became clear."""
    lamp, calm = _lamp_recording(amp=0.0, flicker=0.004), face_trace(hr_bpm=81, amp=0.0006, noise=0.002, duration_s=35, fps=30, seed=3)
    n = 230  # 22 s
    join = lambda a, b: list(a[:n]) + list(b)  # noqa: E731
    t = join(lamp["t"], lamp["t"][n] + np.asarray(calm["t"]))
    tr = {"mode": "face", "t": t, "rgb": join(lamp["rgb"], calm["rgb"]),
          "regions": {k: join(lamp["regions"][k], calm["regions"][k]) for k in lamp["regions"]},
          "luma": [80.0] * n + [140.0] * len(calm["t"])}
    s = evidence.analyze(tr)["summary"]
    assert abs(s["hr_bpm"] - 81) <= 2
    assert 18 <= s["used_part_s"][0] <= 27 and s["used_part_s"][1] > 50
    assert evidence.steady_part({"t": tr["t"], "luma": [80.0] * len(t)}) is None  # nothing disturbed it


def test_rough_estimate_only_for_a_faint_pulse():
    def apply(sure, failed="rate_certainty", seconds=60.0, mode="face", advisory=""):
        checks = [evidence._check(k, k, "Signal", 0, False, "", "", critical=True) for k in failed.split()]
        checks += [evidence._check(k, k, "Signal", 0, False, "", "") for k in advisory.split()]
        analysis = {"mode": mode, "windows": [{"hr": 80.0}] * 5,
                    "summary": {"hr_bpm": 80.0, "level": "fair", "certainty": sure, "duration_s": seconds}}
        return evidence.apply(analysis, checks)["summary"]
    s = apply(0.75)
    assert s["hr_bpm"] is None and s["rough_bpm"] == 80.0  # never the normal number
    assert apply(0.69)["rough_bpm"] is None and apply(0.75, seconds=30.0)["rough_bpm"] is None
    for other in ("lamp_flicker", "light_rhythm", "head_rhythm", "largest_gap", "in_range"):
        assert apply(0.99, failed=other)["rough_bpm"] is None  # another rhythm, not a faint pulse
    assert apply(0.95, failed="region_consensus")["rough_bpm"] == 80.0
    assert apply(0.75, failed="rate_certainty region_consensus")["rough_bpm"] is None
    assert apply(0.75, advisory="signal_strength pos_chrom")["rough_bpm"] == 80.0
    assert apply(0.75, advisory="half_stability")["rough_bpm"] is None  # both halves have to agree
    assert apply(0.75, advisory="estimator_agreement")["rough_bpm"] is None
    assert apply(0.75, mode="finger")["rough_bpm"] is None
    assert evidence.analyze(face_trace(amp=0.0, seed=5, duration_s=60))["summary"]["rough_bpm"] is None


@pytest.mark.parametrize("mode", ["face", "finger"])
def test_unclear_rate_is_always_hidden(mode):
    for seconds, limit in ((10, 0.9), (30, 0.9), (45, 0.85), (90, 0.8)):  # a longer recording may be a little less certain
        check = lambda v: evidence._certainty_check({"summary": {"certainty": v, "duration_s": seconds}})["pass"]  # noqa: E731
        assert not check(limit - 0.01) and check(limit + 0.001)
    tr = face_trace(amp=0.0, seed=5) if mode == "face" else finger_trace(amp=0.0, seed=5)
    assert _checks(evidence.analyze(tr))["rate_certainty"]["critical"] is True
    assert evidence.analyze(tr)["summary"]["hr_bpm"] is None


def test_flicker_is_rejected_by_pos_but_fools_green():
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=72, seed=11), "flicker"))
    assert abs(a["summary"]["hr_bpm"] - 72) <= 3
    assert abs(a["summary"]["hr_green_last30s"] - 90) <= 3


@pytest.mark.parametrize("hr,seed", [(58, 5), (72, 11), (90, 4)])
def test_coloured_light_is_removed_when_the_wall_shows_it_too(hr, seed):
    a = evidence.analyze(evidence.apply_challenge(face_trace(hr_bpm=hr, seed=seed), "coloured_light"))
    assert abs(a["summary"]["hr_bpm"] - hr) <= 3  # not the 105 bpm of the light


def test_a_rate_that_the_wall_shows_too_is_hidden():
    """No heartbeat at all, only a lamp with the colour of a pulse that the wall shows as well."""
    a = evidence.analyze(evidence.apply_challenge(face_trace(amp=0.0, noise=0.0005, seed=11), "coloured_light"))
    assert a["summary"]["hr_bpm"] is None


def test_coloured_light_documents_the_limitation():
    """A periodic light with the pulse's colour signature that only hits the face passes - this must stay visible."""
    tr = face_trace(hr_bpm=72, seed=11)
    wall = tr["background"]
    changed = evidence.apply_challenge(tr, "coloured_light")
    changed["background"] = wall
    a = evidence.analyze(changed)
    assert abs(a["summary"]["hr_bpm"] - 105) <= 3
    assert a["evidence"]["status"] == "accepted"


def test_the_head_must_not_move_in_the_same_rhythm():
    tr = face_trace(hr_bpm=72, seed=11)
    pulse = dsp.analyze_face(tr["t"], tr["rgb"], regions=tr["regions"])["_signal"]
    beat = np.interp(np.array(tr["t"]) / 1000, np.arange(pulse.size) / dsp.FS, pulse / np.abs(pulse).max())
    for size, hidden in ((0.005, False), (0.15, True)):  # the small recoil of every heartbeat is fine, nodding is not
        nod = copy.deepcopy(tr)
        nod["head"] = [[x, y + size * b] for (x, y), b in zip(tr["head"], beat)]
        a = evidence.analyze(nod)
        assert (a["summary"]["hr_bpm"] is None) is hidden, a["summary"]
        assert _checks(a)["head_rhythm"]["pass"] is not hidden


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
    for key in ("background", "head"):
        tr4 = copy.deepcopy(tr)
        tr4[key][100][1] += 0.01
        assert evidence.signal_sha256(tr4) != h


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
    for key, bad in (("background", [10, 10]), ("background", [10, 300, 10]), ("head", [1, 2, 3]), ("head", [500, 0])):
        p = _payload(face_trace(seed=3))
        p[key][5] = bad
        assert client.post("/api/analyze", json=p).status_code == 422, (key, bad)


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


def test_more_certainty_is_needed_after_a_lamp_was_taken_out():
    assert evidence.certainty_limit(30) == pytest.approx(0.90) and evidence.certainty_limit(90) == pytest.approx(0.80)
    assert evidence.certainty_limit(60, {"_flicker": [{"removed": False}]}) == pytest.approx(0.80)
    assert evidence.certainty_limit(60, {"_flicker": [{"removed": True}]}) == pytest.approx(0.83)


def test_an_even_rhythm_where_a_lamp_shows_up_is_not_a_pulse():
    t = np.arange(1800) / 30
    lamp = np.sin(2 * np.pi * 1.45 * t)
    heart = np.sin(2 * np.pi * (1.45 * t + 0.35 * np.sin(2 * np.pi * 0.05 * t)))
    line = {"freqs": np.array([1.4]), "strengths": np.array([1.0]), "hz": 1.4, "expected": 1.4, "strength": 1.0, "removed": False}

    def check(x, part=slice(0, 1800), expected=1.4):
        return evidence._flicker_check({"_flicker": [line | {"part": part, "expected": expected}], "_hr": 87.0, "_mixes": [x]})

    assert not check(lamp)["pass"]
    assert check(heart)["pass"]  # a heart speeds up and slows down a little
    assert check(lamp, expected=2.0)["pass"]  # no lamp shows up at this rate
    assert check(lamp, part=slice(0, 300))["pass"]  # too short to tell


def test_strong_strobe_light_gives_no_number():
    tr = face_trace(hr_bpm=72, seed=4, duration_s=40)
    strobe = 1 + 0.25 * np.sin(2 * np.pi * 2.0 * np.array(tr["t"]) / 1000)[:, None]
    flash = lambda v: np.clip(np.array(v) * strobe, 0, 255).tolist()  # noqa: E731
    tr |= {"rgb": flash(tr["rgb"]), "regions": {k: flash(v) for k, v in tr["regions"].items()},
           "background": flash(np.full((len(tr["t"]), 3), 110.0))}
    s = evidence.analyze(tr)["summary"]
    assert s["hr_bpm"] is None or abs(s["hr_bpm"] - 72) <= 3
    assert s["rough_bpm"] is None or abs(s["rough_bpm"] - 72) <= 3


def test_a_strong_change_of_the_light_never_breaks_the_analysis():
    for seed, change in ((5, 1.3), (6, 0.4), (7, 2.5)):
        tr = face_trace(amp=0.0, seed=seed, duration_s=40)
        light = np.where(np.array(tr["t"]) < 12000, 1.0, change)[:, None]
        tr["rgb"] = np.clip(np.array(tr["rgb"]) * light, 0, 255).tolist()
        tr["regions"] = {k: np.clip(np.array(v) * light, 0, 255).tolist() for k, v in tr["regions"].items()}
        a = evidence.analyze(tr)
        assert np.isfinite(a["summary"]["certainty"]) and a["summary"]["hr_bpm"] is None


def test_weak_signal_gets_a_best_guess_instead_of_nothing():
    s = evidence.analyze(face_trace(hr_bpm=75, amp=0.0007, noise=0.004, seed=5))["summary"]
    assert s["hr_bpm"] is None and s["rough_bpm"] is None and 42 <= s["weak_bpm"] <= 180
    assert 0 <= s["weak_certainty"] < 0.9
    s = evidence.analyze(face_trace(hr_bpm=72, seed=11))["summary"]
    assert s["hr_bpm"] is not None and s["weak_bpm"] is None and s["weak_certainty"] is None  # never next to a real one


def test_guess_without_enough_good_windows_counts_as_unclear():
    s = {"hr_bpm": None, "certainty": 0.94, "accepted_fraction": 0.3}
    assert evidence._guess_clearness(s) == 0.0
    assert evidence._guess_clearness(s | {"accepted_fraction": 0.8}) == 0.94
    assert evidence._guess_clearness(s | {"accepted_fraction": None}) == 0.0


def test_guess_uses_the_part_that_shows_a_face():
    """The face is there for 20 of 60 seconds: that part is enough for a guess."""
    tr = face_trace(hr_bpm=75, amp=0.0007, noise=0.004, duration_s=60, seed=5)
    tr["face_present"] = [int(x < 20000) for x in tr["t"]]
    s = evidence.analyze(tr)["summary"]
    assert s["hr_bpm"] is None and s["rough_bpm"] is None and 42 <= s["weak_bpm"] <= 180


def test_no_guess_without_a_face_or_finger():
    tr = face_trace(amp=0.0, seed=5)
    tr["face_present"] = [0] * len(tr["t"])
    assert evidence.analyze(tr)["summary"]["weak_bpm"] is None
    tr = finger_trace(amp=0.0, seed=5)
    tr["rgb"] = [[90.0, 90.0, 90.0]] * len(tr["t"])
    assert evidence.analyze(tr)["summary"]["weak_bpm"] is None


def test_the_guess_is_not_the_rate_of_a_lamp():
    """A pulsing lamp hides the number. The guess is the pulse underneath, not the lamp."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
    import simulator
    tr, truth = simulator.session("still_bright", 530001, duration_s=60, rhythm="light")
    first = evidence._analyze_face(tr)
    lamp = first["summary"]["weak_bpm"]
    assert lamp is not None and abs(lamp - np.mean(truth["rate"])) > 10
    guess, clear = evidence._guess_from(tr, [first])
    assert abs(guess - np.mean(truth["rate"])) <= 5 and 0 <= clear <= 1
