import numpy as np
import pytest

from app import dsp
from app.synthetic import face_trace, finger_trace


def _face(tr):
    return dsp.analyze_face(tr["t"], tr["rgb"], face_present=tr["face_present"],
                            motion=tr["motion"], luma=tr["luma"], clip=tr["clip"])


@pytest.mark.parametrize("hr", [52, 64, 72, 88, 105, 130])
def test_face_pos_recovers_hr(hr):
    out = _face(face_trace(hr_bpm=hr, seed=hr))
    s = out["summary"]
    assert s["hr_bpm"] is not None
    assert abs(s["hr_bpm"] - hr) <= 3, s


def test_face_quality_good_on_clean_signal():
    out = _face(face_trace(hr_bpm=75, noise=0.001, seed=1))
    assert out["summary"]["level"] == "good"


def test_face_quality_poor_on_noise_only():
    tr = face_trace(hr_bpm=75, amp=0.0, noise=0.004, seed=3)
    out = _face(tr)
    assert out["summary"]["level"] in ("poor", "fair")
    assert out["summary"]["accepted_fraction"] < 0.8


def test_motion_gate_hides_estimate():
    tr = face_trace(hr_bpm=70, seed=4)
    tr["motion"] = [0.2] * len(tr["t"])
    out = _face(tr)
    assert out["summary"]["hr_bpm"] is None
    assert any("hold still" in r.lower() for r in out["summary"]["top_issues"])


def test_dark_light_flagged():
    tr = face_trace(hr_bpm=70, seed=5)
    tr["luma"] = [30.0] * len(tr["t"])
    out = _face(tr)
    assert any("dark" in r.lower() for r in out["summary"]["top_issues"])


def test_pos_beats_green_under_intensity_motion():
    # POS projects out the intensity direction; GREEN does not.
    tr = face_trace(hr_bpm=80, motion=0.01, seed=7)
    out = _face(tr)
    pos_err = [abs(w["hr"] - 80) for w in out["windows"] if w["hr"]]
    green_err = [abs(w["hr_green"] - 80) for w in out["windows"] if w["hr_green"]]
    assert np.median(pos_err) < np.median(green_err)


def test_irregular_timestamps_resampled():
    tr = face_trace(hr_bpm=66, fps=24, seed=8)
    out = _face(tr)
    assert abs(out["summary"]["hr_bpm"] - 66) <= 3


def test_too_short_rejected():
    tr = face_trace(duration_s=5)
    with pytest.raises(ValueError):
        _face(tr)


@pytest.mark.parametrize("hr", [55, 70, 95, 140])
def test_finger_recovers_hr(hr):
    tr = finger_trace(hr_bpm=hr, seed=hr)
    out = dsp.analyze_finger(tr["t"], tr["rgb"], sat=tr["sat"])
    assert abs(out["summary"]["hr_bpm"] - hr) <= 3, out["summary"]
    assert out["summary"]["level"] == "good"


def test_finger_absent_is_poor():
    tr = finger_trace(seed=2)
    rgb = np.array(tr["rgb"])
    rgb[:, 0] = 90  # room-lit scene, no finger: red not dominant
    rgb[:, 1] = 85
    rgb = rgb + np.random.default_rng(0).normal(0, 1, rgb.shape)
    out = dsp.analyze_finger(tr["t"], rgb.tolist())
    assert out["summary"]["hr_bpm"] is None


def test_snr_definition():
    f = np.linspace(0, 5, 501)
    p = np.zeros_like(f)
    p[(f > 1.15) & (f < 1.25)] = 1.0
    p[(f > 2.0) & (f < 4.0)] += 0.001
    snr = dsp.snr_db(dsp.Spectrum(f, p), 1.2)
    assert snr > 10


def test_detrend_removes_slow_drift():
    t = np.arange(0, 20, 1 / 30)
    x = 5 * t + np.sin(2 * np.pi * 1.2 * t)
    y = dsp.detrend(x, 100)
    assert abs(np.polyfit(t, y, 1)[0]) < 0.05


def test_thresholds_match_frontend():
    import re
    from pathlib import Path
    js = (Path(__file__).resolve().parents[2] / "frontend" / "js" / "config.js").read_text()
    block = js[js.index("THRESHOLDS"):]
    pairs = dict(re.findall(r"(\w+):\s*([\d.]+)", block))
    assert {k: float(v) for k, v in pairs.items()} == {k: float(v) for k, v in dsp.THRESHOLDS.items()}
