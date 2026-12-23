import numpy as np
import pytest

from app import dsp
from app.synthetic import face_trace, finger_trace


def _face(tr):
    return dsp.analyze_face(tr["t"], tr["rgb"], face_present=tr["face_present"],
                            motion=tr["motion"], luma=tr["luma"], clip=tr["clip"], regions=tr.get("regions"))


@pytest.mark.parametrize("hr", [45, 52, 64, 72, 88, 105, 130, 165])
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


def test_works_without_region_colours():
    out = _face(face_trace(hr_bpm=72, seed=9, regions=False))
    assert abs(out["summary"]["hr_bpm"] - 72) <= 3
    assert "region_weights" not in out["summary"]


def test_the_whole_window_is_used():
    # An earlier version analysed only the first 8 s of every 10 s window.
    tr = face_trace(hr_bpm=72, duration_s=10.2, seed=9)
    before = _face(tr)["windows"][0]["snr_db"]
    late = np.array(tr["t"]) > 8500
    for px in [tr["rgb"], *tr["regions"].values()]:
        for i in np.flatnonzero(late):
            px[i] = [px[i][0], px[i][1] * (1 + 0.02 * np.sin(12 * tr["t"][i] / 1000)), px[i][2]]
    assert _face(tr)["windows"][0]["snr_db"] < before - 1


def test_too_short_rejected():
    tr = face_trace(duration_s=5)
    with pytest.raises(ValueError):
        _face(tr)


@pytest.mark.parametrize("hr", [45, 55, 70, 95, 140])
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


# ------------------------------------------------------------------ fusion and tracking

def _tone(hz, n=300, noise=0.0, seed=0):
    x = np.sin(2 * np.pi * hz * np.arange(n) / dsp.FS)
    return x + noise * np.random.default_rng(seed).normal(size=n)


def test_fuse_scales_regions_and_ignores_empty_ones():
    quiet, loud = _tone(1.2), 50 * _tone(1.2)
    x, w = dsp.fuse([quiet, loud, np.zeros(300)])
    assert w[2] == 0 and abs(w.sum() - 1) < 1e-9
    # Both regions contribute equally although one is 50 times larger.
    assert abs(w[0] * quiet.std() - w[1] * loud.std()) < 1e-9
    _, w = dsp.fuse([quiet, quiet, quiet], np.array([1.0, 0.5, 0.0]))
    assert w[0] == pytest.approx(2 / 3) and w[2] == 0


def test_region_quality_prefers_the_region_with_the_pulse():
    good, noisy, dead = _tone(1.2, noise=0.3, seed=1), _tone(1.2, noise=2.0, seed=2), _tone(0, noise=1.0, seed=3)
    segs = [good, noisy, dead]
    q = dsp.region_quality([segs], [dsp.fuse(segs)[0]], [1.2])
    assert q[0] == 1.0 and q[0] > q[1] > q[2]


def test_tracker_ignores_one_bad_window():
    f = np.arange(0.7, 3.0, 0.0073)
    peak = lambda hz, h=1.0: h * np.exp(-0.5 * ((f - hz) / 0.05) ** 2)  # noqa: E731
    shares = np.array([peak(1.2)] * 6 + [peak(1.2, 0.3) + peak(2.3)] + [peak(1.2)] * 6) / 14
    assert np.all(np.abs(dsp.track_rate(shares, f) - 1.2) < 0.02)
    assert f[shares[6].argmax()] > 2.2  # the strongest single peak alone would be wrong


def test_tracker_follows_a_falling_rate():
    f = np.arange(0.7, 3.0, 0.0073)
    true = np.linspace(2.0, 1.5, 21)  # 120 -> 90 bpm in 20 s
    shares = np.array([np.exp(-0.5 * ((f - hz) / 0.05) ** 2) for hz in true]) / 14
    assert np.abs(dsp.track_rate(shares, f) - true).max() < 0.05


def test_steady_rate_removes_a_rate_change():
    n = 900
    hz = np.linspace(2.0, 1.4, n)
    x = np.sin(2 * np.pi * np.cumsum(hz) / dsp.FS)
    starts, length = dsp._window_starts(n, 10.0, 1.0)
    rates = [float(hz[s:s + length].mean()) for s in starts]
    share = lambda y: dsp.power_share(dsp.welch_psd(y, seg_s=30.0)).max()  # noqa: E731
    assert share(dsp.steady_rate(x, rates, starts, length)) > 2 * share(x)


def test_average_ignores_outliers_and_reports_the_end():
    w = [dsp.WindowResult(10.0 + i, hr, None, None, None, 5.0, "good") for i, hr in enumerate([80] * 9 + [160] + [70] * 10)]
    s = dsp._summarize(w)
    assert 74 <= s["hr_bpm"] <= 76 and s["hr_end_bpm"] == 70
    w[-1].level = w[-2].level = w[-3].level = "poor"
    assert dsp._summarize(w)["hr_end_bpm"] is None  # nothing usable near the end


def test_thresholds_match_frontend():
    import re
    from pathlib import Path
    js = (Path(__file__).resolve().parents[2] / "frontend" / "js" / "config.js").read_text()
    block = js[js.index("export const THRESHOLDS"):]
    pairs = dict(re.findall(r"(\w+):\s*(-?[\d.]+)", block))
    assert {k: float(v) for k, v in pairs.items()} == {k: float(v) for k, v in dsp.THRESHOLDS.items()}
    assert float(re.search(r"FILTER_LO = ([\d.]+)", js)[1]) == dsp.FILTER_LO
    assert re.search(r"gain: ([\d.]+), bpm_per_s: ([\d.]+)", js).groups() == (
        f"{dsp.TRACK_GAIN:g}", f"{dsp.TRACK_BPM_PER_STEP:g}")
