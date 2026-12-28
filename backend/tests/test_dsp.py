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
    # POS and the adaptive mix take out changes of pure brightness; GREEN does not.
    tr = face_trace(hr_bpm=80, seed=7)
    shade = 0.01 * dsp.bandpass(np.random.default_rng(7).normal(size=len(tr["t"])), dsp.FS, 0.7, 3.0)
    rgb = np.array(tr["rgb"]) * (1 + shade[:, None])
    snr = lambda x: dsp.snr_db(dsp.welch_psd(dsp.pulse_filter(x, dsp.SNR_BAND)), 80 / 60)  # noqa: E731
    assert min(snr(dsp.pos(rgb)), snr(dsp.adaptive_mix(rgb))) > 0 > snr(dsp.green(rgb))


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
    x = _tone(1.2, n=300, noise=0.2)
    before = dsp.welch_psd(x, seg_s=10.0).psd
    x[245:] = 0
    after = dsp.welch_psd(x, seg_s=10.0).psd
    assert after.max() < 0.97 * before.max()


def test_a_short_disturbance_cannot_drown_the_pulse():
    tr = face_trace(hr_bpm=72, seed=9)
    before = _face(tr)["summary"]["snr_db_last30s"]
    for px in [tr["rgb"], *tr["regions"].values()]:
        for i in np.flatnonzero((np.array(tr["t"]) > 12000) & (np.array(tr["t"]) < 13000)):  # one second, 10 times the pulse
            px[i] = [px[i][0], px[i][1] * (1 + 0.04 * np.sin(12 * tr["t"][i] / 1000)), px[i][2]]
    out = _face(tr)
    assert abs(out["summary"]["hr_bpm"] - 72) <= 2 and out["summary"]["snr_db_last30s"] > before - 4


@pytest.mark.parametrize("make", [face_trace, finger_trace])
def test_shorter_than_one_window_gives_no_number(make):
    tr = make(duration_s=9.5)
    out = dsp.analyze_face(tr["t"], tr["rgb"], regions=tr["regions"], background=tr["background"]) if "regions" in tr else dsp.analyze_finger(tr["t"], tr["rgb"])
    assert out["windows"] == [] and out["summary"]["hr_bpm"] is None and out["summary"]["certainty"] == 0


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


def _windows(x):
    return np.array([x[s:s + 300] for s in range(0, len(x) - 299, 30)])


def test_fusion_scales_regions_and_ignores_empty_ones():
    quiet, loud = _tone(1.2), 50 * _tone(1.7)
    w = dsp.cut_windows([quiet, loud, np.zeros(300)], [0], 300)
    # Both regions contribute equally although one is 50 times larger.
    assert np.allclose(w[0].std(axis=1), [1, 1, 0])
    x = dsp.fuse(w, np.array([1.0, 1.0, 1.0]))[0]
    assert np.corrcoef(x, quiet)[0, 1] == pytest.approx(np.corrcoef(x, loud)[0, 1], abs=0.02)
    assert np.corrcoef(dsp.fuse(w, np.array([1.0, 0.0, 0.5]))[0], quiet)[0, 1] == pytest.approx(1)


def test_region_quality_prefers_the_region_with_the_pulse():
    good, noisy, dead = _tone(1.2, noise=0.3, seed=1), _tone(1.2, noise=2.0, seed=2), _tone(0, noise=1.0, seed=3)
    w = dsp.cut_windows([good, noisy, dead], [0], 300)
    q = dsp.region_quality(w, dsp.fuse(w, np.ones(3)), [1.2])
    assert q[0] == 1.0 and q[0] > q[1] > q[2]


def _colours(n, seed, *, pulse, light, noise=0.002):
    """Skin and wall: the same coloured light change on both, the pulse only on the skin."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / dsp.FS
    beat = pulse * np.sin(2 * np.pi * 1.2 * t)[:, None] * dsp.PBV_DIR
    shift = light * np.sin(2 * np.pi * 1.6 * t + 1)[:, None] * np.array([-0.6, 0.4, 1.0])
    skin = np.array([150.0, 110, 95]) * (1 + beat + shift + noise * rng.normal(size=(n, 3)))
    return skin, np.array([90.0, 95, 100]) * (1 + shift + noise * rng.normal(size=(n, 3)))


def _peak_bpm(x):
    return 60 * dsp.peak_frequency(dsp.welch_psd(dsp.pulse_filter(x, dsp.SNR_BAND), seg_s=10.0))


def test_adaptive_mix_removes_light_changes_that_the_wall_shows_too():
    skin, wall = _colours(900, 1, pulse=0.002, light=0.01)
    assert _peak_bpm(dsp.pos(skin)) == pytest.approx(96, abs=2)  # POS alone follows the lamp
    assert _peak_bpm(dsp.adaptive_mix(skin, wall)) == pytest.approx(72, abs=2)


def test_adaptive_mix_works_without_a_wall_and_with_a_dead_channel():
    skin, _ = _colours(900, 2, pulse=0.004, light=0.0)
    assert _peak_bpm(dsp.adaptive_mix(skin)) == pytest.approx(72, abs=2)
    skin[:, 0] = 255.0  # red completely over-exposed
    assert _peak_bpm(dsp.adaptive_mix(skin)) == pytest.approx(72, abs=2)
    assert not np.any(dsp.adaptive_mix(np.full((900, 3), 120.0)))


def test_joint_mix_removes_a_lamp_and_works_without_a_wall_or_a_colour():
    skin, wall = _colours(900, 1, pulse=0.002, light=0.01)
    assert _peak_bpm(dsp.joint_mix([skin, skin * 0.8], wall)) == pytest.approx(72, abs=2)
    skin, _ = _colours(900, 2, pulse=0.004, light=0.0)
    skin[:, 0] = 255.0  # over-exposed red
    assert _peak_bpm(dsp.joint_mix([skin])) == pytest.approx(72, abs=2)
    assert not dsp.joint_mix([np.full((900, 3), 128.0)]).any()
    assert [len(dsp.joint_mixes([skin] * n)) for n in (1, 2, 3)] == [1, 1, 3]  # pairs, if there are enough regions


def test_where_lamp_flicker_shows_up():
    t = np.arange(400) * 1000 / 10.29
    assert dsp.camera_fps(np.delete(t, [50, 51, 200])) == pytest.approx(10.29, abs=0.005)  # lost pictures don't matter
    assert [60 * f for f in dsp.flicker_rates(10.29)] == pytest.approx([174], abs=0.5)  # 50 Hz mains
    assert [60 * f for f in dsp.flicker_rates(10.8)] == pytest.approx([72, 168], abs=0.5)  # 60 and 50 Hz mains
    assert dsp.flicker_rates(29.97) == [] and dsp.flicker_rates(25) == []
    assert len(dsp.flicker_rates(15.17)) == 1 and dsp.flicker_rates(15.17, 50) == []  # 60 Hz mains would show at 79 bpm


def test_a_camera_that_gets_faster_is_split_into_parts():
    t = np.concatenate([np.arange(0, 20, 1 / 10.29), 20 + np.arange(0, 20, 1 / 15.4)]) * 1000
    (slow, a), (fast, b) = dsp.speed_sections(t)
    assert slow == pytest.approx(10.29, abs=0.05) and fast == pytest.approx(15.4, abs=0.05)
    assert a.start == 0 and abs(a.stop - 600) <= 60 and abs(b.stop - 1200) <= 60
    assert dsp.speed_sections(np.arange(600) * 1000 / 30) == [(pytest.approx(30), slice(0, 600))]
    # A long pause of the camera is no part of its own.
    pause = np.concatenate([np.arange(0, 20, 1 / 15.4), np.arange(35, 50, 1 / 15.4)]) * 1000
    assert [fps for fps, _ in dsp.speed_sections(pause)] == pytest.approx([15.4, 15.4], abs=0.1)
    # Uneven timing is no change of speed.
    uneven = np.cumsum(1000 / 12.26 + np.random.default_rng(4).normal(0, 4, 490))
    assert dsp.speed_sections(uneven) == [(pytest.approx(12.26, abs=0.05), slice(0, 1200))]


def test_a_lamp_is_more_even_than_a_heart():
    t = np.arange(1800) / dsp.FS
    lamp = np.sin(2 * np.pi * 1.4 * t)
    heart = np.sin(2 * np.pi * (1.4 * t + 0.35 * np.sin(2 * np.pi * 0.05 * t)))  # +-6 bpm
    noise = np.random.default_rng(1).normal(0, 0.3, 1800)
    assert dsp.evenness(lamp + noise, 1.4) > 0.8 and dsp.evenness(heart + noise, 1.4) < 0.5


def test_one_steady_rhythm_can_be_removed():
    t = np.arange(1200) / dsp.FS
    pulse, lamp = np.sin(2 * np.pi * 1.25 * t), 3 * np.sin(2 * np.pi * 2.93 * t + 1)
    left = dsp.remove_rhythm(100 + pulse + lamp, 2.925)
    assert np.abs(left - 100 - pulse)[60:-60].max() < 0.15


def test_both_kinds_of_evidence_together_find_the_exact_rate():
    t = np.arange(1200) / dsp.FS
    x = np.sin(2 * np.pi * 71.6 / 60 * t) + np.random.default_rng(3).normal(0, 2.0, t.size)
    windows = np.array([x[s:s + 300] for s in range(0, 901, 30)])
    rates, certain = dsp.rates_from_both(windows, windows[None], dsp._track(windows, dsp.HR_BAND))
    assert np.abs(np.array(rates) * 60 - 71.6).mean() < 1 and certain.min() > 0.9
    nothing = np.zeros((5, 300))
    rates, certain = dsp.rates_from_both(nothing, nothing[None], dsp._track(nothing, dsp.HR_BAND))
    assert rates == [None] * 5 and not certain.any()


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


def _certainty(windows):
    return float(np.mean(dsp.rate_certainty(windows, dsp._track(windows, dsp.HR_BAND))))


def test_certainty_needs_one_clear_rate():
    rng = np.random.default_rng(3)
    noise = dsp.pulse_filter(rng.normal(size=900), dsp.SNR_BAND)
    assert _certainty(_windows(_tone(1.2, n=900))) > 0.99
    assert _certainty(_windows(noise)) < 0.7
    assert _certainty(_windows(_tone(1.2, n=900) + _tone(1.9, n=900))) < 0.7  # two rates fit equally well
    assert _certainty(np.zeros((5, 300))) == 0.0


def test_certainty_of_a_weak_pulse_grows_with_time():
    rng = np.random.default_rng(8)
    x = dsp.pulse_filter(0.45 * _tone(1.2, n=1800) + rng.normal(size=1800), dsp.SNR_BAND)
    assert _certainty(_windows(x)) > _certainty(_windows(x[:450])) + 0.1


@pytest.mark.parametrize("per_second", [-1.5, 1.0, 2.0])
def test_a_rate_that_rises_or_falls_can_be_certain(per_second):
    # A resting heart rate moves by several bpm within seconds, so change alone is no sign of noise.
    rng = np.random.default_rng(4)
    bpm = 80 + per_second * np.clip(np.arange(1200) / dsp.FS - 12, 0, 10)
    x = dsp.pulse_filter(np.sin(2 * np.pi * np.cumsum(bpm / 60) / dsp.FS) + 1.2 * rng.normal(size=1200), dsp.SNR_BAND)
    assert _certainty(_windows(x)) > 0.9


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
    track = dict(re.findall(r"(\w+): ([\d.]+)", re.search(r"TRACK = \{(.*?)\}", js)[1]))
    assert {k: float(v) for k, v in track.items()} == {
        "gain": dsp.TRACK_GAIN, "bpm_per_s": dsp.TRACK_BPM_PER_STEP, "certain_gain": dsp.CERTAIN_GAIN,
        "certain_edge": dsp.CERTAIN_EDGE, "certain_bpm": dsp.CERTAIN_BPM, "certain_drift": dsp.CERTAIN_DRIFT,
        "certain_keep": dsp.CERTAIN_KEEP, "certain_jitter": dsp.CERTAIN_JITTER}
    assert "PBV_DIR = [0.33 / 0.77, 1, 0.53 / 0.77]" in js and np.allclose(dsp.PBV_DIR, [0.33 / 0.77, 1, 0.53 / 0.77])


def test_contradicting_evidence_means_no_clear_rate():
    evidence = np.zeros((40, len(dsp.CERTAIN_CHANGES), 200))
    evidence[:20, :, 40] = evidence[20:, :, 150] = 1e4  # as after a jump of the light
    p = dsp.rate_probability(evidence)
    assert np.isfinite(p).all() and p.sum(axis=1) == pytest.approx(np.ones(40))
    assert p[18:22].max() < 0.5
