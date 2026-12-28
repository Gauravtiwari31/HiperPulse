"""Session evidence: transparent named checks, honest withholding, receipts and stress tests.

This layer sits on top of the per-window quality grading in dsp.py. Every check reports
its measured value, the rule it is compared with and what to do when it fails, so a
result can be inspected instead of trusted. Checks marked ``critical`` hide the number
when they fail; ``advisory`` checks can only lower the grade from good to fair.

The idea of an explicit check list, region (cheek) consensus, autocorrelation and
half-split cross-checks, artifact challenges and SHA-256 receipts comes from the
second HiperPulse project (github.com/sg721642/hiperpulse, MIT); it has been
re-implemented here for the POS / CHROM pipeline.

All thresholds are engineering starting points, not validated clinical constants, and
passing every check does not prove that a signal comes from a real pulse.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
from scipy import signal as sps

from . import dsp

ALGORITHM = "hiperpulse-pos-evidence-3.1.4"

RULES = {
    "duration_min_s": 20.0,
    "fps_min": 15.0,
    "fps_hide": 9.0,  # a slower camera hides the number; between the two only the grade is lowered
    "gap_max_s": 0.25,
    "gap_hide_s": 1.0,  # a longer pause hides the number, a shorter one only lowers the grade
    "jitter_max": 0.45,
    "accepted_min": 0.5,
    "concentration_min": 0.4,
    "concentration_min_finger": 0.25,  # a contact pulse puts more power into its harmonics
    "autocorr_min": 0.35,
    "estimator_max_bpm": 10.0,
    "half_max_bpm": 15.0,
    "region_tol_bpm": 5.0,
    "region_min_agree": 2,
    "strong_snr_db": 0.0,
    # (recording length in s, limit), in between on a straight line. Noise agrees on one rate less often
    # the longer it lasts, so a longer recording may pass with less certainty.
    "certainty_min": ((30.0, 0.90), (60.0, 0.80)),
    # A face recording that misses the limit above by at most this much still gets a rough estimate.
    "rough_margin": 0.10,
    "light_strobe_max": 2.0,  # the same, when it doesn't even have to be in step with the pulse signal
    "light_rhythm_max": 0.1,  # brightness change of the background at the reported rate, percent
    "head_rhythm_max": 5.0,  # head movement at the reported rate, percent of the outer eye distance
    "in_step_min": 0.6,  # share of that rhythm that moves in step with the pulse signal
    "flicker_max": 2.2,  # strength of a lamp's flicker at the reported rate, times the noise
    "flicker_same_bpm": 2.5,
    "flicker_even": 0.65,  # evenness (dsp.evenness) of a rhythm where a lamp would show up
    "flicker_extra": 0.03,  # more certainty needed after a flicker was taken out
    "flicker_drift_bpm": 11.0,  # the mains frequency varies by up to about 0.09 Hz
    "light_jump": 0.12,  # brightness change within 2 s that splits a recording
    "head_jump": 0.25,  # head movement within 1 s, in eye distances
    "part_min_s": 25.0,
    "flicker_removed_bpm": 6.0,  # no number this close to a flicker that was taken out
    "even_light_max": 35.0,
    "range_bpm": (42.0, 180.0),
}

# A rough estimate is allowed when only these checks fail. They say that the pulse is faint; the other
# critical checks say that the rhythm may come from something else.
FAINT_PULSE = {"rate_certainty", "region_consensus", "windows_accepted"}
# Both halves and both ways to read the rate have to agree on a rough estimate. After a sudden change of the
# light they usually don't.
OTHER_RHYTHM = {"lamp_flicker", "light_rhythm", "head_rhythm"}  # the rate may not come from the heart
ROUGH_NEEDS = {"half_stability", "estimator_agreement"}

GROUPS = ("Timing", "Light", "Stillness", "Signal", "Agreement")


# --------------------------------------------------------------------------- helpers

def _check(cid: str, label: str, group: str, value, passed: bool, rule: str, action: str, *,
           critical: bool = False, unit: str = "", detail: str | None = None) -> dict:
    v = None if value is None else (round(float(value), 3) if isinstance(value, (int, float, np.floating)) else value)
    return {"id": cid, "label": label, "group": group, "value": v, "unit": unit,
            "pass": bool(passed), "rule": rule, "action": action, "critical": critical,
            "detail": detail}


def peak_concentration(x: np.ndarray, fs: float = dsp.FS, band=dsp.HR_BAND) -> tuple[float | None, float]:
    """Dominant in-band frequency (bpm) and the share of in-band power within +-0.12 Hz of it."""
    spec = dsp.welch_psd(x, fs)
    f0 = dsp.peak_frequency(spec, band)
    if f0 is None:
        return None, 0.0
    m = (spec.freqs >= band[0]) & (spec.freqs <= band[1])
    total = spec.psd[m].sum()
    near = spec.psd[m & (np.abs(spec.freqs - f0) <= 0.12)].sum()
    return f0 * 60, float(near / total) if total > 0 else 0.0


def autocorr_peak(x: np.ndarray, fs: float = dsp.FS, band=dsp.HR_BAND) -> tuple[float | None, float]:
    """Strongest normalised autocorrelation lag inside the pulse band -> (bpm, correlation)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    if x.size < fs * 4 or not np.any(x):
        return None, 0.0
    ac = sps.correlate(x, x, mode="full", method="fft")[x.size - 1:]
    ac = ac / ac[0]
    lo, hi = int(np.ceil(fs / band[1])), int(np.floor(fs / band[0]))
    hi = min(hi, ac.size - 1)
    if hi <= lo:
        return None, 0.0
    lag = lo + int(np.argmax(ac[lo:hi + 1]))
    return 60.0 * fs / lag, float(ac[lag])


def shared_rhythm(reference: np.ndarray, analysis: dict, pulses: str = "_fused") -> tuple[float, float]:
    """Does something else move at the reported rate? -> (its size there, share in step with the pulse).

    ``reference`` is a signal that must not contain a heartbeat, such as the brightness of the wall
    behind the person or the position of the head. A rhythm that also shows up there, in step with
    the supposed pulse, comes from the light or from movement. ``pulses`` names the pulse windows in
    ``analysis``: the wall is compared with the POS part, because the adaptive colour mix already
    uses the wall and would hide what the two have in common."""
    known = [i for i, f0 in enumerate(analysis["_rates"]) if f0 is not None]
    if not known:
        return 0.0, 0.0
    x = dsp.pulse_filter(np.asarray(reference, dtype=float), dsp.SNR_BAND)
    n = analysis["_length"]
    x = np.array([x[analysis["_starts"][i]:][:n] for i in known])
    win = sps.windows.hann(n, sym=False)
    freqs = np.fft.rfftfreq(4096, 1 / dsp.FS)
    near = np.abs(freqs - np.array([analysis["_rates"][i] for i in known])[:, None]) <= 0.1
    a = np.where(near, np.fft.rfft((x - x.mean(axis=1, keepdims=True)) * win, 4096), 0)
    b = np.where(near, np.fft.rfft(np.asarray(analysis[pulses])[known] * win, 4096), 0)
    power = float(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
    if power <= 0:
        return 0.0, 0.0
    return float(np.median(2 * np.abs(a).max(axis=1) / win.sum())), float(np.abs(np.vdot(b, a)) ** 2 / power)


def _rhythm_check(cid: str, label: str, group: str, signals: list[np.ndarray], analysis: dict,
                  limit: float, unit_text: str, action: str, pulses: str = "_fused",
                  far_too_big: float = np.inf) -> dict:
    """Fails when one of ``signals`` (relative units) is large at the reported rate and in step with it.

    A rhythm above ``far_too_big`` (percent) fails in any case. No pulse can be read next to it."""
    found = [shared_rhythm(x, analysis, pulses) for x in signals]
    size, step = max(found, key=lambda v: (v[1] >= RULES["in_step_min"] or 100 * v[0] >= far_too_big, v[0]))
    return _check(cid, label, group, 100 * size, 100 * size < far_too_big and (
                      100 * size < limit or step < RULES["in_step_min"]),
                  f"< {limit:g}% {unit_text}, or not in step with the pulse", action, critical=True, unit="%",
                  detail=f"{100 * step:.0f}% in step with the pulse signal")


def _flicker_check(analysis: dict) -> dict:
    """Fails when the flicker of a lamp (dsp.find_flicker) could be what the reported rate shows."""
    r, hr = RULES, analysis.get("_hr")
    found = max(analysis["_flicker"], key=lambda v: (v["removed"], v["strength"]))
    size, ok = found["strength"], True
    for v in analysis["_flicker"]:
        near = np.abs(60 * v["freqs"] - (hr or 0.0)) <= r["flicker_same_bpm"]
        here = float(v["strengths"][near].max()) if hr and near.any() else 0.0
        removed = v["removed"] and abs(60 * v["hz"] - (hr or 0.0)) <= r["flicker_removed_bpm"]
        # The light of some lamps has nearly the colours of a pulse. Then only the even rhythm gives it away.
        # In a short part every rhythm looks even.
        long = v["part"].stop - v["part"].start >= 0.5 * len(analysis["_mixes"][0])
        even = bool(hr) and long and abs(60 * v["expected"] - hr) <= r["flicker_drift_bpm"] and max(
            dsp.evenness(x[v["part"]], hr / 60) for x in analysis["_mixes"]) >= r["flicker_even"]
        if here >= r["flicker_max"] or (hr and removed) or even:
            size, ok = max(here, v["strength"] if removed or even else 0.0), False
    return _check("lamp_flicker", "Rate is not a lamp's flicker", "Light", size, ok,
                  f"< {r['flicker_max']:g} times the noise at the reported rate",
                  "Your camera sees the flicker of a lamp at the same rate. Use daylight or another lamp. "
                  "More light also helps, because the camera gets faster.", critical=True,
                  detail=(f"Flicker of a lamp found at {60 * found['hz']:.0f} bpm" + (" and removed" if ok else "")) if found["removed"]
                  else f"A lamp would show up near {60 * found['hz']:.0f} bpm")


def _timing_checks(t_ms: np.ndarray) -> list[dict]:
    t = np.sort(np.asarray(t_ms, dtype=float)) / 1000.0
    dt = np.diff(t)
    dt = dt[dt > 1e-6]
    duration = float(t[-1] - t[0])
    fps = float(1.0 / np.median(dt)) if dt.size else 0.0
    gap = float(dt.max()) if dt.size else 0.0
    jitter = float(np.std(dt) / np.mean(dt)) if dt.size else 0.0
    r = RULES
    return [
        _check("duration", "Recording length", "Timing", duration, duration >= r["duration_min_s"],
               f">= {r['duration_min_s']:.0f} s", "Record for at least 30 seconds.", unit="s"),
        _check("frame_rate", "Camera frame rate", "Timing", fps, fps >= r["fps_min"],
               f">= {r['fps_min']:.0f} fps; below {r['fps_hide']:.0f} fps the number is hidden",
               "More light helps most, because cameras slow down in the dark. Close other apps and tabs too.",
               critical=fps < r["fps_hide"], unit="fps"),
        _check("largest_gap", "Longest frame gap", "Timing", gap, gap <= r["gap_max_s"],
               f"<= {r['gap_max_s']} s; above {r['gap_hide_s']:.0f} s the number is hidden",
               "Keep this tab in front and the screen on for the whole measurement.",
               critical=gap > r["gap_hide_s"], unit="s"),
        _check("timing_jitter", "Frame timing steadiness", "Timing", jitter, jitter <= r["jitter_max"],
               f"<= {r['jitter_max']}", "Close heavy background apps; frame timing is uneven."),
    ]


def _signal_checks(analysis: dict, *, conc_min: float, critical: bool, fs: float = dsp.FS, band=dsp.HR_BAND) -> list[dict]:
    """Spectrum clarity, beat repetition and half-split stability of the session signal.

    Clarity and repetition are measured after the tracked rate changes have been removed
    (dsp.steady_rate), so they test how pulse-like the signal is, not how constant the rate is.
    ``critical``: a covered lens gives a strong pulse, so in fingertip mode both must pass. A pulse
    from the face is weak by nature; there the certainty of the rate decides instead."""
    r = RULES
    x, steady, hr = np.asarray(analysis["_signal"]), np.asarray(analysis["_steady"]), analysis.get("_hr")
    bpm_spec, conc = peak_concentration(steady, fs, band)
    bpm_ac, ac = autocorr_peak(steady, fs, band)
    half = x.size // 2
    h1, _ = peak_concentration(x[:half], fs, band)
    h2, _ = peak_concentration(x[half:], fs, band)
    half_diff = abs(h1 - h2) if h1 and h2 else None
    ref = hr if hr is not None else bpm_spec
    est_diff = abs(ref - bpm_ac) if ref and bpm_ac else None
    # Autocorrelation can lock onto a multiple of the beat period; accept it when the
    # lag is an integer multiple of the spectral period (sub-harmonic of the same rhythm).
    if est_diff is not None and est_diff > r["estimator_max_bpm"] and bpm_ac:
        ratio = ref / bpm_ac
        if abs(ratio - round(ratio)) * bpm_ac <= r["estimator_max_bpm"] / 2 and round(ratio) in (2, 3):
            est_diff = abs(ref - bpm_ac * round(ratio))
    lo, hi = r["range_bpm"]
    return [
        _check("spectral_concentration", "Clear spectral peak", "Signal", conc, conc >= conc_min,
               f">= {conc_min}", "The pulse peak is spread out - steady front light and holding still help.",
               critical=critical, detail=f"Strongest peak at {bpm_spec:.0f} bpm" if bpm_spec else None),
        _check("periodicity", "Beat-to-beat repetition", "Signal", ac, ac >= r["autocorr_min"],
               f">= {r['autocorr_min']}", "Beats do not repeat cleanly - rest your arms and avoid talking.",
               critical=critical,
               detail=f"Strongest repeat every {60 / bpm_ac:.2f} s ({bpm_ac:.0f} bpm)" if bpm_ac else None),
        _check("estimator_agreement", "Spectrum vs. autocorrelation", "Agreement", est_diff,
               est_diff is not None and est_diff <= r["estimator_max_bpm"], f"<= {r['estimator_max_bpm']:.0f} bpm",
               "Two independent rate estimators disagree - retake in steadier conditions.", unit="bpm"),
        _check("half_stability", "First half vs. second half", "Agreement", half_diff,
               half_diff is not None and half_diff <= r["half_max_bpm"], f"<= {r['half_max_bpm']:.0f} bpm",
               "The rate changed between the two halves. After exercise, rest for a few minutes; otherwise stay still throughout.",
               unit="bpm"),
        _check("in_range", "Estimate inside search band", "Signal", ref,
               ref is not None and lo <= ref <= hi,
               f"{lo:.0f}-{hi:.0f} bpm", "The strongest rhythm is outside the supported range - retake at rest.",
               critical=True, unit="bpm"),
    ]


def certainty_limit(duration_s: float, analysis: dict | None = None) -> float:
    """How certain the rate has to be for a recording of this length.

    A little more if the flicker of a lamp was taken out, because a pulse at that rate went with it."""
    lengths, limits = zip(*RULES["certainty_min"])
    removed = any(line["removed"] for line in (analysis or {}).get("_flicker") or ())
    return float(np.interp(duration_s, lengths, limits)) + (RULES["flicker_extra"] if removed else 0.0)


def _certainty_check(analysis: dict) -> dict:
    """The main test: does one rate clearly beat every other possible rate?

    It uses the whole recording, so a weak pulse can pass if it is there for long enough."""
    summary = analysis["summary"]
    sure, limit = summary.get("certainty") or 0.0, certainty_limit(summary["duration_s"], analysis)
    return _check("rate_certainty", "One clear rate", "Signal", sure, sure >= limit,
                  f">= {100 * limit:.0f}% certain for {summary['duration_s']:.0f} s",
                  "Several rates fit the signal equally well - measure longer, with more light on the face.",
                  critical=True)


def _strength_check(analysis: dict) -> dict:
    snr = [w["snr_db"] for w in analysis["windows"]]
    med = float(np.median(snr)) if snr else -20.0
    return _check("signal_strength", "Pulse signal strength", "Signal", med, med >= RULES["strong_snr_db"],
                  f">= {RULES['strong_snr_db']:.0f} dB",
                  "The pulse signal is weak - more light on the face and complete stillness help most.", unit="dB")


def _windows_check(summary: dict) -> dict:
    frac = summary.get("accepted_fraction") or 0.0
    return _check("windows_accepted", "Windows passing quality", "Signal", frac,
                  frac >= RULES["accepted_min"], f">= {int(100 * RULES['accepted_min'])}% of windows",
                  "Most 10-second windows were too noisy - fix the issues above and retake.", critical=True)


# --------------------------------------------------------------------------- public API

def face_checks(t_ms, analysis: dict, *, face_present=None, motion=None, luma=None, clip=None,
                regions: dict | None = None, background=None, head=None) -> list[dict]:
    th, r = dsp.THRESHOLDS, RULES
    s = analysis["summary"]
    checks = _timing_checks(np.asarray(t_ms))

    if face_present is not None:
        fp = float(np.mean(face_present))
        checks.append(_check("face_presence", "Face found", "Stillness", fp, fp >= th["face_present_good"],
                             f">= {int(100 * th['face_present_good'])}% of frames",
                             "Centre your face and keep it 40-60 cm from the camera."))
    if motion is not None:
        mo = float(np.median(motion))
        checks.append(_check("head_motion", "Head stillness", "Stillness", mo, mo <= th["motion_good"],
                             f"<= {th['motion_good']}", "Rest your elbows on the table and keep your head still."))
    if head is not None and analysis["_starts"]:
        xy = dsp.resample_uniform(t_ms, head)[1]
        checks.append(_rhythm_check("head_rhythm", "No rhythmic nodding", "Stillness", [xy[:, 0], xy[:, 1]],
                                    analysis, r["head_rhythm_max"], "of the eye distance",
                                    "Your head moves in the same rhythm as the signal - rest it and don't nod or tap."))
    if luma is not None:
        lu = float(np.mean(luma))
        checks.append(_check("brightness", "Skin brightness", "Light", lu, th["luma_min"] <= lu <= th["luma_max"],
                             f"{th['luma_min']:.0f}-{th['luma_max']:.0f} of 255",
                             "Face a window or lamp; avoid backlight and direct glare."))
    if clip is not None:
        cl = float(np.mean(clip))
        checks.append(_check("overexposure", "Over-exposed skin", "Light", cl, cl <= th["clip_fair"],
                             f"<= {int(100 * th['clip_fair'])}% of pixels", "Reduce glare or shine on the skin."))

    if regions:
        means = {k: float(np.mean(np.asarray(v, dtype=float) @ [0.299, 0.587, 0.114]))
                 for k, v in regions.items()}
        if "left_cheek" in means and "right_cheek" in means:
            d = abs(means["left_cheek"] - means["right_cheek"])
            checks.append(_check("even_light", "Even light on both cheeks", "Light", d, d <= r["even_light_max"],
                                 f"<= {r['even_light_max']:.0f} brightness levels",
                                 "One side of your face is in shadow - turn towards the light.",
                                 detail=f"Left {means['left_cheek']:.0f}, right {means['right_cheek']:.0f}"))
    if background is not None and analysis["_starts"]:
        wall = dsp.resample_uniform(t_ms, background)[1]
        wall = wall / np.maximum(wall.mean(axis=0), 1.0)
        checks.append(_rhythm_check("light_rhythm", "Room light not pulsing", "Light", [wall[:, i] for i in range(3)],
                                    analysis, r["light_rhythm_max"], "brightness change",
                                    "The light behind you changes in the same rhythm - switch off flickering lamps and screens.",
                                    pulses="_fused_pos", far_too_big=r["light_strobe_max"]))

    if analysis.get("_flicker"):
        checks.append(_flicker_check(analysis))

    checks += _signal_checks(analysis, conc_min=r["concentration_min"], critical=False)

    agree = s.get("pos_chrom_median_diff")
    if agree is not None:
        checks.append(_check("pos_chrom", "Main method vs. CHROM", "Agreement", agree, agree <= th["agree_fair_bpm"],
                             f"<= {th['agree_fair_bpm']:.0f} bpm",
                             "The two colour methods disagree - usually motion or changing light."))
    region_hr = analysis.get("_region_hr") or {}
    if region_hr:
        ref = analysis.get("_hr")
        ok = [k for k, v in region_hr.items() if v is not None and ref is not None and abs(v - ref) <= r["region_tol_bpm"]]
        need = min(r["region_min_agree"], len(region_hr))
        share = s.get("region_weights") or {}
        detail = ", ".join(f"{k.replace('_', ' ')} " + (f"{v:.0f} bpm" if v else "--")
                           + (f" ({100 * share[k]:.0f}% weight)" if k in share else "") for k, v in region_hr.items())
        checks.append(_check("region_consensus", "Face regions agree", "Agreement", len(ok), len(ok) >= need,
                             f">= {need} of {len(region_hr)} regions within {r['region_tol_bpm']:.0f} bpm",
                             "One part of the face shows a different rhythm - check for shadows, hair or a moving light on one side.",
                             critical=True, detail=detail))
    checks += [_certainty_check(analysis), _strength_check(analysis), _windows_check(s)]
    return checks


def finger_checks(t_ms, analysis: dict, *, sat=None) -> list[dict]:
    th = dsp.THRESHOLDS
    s = analysis["summary"]
    checks = _timing_checks(np.asarray(t_ms))
    rgb = np.asarray(analysis["_rgb"])
    r_mean, g_mean, b_mean = rgb.mean(axis=0)
    covered = r_mean >= th["finger_red_min"] and r_mean > 1.5 * max(g_mean, b_mean)
    checks.append(_check("finger_coverage", "Lens covered by fingertip", "Light", r_mean, covered,
                         f"red >= {th['finger_red_min']:.0f} and dominant",
                         "Cover the rear camera and flash completely with your fingertip."))
    if sat is not None:
        st = float(np.mean(sat))
        checks.append(_check("saturation", "Saturated pixels", "Light", st, st <= th["finger_sat_max"],
                             f"<= {int(100 * th['finger_sat_max'])}% of pixels", "Press a little more lightly or move the finger slightly."))
    checks += _signal_checks(analysis, conc_min=RULES["concentration_min_finger"], critical=True, band=dsp.FINGER_BAND)
    checks += [_certainty_check(analysis), _windows_check(s)]
    return checks


def _windows_with_face(t_ms, face_present, windows: list[dict]) -> list[bool] | None:
    """For each window: was the face in at least half of its pictures? None if the trace doesn't say."""
    if face_present is None:
        return None
    t, face = (np.asarray(t_ms, dtype=float) - t_ms[0]) / 1000.0, np.asarray(face_present, dtype=float)
    parts = (face[(t >= w["t_end"] - dsp.WINDOW_S) & (t <= w["t_end"])] for w in windows)
    return [bool(p.size) and float(p.mean()) >= 0.5 for p in parts]


def _best_guess(analysis: dict, checks: list[dict], seen: list[bool] | None = None) -> float | None:
    """The rate that fits a weak signal best. It failed the checks, so it is only ever shown as a guess.

    ``seen``: the windows that show a face; the others don't count. None if there was nothing to measure:
    no face, no finger on the lens or no rhythm at all."""
    rates = [w["hr"] for i, w in enumerate(analysis["windows"]) if w["hr"] and (seen is None or seen[i])]
    found = {c["id"]: c for c in checks}
    if not rates or not found.get("finger_coverage", {"pass": True})["pass"]:
        return None
    return round(float(np.median(rates)), 1)


def _without_rate(trace: dict, hz: float) -> dict:
    """The same recording without one steady rhythm, for example the light of a lamp."""
    t = np.asarray(trace["t"], dtype=float)
    out = dict(trace)

    def clean(values):
        grid, x = dsp.resample_uniform(t, values)
        change = dsp.remove_rhythm(x, hz) - x
        at = (t - t[0]) / 1000.0
        extra = np.stack([np.interp(at, np.arange(len(x)) / dsp.FS, c) for c in change.T], axis=1)
        return np.maximum(np.asarray(values, dtype=float) + extra, 0.0).tolist()

    out["rgb"] = clean(trace["rgb"])
    if trace.get("regions"):
        out["regions"] = {k: clean(v) for k, v in trace["regions"].items()}
    if trace.get("background"):
        out["background"] = clean(trace["background"])
    return out


def _guess_from(trace: dict, tries: list[dict]) -> tuple[float | None, float | None]:
    """The guess to show when the number is hidden, and how clear it was (0 to 1).

    A rhythm that seems to come from a lamp or from the head is no guess for a heart rate, so it is taken out."""
    pick = lambda found: max(found, key=lambda a: a["summary"]["certainty"] or 0.0)  # noqa: E731
    found = [a for a in tries if a["summary"]["weak_bpm"] is not None]
    if not found:
        return None, None
    good = [a for a in found if not OTHER_RHYTHM & {c["id"] for c in a["evidence"]["checks"] if not c["pass"]}]
    if not good and trace.get("mode", "face") == "face":
        s = _analyze_face(_without_rate(trace, pick(found)["summary"]["weak_bpm"] / 60))["summary"]
        again = next((s[k] for k in ("hr_bpm", "rough_bpm", "weak_bpm") if s[k] is not None), None)
        if again is not None:
            return again, _guess_clearness(s)
    s = pick(good or found)["summary"]
    return s["weak_bpm"], _guess_clearness(s) if good else 0.0


def _guess_clearness(summary: dict) -> float:
    """Certainty of a guess. 0 if too few windows passed: a rate can look certain there without any pulse."""
    enough = summary["hr_bpm"] is not None or (summary["accepted_fraction"] or 0.0) >= RULES["accepted_min"]
    return (summary["certainty"] or 0.0) if enough else 0.0


def apply(analysis: dict, checks: list[dict], seen: list[bool] | None = None) -> dict:
    """Attach checks to an analysis and enforce honest withholding / downgrading."""
    s = analysis["summary"]
    failed_critical = [c for c in checks if c["critical"] and not c["pass"]]
    failed_advisory = [c for c in checks if not c["critical"] and not c["pass"]]
    s["rough_bpm"] = None
    failed = {c["id"] for c in failed_critical}
    # An unclear rate on which the face regions don't even agree is not worth showing.
    if (failed and analysis.get("mode") == "face" and failed <= FAINT_PULSE
            and not {"rate_certainty", "region_consensus"} <= failed
            and not ROUGH_NEEDS & {c["id"] for c in failed_advisory}
            and (s.get("certainty") or 0.0) >= certainty_limit(s["duration_s"], analysis) - RULES["rough_margin"]
            and s["duration_s"] >= RULES["duration_min_s"]):
        s["rough_bpm"] = round(dsp.trimmed_mean([w["hr"] for w in analysis["windows"] if w["hr"]]), 1)
    if failed_critical and s.get("hr_bpm") is not None:
        s["hr_bpm"] = None
        s["hr_iqr"] = None
        s["hr_end_bpm"] = None
        s["level"] = "poor"
    elif failed_advisory and s.get("level") == "good":
        s["level"] = "fair"
    s["weak_bpm"] = _best_guess(analysis, checks, seen) if s["hr_bpm"] is None and s["rough_bpm"] is None else None
    s["withheld_by"] = [c["label"] for c in failed_critical]
    s["failed_checks"] = [c["label"] for c in failed_critical + failed_advisory]
    s["checks_passed"] = sum(c["pass"] for c in checks)
    s["checks_total"] = len(checks)
    analysis["evidence"] = {
        "checks": checks,
        "passed": s["checks_passed"],
        "total": s["checks_total"],
        "status": "withheld" if s.get("hr_bpm") is None else "accepted",
        "score_meaning": "Share of heuristic checks passed - not a probability that the number is right.",
        "advice": retake_advice(checks, analysis.get("mode", "face")),
    }
    return analysis


def retake_advice(checks: list[dict], mode: str = "face") -> dict:
    """One prioritised instruction for the next attempt, plus the per-check actions."""
    failed = [c for c in checks if not c["pass"]]
    if not failed:
        return {"category": "none", "headline": "Every check passed.",
                "text": "No retake needed. Passing the checks shows the signal was clean - it does not prove the number is right.",
                "steps": []}
    ids = {c["id"] for c in failed}
    order = [
        ("timing", {"frame_rate", "largest_gap", "timing_jitter", "duration"},
         "Keep the recording continuous",
         "Keep this tab in front, the screen awake and other heavy apps closed for the whole measurement."),
        ("light", {"brightness", "overexposure", "even_light", "finger_coverage", "saturation", "light_rhythm",
                   "lamp_flicker"},
         "Fix the lighting first",
         "Face a window or a steady lamp so both cheeks are evenly lit, without glare or a bright window behind you."
         if mode == "face" else "Cover the lens and the flash completely and press lightly."),
        ("stillness", {"face_presence", "head_motion", "head_rhythm"},
         "Hold still",
         "Rest your elbows on a table, keep your head still and don't talk until the measurement is finished."),
        ("agreement", {"region_consensus", "pos_chrom", "estimator_agreement", "half_stability"},
         "Make the signal consistent",
         "Different parts of the analysis disagree. Look for a shadow, hair or a flickering light on one side of the face, then retake."),
        ("signal", {"rate_certainty", "signal_strength", "spectral_concentration", "periodicity", "windows_accepted", "in_range"},
         "Strengthen the pulse signal",
         "Brighter, steadier front light and complete stillness help most. Fingertip mode gives a much stronger signal."),
    ]
    for cat, members, headline, text in order:
        if ids & members:
            break
    return {"category": cat, "headline": headline, "text": text,
            "steps": [f"{c['label']}: {c['action']}" for c in failed]}


def _analyze_face(trace: dict, lamp=()) -> dict:
    t, quality = trace["t"], {k: trace.get(k) for k in ("face_present", "motion", "luma", "clip")}
    out = dsp.analyze_face(t, trace["rgb"], regions=trace.get("regions"), background=trace.get("background"),
                           lamp=lamp, mains_hz=trace.get("mains_hz"), **quality)
    return apply(out, face_checks(t, out, regions=trace.get("regions"), background=trace.get("background"),
                                  head=trace.get("head"), **quality),
                 _windows_with_face(t, trace.get("face_present"), out["windows"]))


def _second_look(trace: dict, first: dict, tries: list[dict]) -> dict | None:
    """Try again when the number would be hidden: without a rhythm that may be a lamp, and on the part of the
    recording after or before a disturbance. Every try has to pass the same checks as the whole recording.

    None if no try is better than the first. All tries are added to ``tries``."""
    rough = None if first["summary"]["rough_bpm"] is not None else []
    lamp = dsp.suspected_lamp(first)
    if lamp:
        out = _analyze_face(trace, lamp)
        tries.append(out)
        if out["summary"]["hr_bpm"] is not None:
            return out
        if rough is not None and out["summary"]["rough_bpm"] is not None:
            rough.append(out)
    part = steady_part(trace)
    if part is None:
        return rough[0] if rough else None
    a, b = part
    t = np.asarray(trace["t"], dtype=float)
    keep = np.flatnonzero((t >= t[0] + 1000 * a) & (t <= t[0] + 1000 * b))
    cut = lambda v: [v[i] for i in keep] if isinstance(v, (list, tuple)) and len(v) == len(t) else v  # noqa: E731
    piece = {k: {r: cut(x) for r, x in v.items()} if k == "regions" and v else cut(v) for k, v in trace.items()}
    out = _analyze_face(piece)
    lamp = dsp.suspected_lamp(out) if out["summary"]["hr_bpm"] is None else []
    if lamp:
        tries.append(out)
        out = _analyze_face(piece, lamp)
    tries.append(out)
    if out["summary"]["hr_bpm"] is None and (rough is None or rough or out["summary"]["rough_bpm"] is None):
        return rough[0] if rough else None
    out["summary"]["used_part_s"] = [round(a, 1), round(b, 1)]
    for w in out["windows"]:
        w["t_end"] = round(w["t_end"] + a, 2)
    return out


def steady_part(trace: dict) -> tuple[float, float] | None:
    """Longest part (start, end in s) without a jump of the light, a lost face or a big head movement.

    None if nothing disturbed the recording, or if no part is long enough."""
    r = RULES
    t = (np.asarray(trace["t"], dtype=float) - trace["t"][0]) / 1000.0
    seconds = np.arange(0.0, np.floor(t[-1]) + 1)
    which = np.clip(t.astype(int), 0, len(seconds) - 1)
    mean = lambda v, k: np.mean(np.asarray(v, dtype=float)[which == k]) if np.any(which == k) else np.nan  # noqa: E731
    bad = np.zeros(len(seconds), dtype=bool)
    if trace.get("luma") is not None:
        light = np.array([mean(trace["luma"], int(k)) for k in seconds])
        change = np.abs(light[2:] - light[:-2]) / np.maximum(np.minimum(light[2:], light[:-2]), 1.0)
        bad[1:-1] |= change > r["light_jump"]
    if trace.get("face_present") is not None:
        bad |= np.array([mean(trace["face_present"], int(k)) for k in seconds]) < 0.5
    if trace.get("head") is not None:
        xy = np.asarray(trace["head"], dtype=float)
        spread = np.array([np.hypot(*np.ptp(xy[which == k], axis=0)) if np.any(which == k) else 0.0 for k in seconds])
        bad |= spread > r["head_jump"]
    if not bad.any() or bad.all():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate([[1], bad.astype(int), [1]])))
    a, b = max(edges.reshape(-1, 2), key=lambda e: e[1] - e[0])
    return (float(a), float(min(b, t[-1]))) if b - a >= r["part_min_s"] else None


def analyze(trace: dict) -> dict:
    """Full session analysis: DSP windows + evidence checks + receipt hash.

    ``trace`` uses the /api/analyze shape: mode, t (ms), rgb, optional face_present,
    motion, luma, clip, sat, regions {forehead|left_cheek|right_cheek: [[r,g,b], ...]},
    background [[r,g,b], ...] (the wall behind the person), head [[x,y], ...] and mains_hz (50 or 60).
    """
    mode = trace.get("mode", "face")
    t = trace["t"]
    if mode == "face":
        out = _analyze_face(trace)
        tries = [out]
        if out["summary"]["hr_bpm"] is None:
            out = _second_look(trace, out, tries) or out
    else:
        out = dsp.analyze_finger(t, trace["rgb"], sat=trace.get("sat"))
        apply(out, finger_checks(t, out, sat=trace.get("sat")))
        tries = [out]
    s = out["summary"]
    s["weak_bpm"], s["weak_certainty"] = (
        _guess_from(trace, tries) if s["hr_bpm"] is None and s["rough_bpm"] is None else (None, None))
    for k in [k for k in out if k.startswith("_")]:
        del out[k]
    out["receipt"] = {"algorithm": ALGORITHM, "signal_sha256": signal_sha256(trace),
                      "frames": len(t), "has_regions": bool(trace.get("regions"))}
    return out


# --------------------------------------------------------------------------- receipts

def signal_sha256(trace: dict) -> str:
    """SHA-256 of the canonical trace (rounded to 3 decimals, sorted keys).

    Identifies the exact numbers that were analysed so a result can be reproduced. It is
    not a signature and does not prove that the trace came from a camera or a person."""
    canon: dict[str, Any] = {"mode": trace.get("mode", "face"),
                             "t": [round(float(v), 3) for v in trace["t"]],
                             "rgb": [[round(float(v), 3) for v in px] for px in trace["rgb"]]}
    for k in ("face_present", "motion", "luma", "clip", "sat"):
        if trace.get(k) is not None:
            canon[k] = [round(float(v), 3) for v in trace[k]]
    for k in ("background", "head"):
        if trace.get(k) is not None:
            canon[k] = [[round(float(v), 3) for v in px] for px in trace[k]]
    if trace.get("mains_hz"):
        canon["mains_hz"] = trace["mains_hz"]
    if trace.get("regions"):
        canon["regions"] = {k: [[round(float(v), 3) for v in px] for px in arr]
                            for k, arr in sorted(trace["regions"].items())}
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- stress tests

CHALLENGES = {
    "dropout": {
        "title": "Frame dropout",
        "description": "Inserts a 1.2 s pause in the middle of the recording, as when a tab is hidden or the phone stutters.",
        "expect": "The timing check should trip and the number should be hidden.",
        "modes": ("face", "finger"),
    },
    "one_sided": {
        "title": "One-sided artifact",
        "description": "Adds a strong 111 bpm colour flicker to the right cheek only, like a moving light or shadow on one side.",
        "expect": "The two clean regions should outvote it, so the estimate stays put. If they cannot, the number is hidden. 111 bpm must never be reported.",
        "modes": ("face",),
        "needs_regions": True,
    },
    "flicker": {
        "title": "Flickering lamp",
        "description": "Adds a 2% brightness flicker at 90 bpm to every pixel, like a dimmer or an unstable lamp.",
        "expect": "POS cancels pure brightness changes, so the estimate should stay put while the GREEN baseline is fooled.",
        "modes": ("face",),
    },
    "coloured_light": {
        "title": "Pulse-coloured light",
        "description": "Adds a periodic 105 bpm colour change shaped exactly like a pulse to the whole picture.",
        "expect": "If the light also reaches the wall behind you, the app can take it out again and the estimate stays put. If it only reaches your face, no check can tell it from a real pulse, so a wrong number can pass.",
        "modes": ("face",),
    },
}


def apply_challenge(trace: dict, kind: str) -> dict:
    """Return a modified deep copy of ``trace``; the original is never changed."""
    if kind not in CHALLENGES:
        raise ValueError(f"unknown challenge '{kind}'")
    spec = CHALLENGES[kind]
    mode = trace.get("mode", "face")
    if mode not in spec["modes"]:
        raise ValueError(f"challenge '{kind}' is not available in {mode} mode")
    if spec.get("needs_regions") and not trace.get("regions"):
        raise ValueError("this trace has no per-region colours (record it again with this version)")
    tr = copy.deepcopy(trace)
    t = np.asarray(tr["t"], dtype=float)
    ts = (t - t[0]) / 1000.0
    rgb = np.asarray(tr["rgb"], dtype=float)
    regions = {k: np.asarray(v, dtype=float) for k, v in (tr.get("regions") or {}).items()}
    wall = np.asarray(tr["background"], dtype=float) if tr.get("background") is not None else None

    def scale_all(factor: np.ndarray):
        nonlocal rgb, wall
        f = factor[:, None] if factor.ndim == 1 else factor
        rgb = rgb * f
        for k in regions:
            regions[k] = regions[k] * f
        if wall is not None:
            wall = wall * f

    if kind == "dropout":
        mid = t.size // 2
        t[mid:] += 1200.0
    elif kind == "one_sided":
        # Pulse-coloured (blood-volume direction) so POS cannot simply project it away -
        # the worst case for a one-sided reflection such as a flickering screen.
        wave = 0.03 * np.sin(2 * np.pi * 1.85 * ts)
        rc = regions["right_cheek"]
        regions["right_cheek"] = rc * (1 + wave[:, None] * dsp.PBV_DIR[None, :])
        # The combined trace is the mean of the three regions, so it inherits a third.
        rgb = rgb + (regions["right_cheek"] - rc) / len(regions)
    elif kind == "flicker":
        scale_all(1 + 0.02 * np.sin(2 * np.pi * 1.5 * ts))
    elif kind == "coloured_light":
        w = 0.012 * (np.sin(2 * np.pi * 1.75 * ts) + 0.35 * np.sin(4 * np.pi * 1.75 * ts + 0.8))
        scale_all(1 + w[:, None] * dsp.PBV_DIR[None, :])

    tr["t"] = np.round(t, 2).tolist()
    tr["rgb"] = np.round(np.clip(rgb, 0, 255), 3).tolist()
    if regions:
        tr["regions"] = {k: np.round(np.clip(v, 0, 255), 3).tolist() for k, v in regions.items()}
    if wall is not None:
        tr["background"] = np.round(np.clip(wall, 0, 255), 3).tolist()
    if tr.get("luma") is not None and kind in ("flicker", "coloured_light", "one_sided"):
        tr["luma"] = np.round(np.clip(rgb, 0, 255) @ np.array([0.299, 0.587, 0.114]), 2).tolist()
    tr["synthetic"] = True
    return tr
