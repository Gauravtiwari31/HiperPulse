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

ALGORITHM = "hiperpulse-pos-evidence-3.0"

RULES = {
    "duration_min_s": 20.0,
    "fps_min": 15.0,
    "gap_max_s": 0.25,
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
    "even_light_max": 35.0,
    "range_bpm": (42.0, 180.0),
}

GROUPS = ("Timing", "Light", "Stillness", "Signal", "Agreement")

# Blood-volume-pulse colour direction for skin (de Haan & van Leest 2014), green = 1.
PBV_DIR = np.array([0.33, 0.77, 0.53]) / 0.77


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
               f">= {r['fps_min']:.0f} fps", "Close other apps or tabs so the camera can deliver frames faster.",
               critical=True, unit="fps"),
        _check("largest_gap", "Longest frame gap", "Timing", gap, gap <= r["gap_max_s"],
               f"<= {r['gap_max_s']} s", "Keep this tab in front and the screen on for the whole measurement.",
               critical=True, unit="s"),
        _check("timing_jitter", "Frame timing steadiness", "Timing", jitter, jitter <= r["jitter_max"],
               f"<= {r['jitter_max']}", "Close heavy background apps; frame timing is uneven."),
    ]


def _signal_checks(analysis: dict, *, conc_min: float, fs: float = dsp.FS, band=dsp.HR_BAND) -> list[dict]:
    """Spectrum clarity, beat repetition and half-split stability of the session signal.

    Clarity and repetition are measured after the tracked rate changes have been removed
    (dsp.steady_rate), so they test how pulse-like the signal is, not how constant the rate is."""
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
               critical=True, detail=f"Strongest peak at {bpm_spec:.0f} bpm" if bpm_spec else None),
        _check("periodicity", "Beat-to-beat repetition", "Signal", ac, ac >= r["autocorr_min"],
               f">= {r['autocorr_min']}", "Beats do not repeat cleanly - rest your arms and avoid talking.",
               critical=True,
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


# A weak signal is only believed when all of these agree with it.
CONFIRMATIONS = ("region_consensus", "periodicity", "half_stability", "pos_chrom")


def _strength_check(analysis: dict, checks: list[dict]) -> dict:
    """Signal strength: strong on its own, or weak but confirmed by every cross-check."""
    snr = [w["snr_db"] for w in analysis["windows"]]
    med = float(np.median(snr)) if snr else -20.0
    strong = med >= RULES["strong_snr_db"]
    by_id = {c["id"]: c for c in checks}
    missing = [by_id[k]["label"] if k in by_id else "Face regions agree" for k in CONFIRMATIONS
               if k not in by_id or not by_id[k]["pass"]]
    detail = None if strong else ("Weak, but confirmed by every cross-check" if not missing
                                  else "Weak and not confirmed by: " + ", ".join(missing).lower())
    return _check("signal_strength", "Pulse signal strength", "Signal", med, strong or not missing,
                  f">= {RULES['strong_snr_db']:.0f} dB, or weaker but confirmed by every cross-check",
                  "The pulse signal is weak - more light on the face and complete stillness help most.",
                  critical=True, unit="dB", detail=detail)


def _windows_check(summary: dict) -> dict:
    frac = summary.get("accepted_fraction") or 0.0
    return _check("windows_accepted", "Windows passing quality", "Signal", frac,
                  frac >= RULES["accepted_min"], f">= {int(100 * RULES['accepted_min'])}% of windows",
                  "Most 10-second windows were too noisy - fix the issues above and retake.", critical=True)


# --------------------------------------------------------------------------- public API

def face_checks(t_ms, analysis: dict, *, face_present=None, motion=None, luma=None, clip=None,
                regions: dict | None = None) -> list[dict]:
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

    checks += _signal_checks(analysis, conc_min=r["concentration_min"])

    agree = s.get("pos_chrom_median_diff")
    if agree is not None:
        checks.append(_check("pos_chrom", "POS vs. CHROM", "Agreement", agree, agree <= th["agree_fair_bpm"],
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
    checks.append(_strength_check(analysis, checks))
    checks.append(_windows_check(s))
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
    checks += _signal_checks(analysis, conc_min=RULES["concentration_min_finger"], band=dsp.FINGER_BAND)
    checks.append(_windows_check(s))
    return checks


def apply(analysis: dict, checks: list[dict]) -> dict:
    """Attach checks to an analysis and enforce honest withholding / downgrading."""
    s = analysis["summary"]
    failed_critical = [c for c in checks if c["critical"] and not c["pass"]]
    failed_advisory = [c for c in checks if not c["critical"] and not c["pass"]]
    if failed_critical and s.get("hr_bpm") is not None:
        s["hr_bpm"] = None
        s["hr_iqr"] = None
        s["hr_end_bpm"] = None
        s["level"] = "poor"
    elif failed_advisory and s.get("level") == "good":
        s["level"] = "fair"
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
        ("light", {"brightness", "overexposure", "even_light", "finger_coverage", "saturation"},
         "Fix the lighting first",
         "Face a window or a steady lamp so both cheeks are evenly lit, without glare or a bright window behind you."
         if mode == "face" else "Cover the lens and the flash completely and press lightly."),
        ("stillness", {"face_presence", "head_motion"},
         "Hold still",
         "Rest your elbows on a table, keep your head still and don't talk until the bar is full."),
        ("agreement", {"region_consensus", "pos_chrom", "estimator_agreement", "half_stability"},
         "Make the signal consistent",
         "Different parts of the analysis disagree. Look for a shadow, hair or a flickering light on one side of the face, then retake."),
        ("signal", {"signal_strength", "spectral_concentration", "periodicity", "windows_accepted", "in_range"},
         "Strengthen the pulse signal",
         "Brighter, steadier front light and complete stillness help most. Fingertip mode gives a much stronger signal."),
    ]
    for cat, members, headline, text in order:
        if ids & members:
            break
    return {"category": cat, "headline": headline, "text": text,
            "steps": [f"{c['label']}: {c['action']}" for c in failed]}


def analyze(trace: dict) -> dict:
    """Full session analysis: DSP windows + evidence checks + receipt hash.

    ``trace`` uses the /api/analyze shape: mode, t (ms), rgb, optional face_present,
    motion, luma, clip, sat and regions {forehead|left_cheek|right_cheek: [[r,g,b], ...]}.
    """
    mode = trace.get("mode", "face")
    t = trace["t"]
    if mode == "face":
        out = dsp.analyze_face(t, trace["rgb"], face_present=trace.get("face_present"),
                               motion=trace.get("motion"), luma=trace.get("luma"), clip=trace.get("clip"),
                               regions=trace.get("regions"))
        checks = face_checks(t, out, face_present=trace.get("face_present"), motion=trace.get("motion"),
                             luma=trace.get("luma"), clip=trace.get("clip"), regions=trace.get("regions"))
    else:
        out = dsp.analyze_finger(t, trace["rgb"], sat=trace.get("sat"))
        checks = finger_checks(t, out, sat=trace.get("sat"))
    apply(out, checks)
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
    if trace.get("regions"):
        canon["regions"] = {k: [[round(float(v), 3) for v in px] for px in arr]
                            for k, arr in sorted(trace["regions"].items())}
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- stress tests

CHALLENGES = {
    "dropout": {
        "title": "Frame dropout",
        "description": "Inserts a 0.35 s pause in the middle of the recording, as when a tab is hidden or the phone stutters.",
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
        "description": "Adds a periodic 105 bpm colour change shaped exactly like a pulse to the whole face.",
        "expect": "A known limitation: the checks cannot tell this from a real pulse, so a wrong number can pass.",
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

    def scale_all(factor: np.ndarray):
        nonlocal rgb
        f = factor[:, None] if factor.ndim == 1 else factor
        rgb = rgb * f
        for k in regions:
            regions[k] = regions[k] * f

    if kind == "dropout":
        mid = t.size // 2
        t[mid:] += 350.0
    elif kind == "one_sided":
        # Pulse-coloured (blood-volume direction) so POS cannot simply project it away -
        # the worst case for a one-sided reflection such as a flickering screen.
        wave = 0.03 * np.sin(2 * np.pi * 1.85 * ts)
        rc = regions["right_cheek"]
        regions["right_cheek"] = rc * (1 + wave[:, None] * PBV_DIR[None, :])
        # The combined trace is the mean of the three regions, so it inherits a third.
        rgb = rgb + (regions["right_cheek"] - rc) / len(regions)
    elif kind == "flicker":
        scale_all(1 + 0.02 * np.sin(2 * np.pi * 1.5 * ts))
    elif kind == "coloured_light":
        w = 0.012 * (np.sin(2 * np.pi * 1.75 * ts) + 0.35 * np.sin(4 * np.pi * 1.75 * ts + 0.8))
        scale_all(1 + w[:, None] * PBV_DIR[None, :])

    tr["t"] = np.round(t, 2).tolist()
    tr["rgb"] = np.round(np.clip(rgb, 0, 255), 3).tolist()
    if regions:
        tr["regions"] = {k: np.round(np.clip(v, 0, 255), 3).tolist() for k, v in regions.items()}
    if tr.get("luma") is not None and kind in ("flicker", "coloured_light", "one_sided"):
        tr["luma"] = np.round(np.clip(rgb, 0, 255) @ np.array([0.299, 0.587, 0.114]), 2).tolist()
    tr["synthetic"] = True
    return tr
