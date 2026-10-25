"""HiperPulse signal processing (authoritative server-side implementation).

Implemented by the HiperPulse team from the published papers:
  - POS:   Wang, den Brinker, Stuijk & de Haan, "Algorithmic principles of remote PPG",
           IEEE TBME 64(7), 2017.
  - CHROM: de Haan & Jeanne, "Robust pulse rate from chrominance-based rPPG",
           IEEE TBME 60(10), 2013.
  - Detrending: Tarvainen, Ranta-aho & Karjalainen, "An advanced detrending method with
           application to HRV analysis", IEEE TBME 49(2), 2002.
  - SNR:   de Haan & Jeanne 2013 (power around f0 and 2*f0 vs. rest of band).
Default parameters (1.6 s POS window, lambda=100, 0.7-3 Hz band) follow the values
reported in those papers and the rPPG-Toolbox benchmark (Liu et al., NeurIPS 2023).

The browser (frontend/js/dsp.js) mirrors this module for the live preview; this module
produces the numbers reported at the end of a session. Everything here is an
experimental wellness estimate, not a medical measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal, sparse
from scipy.ndimage import uniform_filter1d
from scipy.sparse.linalg import spsolve

FS = 30.0  # uniform resampling rate, Hz
HR_BAND = (0.7, 3.0)  # 42-180 bpm search band (resting use)
SNR_BAND = (0.7, 4.0)  # band used for the SNR denominator
FINGER_BAND = (0.7, 3.5)

# Engineering starting points, not published constants. Tune on your own validation data
# and keep in sync with frontend/js/config.js.
THRESHOLDS = {
    "snr_good_db": 3.0,
    "snr_fair_db": 0.0,
    "face_present_good": 0.95,
    "face_present_fair": 0.80,
    "motion_good": 0.03,  # std of nose position / inter-ocular distance
    "motion_fair": 0.08,
    "luma_min": 60.0,
    "luma_max": 210.0,
    "clip_fair": 0.05,  # clipped pixels are excluded; warn when many are lost
    "clip_poor": 0.35,
    "agree_good_bpm": 3.0,
    "agree_fair_bpm": 8.0,
    "peak_vs_fft_bpm": 8.0,
    "finger_red_min": 120.0,
    "finger_sat_max": 0.05,
    "template_good": 0.8,
    "template_fair": 0.6,
}


# --------------------------------------------------------------------------- utilities

def resample_uniform(t_ms: np.ndarray, values: np.ndarray, fs: float = FS):
    """Linear-interpolate irregularly timed samples onto a uniform grid.

    t_ms: (N,) timestamps in milliseconds (strictly increasing after cleaning).
    values: (N,) or (N, C).
    Returns (t_uniform_s, values_uniform).
    """
    t = np.asarray(t_ms, dtype=float) / 1000.0
    v = np.asarray(values, dtype=float)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t, v = t[keep], v[keep]
    if t.size < 2:
        raise ValueError("need at least two distinct timestamps")
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    if v.ndim == 1:
        return tu, np.interp(tu, t, v)
    return tu, np.stack([np.interp(tu, t, v[:, c]) for c in range(v.shape[1])], axis=1)


def detrend(x: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Smoothness-priors detrending (Tarvainen et al. 2002)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return x - x.mean()
    ones = np.ones(n)
    d2 = sparse.spdiags([ones, -2 * ones, ones], [0, 1, 2], n - 2, n)
    a = sparse.identity(n) + (lam ** 2) * (d2.T @ d2)
    trend = spsolve(a.tocsc(), x)
    return x - trend


def _butter_sos(fs: float, lo: float, hi: float, order: int = 2) -> np.ndarray:
    # Cascade of Butterworth high-pass and low-pass sections; the browser uses the same
    # structure (RBJ biquads), so live and server results line up.
    hp = signal.butter(order, lo, btype="highpass", fs=fs, output="sos")
    lp = signal.butter(order, hi, btype="lowpass", fs=fs, output="sos")
    return np.vstack([hp, lp])


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 2) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sos = _butter_sos(fs, lo, hi, order)
    padlen = min(x.size - 1, int(fs))
    return signal.sosfiltfilt(sos, x, padlen=padlen)


# --------------------------------------------------------------------------- rPPG methods

def pos(rgb: np.ndarray, fs: float = FS, win_s: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin projection with overlap-add (Wang et al. 2017, Alg. 1)."""
    c = np.asarray(rgb, dtype=float)
    n = c.shape[0]
    l = int(np.ceil(win_s * fs))
    h = np.zeros(n)
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for end in range(l, n + 1):
        seg = c[end - l:end]
        mu = seg.mean(axis=0)
        if np.any(mu <= 0):
            continue
        s = (seg / mu) @ proj.T  # (l, 2)
        sd2 = s[:, 1].std()
        alpha = s[:, 0].std() / sd2 if sd2 > 1e-12 else 0.0
        p = s[:, 0] + alpha * s[:, 1]
        h[end - l:end] += p - p.mean()
    return h


def chrom(rgb: np.ndarray, fs: float = FS, win_s: float = 1.6,
          band: tuple[float, float] = HR_BAND) -> np.ndarray:
    """Chrominance method (de Haan & Jeanne 2013) with Hann-windowed overlap-add."""
    c = np.asarray(rgb, dtype=float)
    n = c.shape[0]
    l = int(np.ceil(win_s * fs))
    l += l % 2
    half = l // 2
    # Normalise by a moving mean so the band-pass sees zero-centred chrominance signals.
    mu = uniform_filter1d(c, size=l, axis=0, mode="nearest")
    mu[mu <= 0] = 1e-9
    cn = c / mu
    xs = 3 * cn[:, 0] - 2 * cn[:, 1]
    ys = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
    xf = bandpass(xs, fs, *band)
    yf = bandpass(ys, fs, *band)
    out = np.zeros(n)
    win = signal.windows.hann(l, sym=False)
    for start in range(0, n - l + 1, half):
        xw, yw = xf[start:start + l], yf[start:start + l]
        sy = yw.std()
        alpha = xw.std() / sy if sy > 1e-12 else 0.0
        s = xw - alpha * yw
        out[start:start + l] += (s - s.mean()) * win
    return out


def green(rgb: np.ndarray) -> np.ndarray:
    """GREEN baseline (Verkruysse et al. 2008) - teaching baseline only."""
    g = np.asarray(rgb, dtype=float)[:, 1]
    return g - g.mean()


METHODS = {"pos": pos, "chrom": chrom}


# --------------------------------------------------------------------------- spectra

@dataclass
class Spectrum:
    freqs: np.ndarray
    psd: np.ndarray


def welch_psd(x: np.ndarray, fs: float = FS, seg_s: float = 8.0, nfft: int = 4096) -> Spectrum:
    x = np.asarray(x, dtype=float)
    nper = int(min(x.size, seg_s * fs))
    f, p = signal.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nper // 2,
                        nfft=max(nfft, nper), detrend="constant")
    return Spectrum(f, p)


def _parabolic_peak(freqs: np.ndarray, psd: np.ndarray, i: int) -> float:
    if 0 < i < psd.size - 1:
        a, b, c = psd[i - 1], psd[i], psd[i + 1]
        denom = a - 2 * b + c
        if abs(denom) > 1e-20:
            delta = 0.5 * (a - c) / denom
            if -1 < delta < 1:
                return float(freqs[i] + delta * (freqs[1] - freqs[0]))
    return float(freqs[i])


def peak_frequency(spec: Spectrum, band=HR_BAND, prev_hz: float | None = None) -> float | None:
    """Dominant in-band frequency with a sub-harmonic guard."""
    m = (spec.freqs >= band[0]) & (spec.freqs <= band[1])
    if not np.any(m) or spec.psd[m].max() <= 0:
        return None
    idx = np.flatnonzero(m)
    i = idx[np.argmax(spec.psd[m])]
    f0 = _parabolic_peak(spec.freqs, spec.psd, i)
    # Harmonic guard: the 2nd harmonic of the pulse can dominate. If the half-frequency
    # is in band and carries >= 50% of the peak power, prefer it unless history says no.
    half = f0 / 2
    if half >= band[0]:
        hm = (spec.freqs >= half - 0.05) & (spec.freqs <= half + 0.05)
        if np.any(hm) and spec.psd[hm].max() >= 0.5 * spec.psd[i]:
            if prev_hz is None or abs(half - prev_hz) < abs(f0 - prev_hz):
                j = np.flatnonzero(hm)[np.argmax(spec.psd[hm])]
                f0 = _parabolic_peak(spec.freqs, spec.psd, j)
    return f0


def snr_db(spec: Spectrum, f0: float, band=SNR_BAND) -> float:
    """de Haan & Jeanne 2013 SNR: power within +-0.1 Hz of f0 and +-0.2 Hz of 2*f0
    divided by the remaining power in the band, in dB."""
    f, p = spec.freqs, spec.psd
    inband = (f >= band[0]) & (f <= band[1])
    sig = ((f >= f0 - 0.1) & (f <= f0 + 0.1)) | ((f >= 2 * f0 - 0.2) & (f <= 2 * f0 + 0.2))
    ps = p[inband & sig].sum()
    pn = p[inband & ~sig].sum()
    if ps <= 0 or pn <= 0:
        return -20.0
    return float(10 * np.log10(ps / pn))


def peak_count_hr(x: np.ndarray, fs: float = FS) -> tuple[float | None, np.ndarray]:
    """Time-domain cross-check: median inter-beat interval of detected systolic peaks."""
    x = np.asarray(x, dtype=float)
    if x.size < fs * 3 or x.std() == 0:
        return None, np.array([], dtype=int)
    peaks, _ = signal.find_peaks(x, distance=max(1, int(0.33 * fs)), prominence=0.3 * x.std())
    if peaks.size < 3:
        return None, peaks
    ibi = np.diff(peaks) / fs
    ibi = ibi[(ibi > 60 / 200) & (ibi < 60 / 40)]
    if ibi.size < 2:
        return None, peaks
    return float(60.0 / np.median(ibi)), peaks


def template_correlation(x: np.ndarray, peaks: np.ndarray, fs: float = FS) -> float | None:
    """Mean correlation of each beat with the average beat (Orphanidou-style SQI)."""
    if peaks.size < 4:
        return None
    half = int(0.5 * np.median(np.diff(peaks)))
    if half < 3:
        return None
    beats = [x[p - half:p + half] for p in peaks if p - half >= 0 and p + half <= x.size]
    if len(beats) < 3:
        return None
    beats = np.array(beats)
    tmpl = beats.mean(axis=0)
    cors = [np.corrcoef(b, tmpl)[0, 1] for b in beats if b.std() > 0]
    return float(np.nanmean(cors)) if cors else None


# --------------------------------------------------------------------------- quality

@dataclass
class WindowResult:
    t_end: float
    hr: float | None
    hr_chrom: float | None
    hr_green: float | None
    hr_peaks: float | None
    snr_db: float
    level: str
    reasons: list[str] = field(default_factory=list)


def grade(snr: float, *, face_present: float | None = None, motion: float | None = None,
          luma: float | None = None, clip: float | None = None, agree: float | None = None,
          peak_diff: float | None = None, finger_ok: bool | None = None,
          template: float | None = None) -> tuple[str, list[str]]:
    """Map the individual quality checks onto Good / Fair / Poor with actionable reasons."""
    th = THRESHOLDS
    poor: list[str] = []
    fair: list[str] = []
    if finger_ok is False:
        poor.append("Cover the rear camera and flash completely with your fingertip")
    if face_present is not None:
        if face_present < th["face_present_fair"]:
            poor.append("Face not found often enough - face the camera")
        elif face_present < th["face_present_good"]:
            fair.append("Face tracking dropped briefly")
    if motion is not None:
        if motion > th["motion_fair"]:
            poor.append("Too much movement - hold still")
        elif motion > th["motion_good"]:
            fair.append("Slight movement detected")
    if luma is not None:
        if luma < th["luma_min"]:
            poor.append("Too dark - add a front light")
        elif luma > th["luma_max"]:
            poor.append("Too bright - avoid direct glare")
    if clip is not None and clip > th["clip_fair"]:
        (poor if clip > th["clip_poor"] else fair).append(
            "Parts of the skin are over-exposed - reduce glare")
    if snr < th["snr_fair_db"]:
        poor.append("Pulse signal is weak (low SNR)")
    elif snr < th["snr_good_db"]:
        fair.append("Pulse signal is moderate")
    if agree is not None:
        if agree > th["agree_fair_bpm"]:
            poor.append("POS and CHROM methods disagree")
        elif agree > th["agree_good_bpm"]:
            fair.append("POS and CHROM methods differ slightly")
    if peak_diff is not None and peak_diff > th["peak_vs_fft_bpm"]:
        fair.append("Beat-count and spectrum estimates differ")
    if template is not None:
        if template < th["template_fair"]:
            poor.append("Beat shape is inconsistent")
        elif template < th["template_good"]:
            fair.append("Beat shape is somewhat irregular")
    if poor:
        return "poor", poor + fair
    if fair:
        return "fair", fair
    return "good", []


# --------------------------------------------------------------------------- analysis

def _window_stat(values: np.ndarray | None, tu: np.ndarray, t0: float, t1: float, fn) -> float | None:
    if values is None:
        return None
    m = (tu >= t0) & (tu <= t1)
    return float(fn(values[m])) if np.any(m) else None


def _summarize(windows: list[WindowResult]) -> dict:
    accepted = [w for w in windows if w.level != "poor" and w.hr is not None]
    hrs = np.array([w.hr for w in accepted])
    if hrs.size == 0:
        return {"hr_bpm": None, "hr_iqr": None, "accepted_fraction": 0.0,
                "level": "poor", "n_windows": len(windows)}
    q1, q3 = np.percentile(hrs, [25, 75])
    good = sum(w.level == "good" for w in accepted)
    frac = len(accepted) / max(1, len(windows))
    level = "good" if good >= 0.6 * len(windows) else ("fair" if frac >= 0.5 else "poor")
    return {"hr_bpm": round(float(np.median(hrs)), 1),
            "hr_iqr": [round(float(q1), 1), round(float(q3), 1)],
            "accepted_fraction": round(frac, 3), "level": level,
            "n_windows": len(windows)}


def _downsample(tu: np.ndarray, x: np.ndarray, max_points: int = 900):
    step = max(1, int(np.ceil(x.size / max_points)))
    xs = x[::step]
    scale = np.max(np.abs(xs)) or 1.0
    return {"t": np.round(tu[::step] - tu[0], 3).tolist(), "y": np.round(xs / scale, 4).tolist()}


def _spectrum_payload(spec: Spectrum, band=(0.5, 4.0)):
    m = (spec.freqs >= band[0]) & (spec.freqs <= band[1])
    p = spec.psd[m]
    p = p / (p.max() or 1.0)
    step = max(1, int(np.ceil(p.size / 400)))
    return {"bpm": np.round(spec.freqs[m][::step] * 60, 2).tolist(), "power": np.round(p[::step], 4).tolist()}


def analyze_face(t_ms, rgb, *, face_present=None, motion=None, luma=None, clip=None,
                 window_s: float = 10.0, step_s: float = 1.0, band=HR_BAND) -> dict:
    """Full-session analysis of face ROI colour traces."""
    tu, c = resample_uniform(t_ms, rgb)
    aux = {}
    for name, arr in (("face", face_present), ("motion", motion), ("luma", luma), ("clip", clip)):
        if arr is not None and len(arr) == len(t_ms):
            aux[name] = resample_uniform(t_ms, np.asarray(arr, dtype=float))[1]
    duration = tu[-1] - tu[0]
    if duration < 8:
        raise ValueError("recording too short: need at least 8 seconds")

    def run(ci, method):
        raw = method(ci)
        return bandpass(detrend(raw), FS, band[0], SNR_BAND[1])

    windows: list[WindowResult] = []
    prev = None
    t = tu[0] + window_s
    while t <= tu[-1] + 1e-9:
        m = (tu > t - window_s) & (tu <= t)
        ci = c[m]
        sp = run(ci, pos)
        sc = run(ci, chrom)
        sg = bandpass(detrend(green(ci)), FS, band[0], SNR_BAND[1])
        spec = welch_psd(sp)
        f0 = peak_frequency(spec, band, prev)
        if f0 is None:
            windows.append(WindowResult(round(float(t - tu[0]), 2), None, None, None, None, -20.0, "poor",
                                        ["No pulse peak found"]))
            t += step_s
            continue
        snr = snr_db(spec, f0)
        fc = peak_frequency(welch_psd(sc), band, f0)
        fg = peak_frequency(welch_psd(sg), band, f0)
        hr_peaks, _ = peak_count_hr(bandpass(sp, FS, *band))
        hr = f0 * 60
        level, reasons = grade(
            snr,
            face_present=_window_stat(aux.get("face"), tu, t - window_s, t, np.mean),
            motion=_window_stat(aux.get("motion"), tu, t - window_s, t, np.median),
            luma=_window_stat(aux.get("luma"), tu, t - window_s, t, np.mean),
            clip=_window_stat(aux.get("clip"), tu, t - window_s, t, np.mean),
            agree=abs(hr - fc * 60) if fc else None,
            peak_diff=abs(hr - hr_peaks) if hr_peaks else None,
        )
        windows.append(WindowResult(round(float(t - tu[0]), 2), round(hr, 1),
                                    round(fc * 60, 1) if fc else None,
                                    round(fg * 60, 1) if fg else None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons))
        if level != "poor":
            prev = f0
        t += step_s

    # Whole-recording POS signal for display and an overall spectrum (last 30 s max).
    tail = tu >= tu[-1] - 30
    full = run(c, pos)
    spec_all = welch_psd(full[tail])
    f_all = peak_frequency(spec_all, band)
    summary = _summarize(windows)
    summary["hr_spectrum_last30s"] = round(f_all * 60, 1) if f_all else None
    summary["snr_db_last30s"] = round(snr_db(spec_all, f_all), 2) if f_all else None
    summary["duration_s"] = round(float(duration), 1)
    summary["method"] = "POS (Wang et al. 2017)"
    agree = [abs(w.hr - w.hr_chrom) for w in windows if w.hr and w.hr_chrom]
    summary["pos_chrom_median_diff"] = round(float(np.median(agree)), 1) if agree else None
    reasons = sorted({r for w in windows for r in w.reasons},
                     key=lambda r: -sum(r in w.reasons for w in windows))
    summary["top_issues"] = reasons[:4]
    return {"mode": "face", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu, bandpass(full, FS, *band)),
            "spectrum": _spectrum_payload(spec_all)}


def analyze_finger(t_ms, rgb, *, sat=None, window_s: float = 10.0, step_s: float = 1.0,
                   band=FINGER_BAND) -> dict:
    """Contact PPG from the rear camera with the flash on: inverted red-channel mean."""
    tu, c = resample_uniform(t_ms, rgb)
    sat_u = resample_uniform(t_ms, np.asarray(sat, dtype=float))[1] if sat is not None and len(sat) == len(t_ms) else None
    duration = tu[-1] - tu[0]
    if duration < 8:
        raise ValueError("recording too short: need at least 8 seconds")
    th = THRESHOLDS
    red = c[:, 0]
    sig_all = bandpass(detrend(-red), FS, *band)
    windows: list[WindowResult] = []
    prev = None
    t = tu[0] + window_s
    while t <= tu[-1] + 1e-9:
        m = (tu > t - window_s) & (tu <= t)
        cw = c[m]
        x = bandpass(detrend(-cw[:, 0]), FS, *band)
        spec = welch_psd(x)
        f0 = peak_frequency(spec, band, prev)
        r_mean, g_mean, b_mean = cw.mean(axis=0)
        finger_ok = bool(r_mean >= th["finger_red_min"] and r_mean > 1.5 * max(g_mean, b_mean))
        if f0 is None:
            windows.append(WindowResult(round(float(t - tu[0]), 2), None, None, None, None, -20.0,
                                        "poor", ["No pulse peak found"]))
            t += step_s
            continue
        snr = snr_db(spec, f0, (band[0], 4.0))
        hr_peaks, peaks = peak_count_hr(x)
        tmpl = template_correlation(x, peaks)
        hr = f0 * 60
        satw = _window_stat(sat_u, tu, t - window_s, t, np.mean)
        level, reasons = grade(snr, finger_ok=finger_ok, template=tmpl,
                               peak_diff=abs(hr - hr_peaks) if hr_peaks else None,
                               clip=satw if satw is not None else None)
        windows.append(WindowResult(round(float(t - tu[0]), 2), round(hr, 1), None, None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons))
        if level != "poor":
            prev = f0
        t += step_s
    tail = tu >= tu[-1] - 30
    spec_all = welch_psd(sig_all[tail])
    f_all = peak_frequency(spec_all, band)
    summary = _summarize(windows)
    summary["hr_spectrum_last30s"] = round(f_all * 60, 1) if f_all else None
    summary["snr_db_last30s"] = round(snr_db(spec_all, f_all, (band[0], 4.0)), 2) if f_all else None
    summary["duration_s"] = round(float(duration), 1)
    summary["method"] = "Contact PPG (inverted red channel, rear camera + flash)"
    summary["pos_chrom_median_diff"] = None
    reasons = sorted({r for w in windows for r in w.reasons},
                     key=lambda r: -sum(r in w.reasons for w in windows))
    summary["top_issues"] = reasons[:4]
    return {"mode": "finger", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu, sig_all),
            "spectrum": _spectrum_payload(spec_all)}
