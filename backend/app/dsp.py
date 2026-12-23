"""HiperPulse signal processing (authoritative server-side implementation).

Implemented by the HiperPulse team from the published papers:
  - POS:   Wang, den Brinker, Stuijk & de Haan, "Algorithmic principles of remote PPG",
           IEEE TBME 64(7), 2017.
  - CHROM: de Haan & Jeanne, "Robust pulse rate from chrominance-based rPPG",
           IEEE TBME 60(10), 2013.
  - Detrending: Tarvainen, Ranta-aho & Karjalainen, "An advanced detrending method with
           application to HRV analysis", IEEE TBME 49(2), 2002.
  - SNR:   de Haan & Jeanne 2013 (power around f0 and 2*f0 vs. rest of band).
  - Weighting face regions by signal quality: idea from Kumar, Veeraraghavan & Sabharwal,
           "DistancePPG", Biomedical Optics Express 6(5), 2015.
  - Following one steady rate through the spectrogram: idea from Zhu, Chen, Wong & Wu,
           "Adaptive multi-trace carving", IEEE Trans. Inf. Forensics Security 16, 2021.
Default parameters (1.6 s POS window, lambda=100, 0.7-3 Hz band) follow the values
reported in those papers and the rPPG-Toolbox benchmark (Liu et al., NeurIPS 2023).

The browser (frontend/js/dsp.js) mirrors this module for the live preview; this module
produces the numbers reported at the end of a session. Keys starting with "_" in the
returned analyses are internal arrays used by evidence.py and are removed before the
result leaves the server. Everything here is an experimental wellness estimate, not a
medical measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, sparse
from scipy.ndimage import uniform_filter1d
from scipy.sparse.linalg import spsolve

FS = 30.0  # uniform resampling rate, Hz
HR_BAND = (0.7, 3.0)  # 42-180 bpm search band (resting use)
SNR_BAND = (0.7, 4.0)  # band used for the SNR denominator
FINGER_BAND = (0.7, 3.5)
# High-pass corner of the pulse filter. It sits below the search band on purpose: a corner
# at 0.7 Hz weakens slow pulses (45-58 bpm) so much that their second harmonic can win.
FILTER_LO = 0.6

REGIONS = ("forehead", "left_cheek", "right_cheek")

# Rate tracking: how strongly spectral evidence counts, and how far the 10 s average rate
# may drift per 1 s step before it costs something.
TRACK_GAIN = 100.0
TRACK_BPM_PER_STEP = 1.0

# Engineering starting points, not published constants. Tune on your own validation data
# and keep in sync with frontend/js/config.js.
THRESHOLDS = {
    "snr_good_db": 3.0,
    "snr_fair_db": -1.0,  # below 0 dB a result also needs every cross-check (evidence.py)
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
    if n < l:
        return np.zeros(n)
    seg = sliding_window_view(c, l, axis=0)  # (windows, 3, l)
    mu = seg.mean(axis=2, keepdims=True)
    cn = seg / np.where(mu > 0, mu, np.inf)
    s1 = cn[:, 1] - cn[:, 2]
    s2 = -2 * cn[:, 0] + cn[:, 1] + cn[:, 2]
    sd2 = s2.std(axis=1)
    alpha = np.divide(s1.std(axis=1), sd2, out=np.zeros_like(sd2), where=sd2 > 1e-12)
    p = s1 + alpha[:, None] * s2
    p = np.where((mu > 0).all(axis=1), p - p.mean(axis=1, keepdims=True), 0.0)
    at = np.arange(n - l + 1)[:, None] + np.arange(l)
    return np.bincount(at.ravel(), weights=p.ravel(), minlength=n)


def chrom(rgb: np.ndarray, fs: float = FS, win_s: float = 1.6,
          band: tuple[float, float] = (FILTER_LO, HR_BAND[1])) -> np.ndarray:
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


# --------------------------------------------------------------------------- fusion and tracking

def pulse_filter(x: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Detrend and band-pass one raw pulse signal (corner slightly below the search band)."""
    return bandpass(detrend(x), FS, FILTER_LO, band[1])


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x - x.mean()))))


def fuse(segments: list[np.ndarray], quality: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Combine one window of several regions' pulse signals -> (signal, weights).

    Every region is first scaled to the same spread, so a region with motion, glare or
    shadow cannot drown the others - and a covered region that is quiet only because it has
    no pulse cannot take over, which plain inverse-variance weighting would allow.
    ``quality`` then favours the regions that carry the pulse (see region_quality).
    """
    rms = np.array([_rms(x) for x in segments])
    ok = rms > 1e-12
    w = np.where(ok, 1.0 / np.where(ok, rms, 1.0), 0.0)
    if quality is not None and np.any(w * quality > 0):
        w = w * quality
    if w.sum() <= 0:
        return np.zeros_like(segments[0]), np.zeros(len(segments))
    w = w / w.sum()
    return sum(wi * (x - x.mean()) for wi, x in zip(w, segments)), w


def region_quality(windows: list[list[np.ndarray]], fused: list[np.ndarray],
                   rates_hz: list[float | None]) -> np.ndarray:
    """Pulse strength over noise power for each region at the tracked rate, over all windows.

    Strength is the part of the region's signal that moves together with the fused signal
    within +-0.1 Hz of the rate; noise is its power away from the rate and its harmonic.
    """
    n_reg = len(windows[0])
    strength, noise = np.zeros(n_reg), np.zeros(n_reg)
    for segs, x, f0 in zip(windows, fused, rates_hz):
        if f0 is None:
            continue
        win = signal.windows.hann(x.size, sym=False)
        freqs = np.fft.rfftfreq(4096, 1 / FS)
        near = np.abs(freqs - f0) <= 0.1
        away = ((freqs >= SNR_BAND[0]) & (freqs <= SNR_BAND[1])
                & (np.abs(freqs - f0) > 0.15) & (np.abs(freqs - 2 * f0) > 0.2))
        ref = np.fft.rfft(x * win, 4096)[near]
        ref = ref / (np.sqrt(np.sum(np.abs(ref) ** 2)) or 1.0)
        for i, seg in enumerate(segs):
            r = _rms(seg)
            if r <= 1e-12:
                continue
            spec = np.fft.rfft((seg - seg.mean()) / r * win, 4096)
            strength[i] += float(np.real(np.vdot(ref, spec[near])))
            noise[i] += float(np.mean(np.abs(spec[away]) ** 2))
    q = np.divide(np.clip(strength, 0, None), noise, out=np.zeros(n_reg), where=noise > 0)
    return q / q.max() if q.max() > 0 else np.ones(n_reg)


def power_share(spec: Spectrum, band=HR_BAND, ref_band=SNR_BAND) -> np.ndarray:
    """In-band spectrum as a share of the total pulse-band power (0 where there is none)."""
    m = (spec.freqs >= band[0]) & (spec.freqs <= band[1])
    total = spec.psd[(spec.freqs >= ref_band[0]) & (spec.freqs <= ref_band[1])].sum()
    return spec.psd[m] / total if total > 0 else np.zeros(int(m.sum()))


def track_rate(shares: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Follow one steady rate through consecutive window spectra (Viterbi search).

    Picks the path that collects the most spectral power while a change of
    TRACK_BPM_PER_STEP per window step is cheap and a sudden jump is expensive. One noisy
    window can therefore no longer pull the estimate to a wrong peak.
    ``shares``: (windows, frequencies). Returns the tracked frequency (Hz) per window.
    """
    e = TRACK_GAIN * np.asarray(shares, dtype=float)
    cost = 0.5 * ((freqs[:, None] - freqs[None, :]) * 60 / TRACK_BPM_PER_STEP) ** 2
    n, k = e.shape
    back = np.zeros((n, k), dtype=int)
    score = e[0].copy()
    rows = np.arange(k)
    for i in range(1, n):
        cand = score[None, :] - cost
        back[i] = cand.argmax(axis=1)
        score = cand[rows, back[i]] + e[i]
    path = np.empty(n, dtype=int)
    path[-1] = int(score.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return freqs[path]


def nearest_peak(spec: Spectrum, f_hz: float, band=HR_BAND, reach_hz: float = 0.1) -> float:
    """Exact position of the spectral peak next to a tracked frequency."""
    idx = np.flatnonzero((np.abs(spec.freqs - f_hz) <= reach_hz)
                         & (spec.freqs >= band[0]) & (spec.freqs <= band[1]))
    if idx.size == 0 or spec.psd[idx].max() <= 0:
        return float(f_hz)
    i = idx[np.argmax(spec.psd[idx])]
    return float(f_hz) if i in (idx[0], idx[-1]) else _parabolic_peak(spec.freqs, spec.psd, i)


def _track(signals: list[np.ndarray], window_s: float, band, harmonic: float = 0.0) -> list[float | None]:
    """Tracked rate (Hz) for each window signal; None where a window has no signal at all."""
    if not signals:
        return []
    specs = [welch_psd(x, seg_s=window_s) for x in signals]
    f = specs[0].freqs
    m = (f >= band[0]) & (f <= band[1])
    shares = np.array([power_share(sp, band) for sp in specs])
    score = shares
    if harmonic:
        twice = 2 * np.flatnonzero(m)
        total = shares.sum(axis=1) > 0
        score = shares + harmonic * np.array([power_share(sp, (0, f[-1]))[np.minimum(twice, f.size - 1)] if ok
                                              else np.zeros(twice.size) for sp, ok in zip(specs, total)])
    path = track_rate(score, f[m])
    return [nearest_peak(sp, p, band) if sh.max() > 0 else None for sp, p, sh in zip(specs, path, shares)]


def _overlap_add(pieces: list[np.ndarray], starts: list[int], n: int) -> np.ndarray:
    """Join the fused windows into one continuous signal for display and evidence checks."""
    out, norm = np.zeros(n), np.zeros(n)
    win = signal.windows.hann(pieces[0].size, sym=False) + 1e-3
    for x, s in zip(pieces, starts):
        out[s:s + x.size] += x * win
        norm[s:s + x.size] += win
    return np.divide(out, norm, out=np.zeros(n), where=norm > 0)


def steady_rate(x: np.ndarray, rates: list[float | None], starts: list[int], length: int) -> np.ndarray:
    """Stretch time so that the tracked rate becomes constant (order tracking).

    Clarity and repetition can then be judged over the whole recording without punishing a
    heart rate that really changes, for example while it settles after climbing stairs."""
    known = [(s + length / 2, f) for s, f in zip(starts, rates) if f]
    if len(known) < 2:
        return np.asarray(x, dtype=float)
    mid, hz = np.array(known).T
    beats = np.cumsum(np.interp(np.arange(x.size), mid, hz)) / FS
    grid = np.arange(beats[0], beats[-1], float(np.median(hz)) / FS)
    return np.interp(grid, beats, x)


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


def _trimmed_mean(v: np.ndarray, share: float = 0.1) -> float:
    v = np.sort(v)
    k = int(v.size * share)
    return float(v[k:v.size - k].mean())


def _summarize(windows: list[WindowResult]) -> dict:
    """One number for the recording: the average of the accepted windows without the highest
    and lowest 10%. While the rate is falling this is closer to the true average than a median.
    ``hr_end_bpm`` covers only the last 10 s, for comparison with a device that is read when
    the recording ends."""
    accepted = [w for w in windows if w.level != "poor" and w.hr is not None]
    hrs = np.array([w.hr for w in accepted])
    if hrs.size == 0:
        return {"hr_bpm": None, "hr_iqr": None, "hr_end_bpm": None, "accepted_fraction": 0.0,
                "level": "poor", "n_windows": len(windows)}
    end = accepted[-1] if accepted[-1].t_end >= windows[-1].t_end - 2 else None
    q1, q3 = np.percentile(hrs, [25, 75])
    good = sum(w.level == "good" for w in accepted)
    frac = len(accepted) / max(1, len(windows))
    level = "good" if good >= 0.6 * len(windows) else ("fair" if frac >= 0.5 else "poor")
    return {"hr_bpm": round(_trimmed_mean(hrs), 1),
            "hr_iqr": [round(float(q1), 1), round(float(q3), 1)],
            "hr_end_bpm": round(end.hr, 1) if end else None,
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


def _window_starts(n: int, window_s: float, step_s: float) -> tuple[list[int], int]:
    length, hop = int(round(window_s * FS)), int(round(step_s * FS))
    return list(range(0, n - length + 1, hop)), length


def _fuse_and_track(signals: list[np.ndarray], starts: list[int], length: int, window_s: float, band):
    """Fused window signals, tracked rates (Hz) and mean region weights for one rPPG method."""
    windows = [[x[s:s + length] for x in signals] for s in starts]
    fused = [fuse(w)[0] for w in windows]
    rates = _track(fused, window_s, band)
    quality = None
    if windows and len(signals) > 1:
        quality = region_quality(windows, fused, rates)
        fused = [fuse(w, quality)[0] for w in windows]
        rates = _track(fused, window_s, band)
    weights = np.mean([fuse(w, quality)[1] for w in windows], axis=0) if windows else np.zeros(len(signals))
    return fused, rates, weights


def analyze_face(t_ms, rgb, *, regions=None, face_present=None, motion=None, luma=None, clip=None,
                 window_s: float = 10.0, step_s: float = 1.0, band=HR_BAND) -> dict:
    """Full-session analysis of face ROI colour traces.

    With ``regions`` (forehead, left_cheek, right_cheek) the pulse is extracted from each
    region separately and combined by quality; without them the overall trace is used."""
    tu, c = resample_uniform(t_ms, rgb)
    aux = {}
    for name, arr in (("face", face_present), ("motion", motion), ("luma", luma), ("clip", clip)):
        if arr is not None and len(arr) == len(t_ms):
            aux[name] = resample_uniform(t_ms, np.asarray(arr, dtype=float))[1]
    duration = tu[-1] - tu[0]
    if duration < 8:
        raise ValueError("recording too short: need at least 8 seconds")

    traces = {k: resample_uniform(t_ms, regions[k])[1] for k in REGIONS if k in regions} if regions else {}
    if not traces:
        traces = {"face": c}
    starts, length = _window_starts(tu.size, window_s, step_s)
    pulses = {k: pulse_filter(pos(v), SNR_BAND) for k, v in traces.items()}
    fused, rates, weights = _fuse_and_track(list(pulses.values()), starts, length, window_s, band)
    _, rates_chrom, _ = _fuse_and_track(
        [pulse_filter(chrom(v), SNR_BAND) for v in traces.values()], starts, length, window_s, band)
    sg = pulse_filter(green(c), SNR_BAND)

    windows: list[WindowResult] = []
    for s, x, f0, fc in zip(starts, fused, rates, rates_chrom):
        t0, t1 = tu[s], tu[s + length - 1]
        t_end = round(float(s / FS + window_s), 2)
        if f0 is None:
            windows.append(WindowResult(t_end, None, None, None, None, -20.0, "poor", ["No pulse peak found"]))
            continue
        snr = snr_db(welch_psd(x, seg_s=window_s), f0)
        fg = peak_frequency(welch_psd(sg[s:s + length], seg_s=window_s), band, f0)
        hr_peaks, _ = peak_count_hr(bandpass(x, FS, FILTER_LO, band[1]))
        hr = f0 * 60
        level, reasons = grade(
            snr,
            face_present=_window_stat(aux.get("face"), tu, t0, t1, np.mean),
            motion=_window_stat(aux.get("motion"), tu, t0, t1, np.median),
            luma=_window_stat(aux.get("luma"), tu, t0, t1, np.mean),
            clip=_window_stat(aux.get("clip"), tu, t0, t1, np.mean),
            agree=abs(hr - fc * 60) if fc else None,
            peak_diff=abs(hr - hr_peaks) if hr_peaks else None,
        )
        windows.append(WindowResult(t_end, round(hr, 1), round(fc * 60, 1) if fc else None,
                                    round(fg * 60, 1) if fg else None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons))

    # Fused signal over the whole recording, for display and an overall spectrum (last 30 s max).
    n = starts[-1] + length if starts else tu.size
    full = _overlap_add(fused, starts, n) if starts else pulse_filter(pos(c), SNR_BAND)
    tail = slice(max(0, n - int(30 * FS)), n)
    spec_all = welch_psd(full[tail])
    f_all = peak_frequency(spec_all, band)
    summary = _summarize(windows)
    summary["hr_spectrum_last30s"] = round(f_all * 60, 1) if f_all else None
    summary["snr_db_last30s"] = round(snr_db(spec_all, f_all), 2) if f_all else None
    fg_all = peak_frequency(welch_psd(sg[tail]), band)
    summary["hr_green_last30s"] = round(fg_all * 60, 1) if fg_all else None
    summary["duration_s"] = round(float(duration), 1)
    summary["method"] = "POS (Wang et al. 2017)"
    if len(traces) > 1:
        summary["region_weights"] = {k: round(float(w), 2) for k, w in zip(traces, weights)}
    agree = [abs(w.hr - w.hr_chrom) for w in windows if w.hr and w.hr_chrom]
    summary["pos_chrom_median_diff"] = round(float(np.median(agree)), 1) if agree else None
    summary["top_issues"] = _top_issues(windows)
    wave = bandpass(full, FS, FILTER_LO, band[1])
    return {"mode": "face", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu[:n], wave),
            "spectrum": _spectrum_payload(spec_all),
            "_signal": wave, "_steady": steady_rate(wave, rates, starts, length),
            "_rgb": c, "_hr": _median_bpm(rates),
            "_region_hr": {k: _median_bpm(_track([x[s:s + length] for s in starts], window_s, band))
                           for k, x in pulses.items()} if len(pulses) > 1 else {}}


def _top_issues(windows: list[WindowResult]) -> list[str]:
    reasons = {r for w in windows for r in w.reasons}
    return sorted(reasons, key=lambda r: (-sum(r in w.reasons for w in windows), r))[:4]


def _median_bpm(rates: list[float | None]) -> float | None:
    hz = [f for f in rates if f is not None]
    return float(np.median(hz)) * 60 if hz else None


def analyze_finger(t_ms, rgb, *, sat=None, window_s: float = 10.0, step_s: float = 1.0,
                   band=FINGER_BAND) -> dict:
    """Contact PPG from the rear camera with the flash on: inverted red-channel mean."""
    tu, c = resample_uniform(t_ms, rgb)
    sat_u = resample_uniform(t_ms, np.asarray(sat, dtype=float))[1] if sat is not None and len(sat) == len(t_ms) else None
    duration = tu[-1] - tu[0]
    if duration < 8:
        raise ValueError("recording too short: need at least 8 seconds")
    th = THRESHOLDS
    sig_all = pulse_filter(-c[:, 0], band)
    starts, length = _window_starts(tu.size, window_s, step_s)
    # A fingertip pulse has a strong second harmonic, so a rate also gets credit for power at
    # twice its frequency; otherwise slow pulses could be reported at double their rate.
    segs = [sig_all[s:s + length] for s in starts]
    rates = _track(segs, window_s, band, harmonic=0.5)
    windows: list[WindowResult] = []
    for s, x, f0 in zip(starts, segs, rates):
        t0, t1 = tu[s], tu[s + length - 1]
        t_end = round(float(s / FS + window_s), 2)
        r_mean, g_mean, b_mean = c[s:s + length].mean(axis=0)
        finger_ok = bool(r_mean >= th["finger_red_min"] and r_mean > 1.5 * max(g_mean, b_mean))
        if f0 is None:
            windows.append(WindowResult(t_end, None, None, None, None, -20.0, "poor", ["No pulse peak found"]))
            continue
        snr = snr_db(welch_psd(x, seg_s=window_s), f0, (band[0], 4.0))
        hr_peaks, peaks = peak_count_hr(x)
        hr = f0 * 60
        level, reasons = grade(snr, finger_ok=finger_ok, template=template_correlation(x, peaks),
                               peak_diff=abs(hr - hr_peaks) if hr_peaks else None,
                               clip=_window_stat(sat_u, tu, t0, t1, np.mean))
        windows.append(WindowResult(t_end, round(hr, 1), None, None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons))
    tail = slice(max(0, tu.size - int(30 * FS)), tu.size)
    spec_all = welch_psd(sig_all[tail])
    f_all = peak_frequency(spec_all, band)
    summary = _summarize(windows)
    summary["hr_spectrum_last30s"] = round(f_all * 60, 1) if f_all else None
    summary["snr_db_last30s"] = round(snr_db(spec_all, f_all, (band[0], 4.0)), 2) if f_all else None
    summary["duration_s"] = round(float(duration), 1)
    summary["method"] = "Contact PPG (inverted red channel, rear camera + flash)"
    summary["pos_chrom_median_diff"] = None
    summary["top_issues"] = _top_issues(windows)
    return {"mode": "finger", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu, sig_all),
            "spectrum": _spectrum_payload(spec_all),
            "_signal": sig_all, "_steady": steady_rate(sig_all, rates, starts, length),
            "_rgb": c, "_hr": _median_bpm(rates)}
