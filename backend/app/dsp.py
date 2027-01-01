"""HiperPulse signal processing (authoritative server-side implementation).

Implemented by the HiperPulse team from the published papers:
  - POS:   Wang, den Brinker, Stuijk & de Haan, "Algorithmic principles of remote PPG",
           IEEE TBME 64(7), 2017.
  - CHROM: de Haan & Jeanne, "Robust pulse rate from chrominance-based rPPG",
           IEEE TBME 60(10), 2013.
  - Adaptive colour mix: known colour direction of blood from de Haan & van Leest, "Improved
           motion robustness of remote-PPG by using the blood volume pulse signature",
           Physiol. Meas. 35(9), 2014; the background as a reference for light changes from
           Li, Chen, Zhao & Pietikainen, "Remote heart rate measurement from face videos under
           realistic situations", CVPR 2014.
  - One mix for two face regions and the wall, separate for every frequency: minimum-variance
           weights with a known signal direction, Capon, "High-resolution frequency-wavenumber
           spectrum analysis", Proc. IEEE 57(8), 1969.
  - Detrending: Tarvainen, Ranta-aho & Karjalainen, "An advanced detrending method with
           application to HRV analysis", IEEE TBME 49(2), 2002.
  - SNR:   de Haan & Jeanne 2013 (power around f0 and 2*f0 vs. rest of band).
  - Weighting face regions by signal quality: idea from Kumar, Veeraraghavan & Sabharwal,
           "DistancePPG", Biomedical Optics Express 6(5), 2015.
  - Following one steady rate through the spectrogram: idea from Zhu, Chen, Wong & Wu,
           "Adaptive multi-trace carving", IEEE Trans. Inf. Forensics Security 16, 2021.
  - Certainty of the tracked rate: forward-backward algorithm for hidden Markov models,
           Rabiner, "A tutorial on hidden Markov models", Proc. IEEE 77(2), 1989.
Default parameters (1.6 s POS window, lambda=100, 0.7-3 Hz band) follow the values
reported in those papers and the rPPG-Toolbox benchmark (Liu et al., NeurIPS 2023).

The browser (frontend/js/dsp.js) mirrors this module for the live preview; this module
produces the numbers reported at the end of a session. Keys starting with "_" in the
returned analyses are internal arrays used by evidence.py and are removed before the
result leaves the server. Everything here is an experimental wellness estimate, not a
medical measurement.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.linalg import solveh_banded
from scipy.ndimage import uniform_filter1d

FS = 30.0  # uniform resampling rate, Hz
HR_BAND = (0.7, 3.0)  # 42-180 bpm search band (resting use)
SNR_BAND = (0.7, 4.0)  # band used for the SNR denominator
FINGER_BAND = (0.7, 3.5)
# High-pass corner of the pulse filter. It sits below the search band on purpose: a corner
# at 0.7 Hz weakens slow pulses (45-58 bpm) so much that their second harmonic can win.
FILTER_LO = 0.6

REGIONS = ("forehead", "left_cheek", "right_cheek")

# Colour change of the skin with every heartbeat, green = 1 (de Haan & van Leest 2014).
PBV_DIR = np.array([0.33, 0.77, 0.53]) / 0.77

# Rate tracking: how strongly spectral evidence counts, and how far the 10 s average rate
# may drift per 1 s step before it costs something.
TRACK_GAIN = 100.0
TRACK_BPM_PER_STEP = 1.0

# Certainty of the tracked rate (rate_certainty). Neighbouring windows share 90% of their data, so a
# window counts less here than in the tracker. The first and the last window count more, because no
# other window covers the two ends of the recording. A resting heart is not a metronome: the rate may
# rise or fall, usually by CERTAIN_DRIFT bpm per second, and mostly keeps doing so for a few seconds.
CERTAIN_GAIN = 10.0
CERTAIN_EDGE = 4.5
CERTAIN_BPM = 5.0
CERTAIN_DRIFT = 0.6
CERTAIN_KEEP = 0.8  # share of a rise or fall that is left one second later
CERTAIN_JITTER = 0.7  # bpm the rate may move in a second on top of that
CERTAIN_NFFT = 2048
CERTAIN_CHANGES = np.arange(-3, 4) * 60 * FS / CERTAIN_NFFT  # -2.6 to 2.6 bpm per second

# Face recordings add up two kinds of evidence for every rate: its share of the power of the fused
# signals (as above, counted SHARE_PART times), and its power in the joint mixes compared with the noise
# there (counted MIX_GAIN times). They fail in different recordings, so together they fail less often.
SHARE_PART = 0.7
MIX_GAIN = 0.05

LAMP_HZ = (100.0, 120.0)  # flicker of lamps on 50 and 60 Hz mains
FLICKER_SEARCH_HZ = 0.3  # the mains frequency and the camera speed are not exact
FLICKER_REMOVE = 4.0  # strength from which the flicker is taken out
FLICKER_NEAR_HZ = 0.1  # a rate this close to where a lamp shows up is checked again without that rhythm

# Engineering starting points, not published constants. Tune on your own validation data
# and keep in sync with frontend/js/config.js.
THRESHOLDS = {
    "snr_good_db": 3.0,
    "snr_fair_db": -1.0,
    "certain_min": 0.5,  # per window; the whole recording needs more (evidence.py)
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


def camera_fps(t_ms) -> float:
    """Pictures per second of the camera, precise to about 0.01, also when some pictures got lost."""
    t = np.unique(np.asarray(t_ms, dtype=float)) / 1000.0
    dt = np.diff(t)
    return float(np.maximum(1, np.round(dt / np.median(dt))).sum() / (t[-1] - t[0]))


def speed_sections(t_ms, fs: float = FS, block_s: float = 2.0) -> list[tuple[float, slice]]:
    """Parts of a recording with one camera speed: [(pictures per second, samples on the uniform grid), ...].

    A camera gets faster when the light gets brighter, and a lamp then shows up at another rate or not at all.
    Two seconds only give a rough speed, so each block is compared with the whole part before it."""
    t = np.unique(np.asarray(t_ms, dtype=float))
    t = t - t[0]

    def speed(a, b):
        inside = t[(t >= 1000 * a) & (t <= 1000 * b)]
        return camera_fps(inside) if len(inside) > 3 else 0.0

    parts: list[list[float]] = []  # start and end in seconds
    for a in np.arange(0.0, t[-1] / 1000, block_s):
        fps = speed(a, a + block_s)
        if not fps:
            continue  # hardly any pictures
        if parts and parts[-1][1] == a and abs(fps - speed(*parts[-1])) <= 0.04 * fps:
            parts[-1][1] = a + block_s
        else:
            parts.append([a, a + block_s])
    out: list[list[float]] = []
    for a, b in parts:
        if b - a < 8.0:
            continue
        if out and a - out[-1][1] <= 2 * block_s and abs(speed(a, b) - speed(*out[-1])) <= 0.02 * speed(a, b):
            out[-1][1] = b  # the same speed goes on after a short disturbance
        else:
            out.append([a, b])
    return [(speed(a, b), slice(int(a * fs), int(b * fs))) for a, b in out]


def flicker_rates(fps: float, mains_hz: int | None = None) -> list[float]:
    """Rates (Hz) at which the flicker of lamps can show up in the pulse band of a camera with this speed.

    Lamps on 50 Hz mains flicker 100 times per second, on 60 Hz 120 times. Nobody sees it, but a camera
    that takes 10.29 pictures per second sees 100 Hz as a slow rhythm of 2.9 Hz or 175 bpm (aliasing).
    At 30 pictures per second it falls outside the pulse band. Without ``mains_hz`` both are possible."""
    seen = {round(abs(hz - round(hz / fps) * fps), 4) for hz in LAMP_HZ if mains_hz in (None, hz / 2)}
    return sorted(f for f in seen if 0.6 <= f <= HR_BAND[1] + 0.2)


def find_flicker(fps: float, traces: list[np.ndarray], wall: np.ndarray | None = None, fs: float = FS,
                 mains_hz: int | None = None) -> list[dict]:
    """Look for the flicker of a lamp near every rate where it can show up at this camera speed.

    -> [{"hz", "strength", "freqs", "strengths", "expected"}, ...]: the clearest rate, its strength, the
    strength at every rate searched, and the rate expected from the camera speed. Strength: power of the colour changes that blood can't cause, compared with
    their usual power at the neighbouring rates. Without a flickering lamp it is about 1, at most 3."""
    rates = flicker_rates(fps, mains_hz)
    if not rates or len(traces[0]) < 8 * fs:
        return []
    x = np.log(np.maximum(np.hstack(list(traces) + ([wall] if wall is not None else [])), 1.0)).T
    n = x.shape[1]
    x = np.stack([bandpass(c, fs, 0.4, 5.0) for c in x])
    size = x.std(axis=1)
    alive = size > 1e-9
    blood = np.zeros((len(traces), len(x)))
    for i in range(len(traces)):
        blood[i, 3 * i:3 * i + 3] = PBV_DIR
    blood = blood[:, alive] / size[alive]
    blood = blood[np.any(blood, axis=1)]
    if not alive.any() or not len(blood):
        return []
    s = np.fft.rfft(x[alive] / size[alive, None] * np.hanning(n), 4 * n, axis=1)
    freqs = np.fft.rfftfreq(4 * n, 1 / fs)

    def strength(at, around, f):
        cov = np.einsum("af,bf->ab", s[:, around], s[:, around].conj()).real / len(around)
        inv = np.linalg.inv(cov + 0.03 * np.trace(cov) / len(cov) * np.eye(len(cov)))
        other = inv - inv @ blood.T @ np.linalg.pinv(blood @ inv @ blood.T) @ blood @ inv
        power = lambda k: np.einsum("ai,ab,bi->i", s[:, k].conj(), other, s[:, k]).real  # noqa: E731
        usual = power(around)
        low, high = usual[freqs[around] < f], usual[freqs[around] > f]  # noise is often stronger at low rates
        return power(at) / max([np.median(v) for v in (low, high) if len(v) >= 5] + [1e-12])

    out = []
    for f in rates:
        at = np.flatnonzero(np.abs(freqs - f) <= FLICKER_SEARCH_HZ)
        near = np.flatnonzero((np.abs(freqs - f) > 0.1) & (np.abs(freqs - f) < 0.9) & (freqs > 0.45) & (freqs < 4.9))[::2]
        peak = freqs[at[strength(at, near, f).argmax()]]
        q = strength(at, near[np.abs(freqs[near] - peak) > 0.1], peak)
        out.append({"hz": float(freqs[at[q.argmax()]]), "strength": float(q.max()), "freqs": freqs[at], "strengths": q,
                    "expected": f, "removed": False})
    return out


def evenness(x: np.ndarray, hz: float, fs: float = FS) -> float:
    """How even the rhythm near ``hz`` is, from 0 to 1. A lamp keeps exactly one rate, so it comes close to 1.
    A heart always speeds up and slows down a little, which spreads its line in the spectrum."""
    def share(v):
        power = np.abs(np.fft.rfft(v * np.hanning(len(v)), 4 * len(v))) ** 2
        freqs = np.fft.rfftfreq(4 * len(v), 1 / fs)
        near = np.flatnonzero(np.abs(freqs - hz) <= 0.15)
        away = np.abs(freqs - freqs[near[power[near].argmax()]])
        return power[away <= 0.012].sum() / (power[away <= 0.15].sum() + 1e-30)
    return float(share(np.asarray(x, dtype=float)) / share(np.sin(2 * np.pi * hz * np.arange(len(x)) / fs)))


def remove_rhythm(x: np.ndarray, hz: float, fs: float = FS, width_hz: float = 0.06) -> np.ndarray:
    """Take one steady rhythm out of a trace (n,) or (n, C); it may vary slowly in size and by +-width_hz."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = np.arange(n) / fs
    steps = max(1, int(np.ceil(2 * width_hz * n / fs)))
    w = 2 * np.pi * (hz + np.arange(-steps, steps + 1) * fs / (2 * n))
    basis = np.concatenate([np.cos(np.outer(t, w)), np.sin(np.outer(t, w))], axis=1)
    # Both sides get the same filter, so slow changes of the light don't disturb the fit.
    filtered = lambda m: np.stack([bandpass(c, fs, 0.4, 5.0) for c in m.T], axis=1)  # noqa: E731
    fit = np.linalg.lstsq(filtered(basis), filtered(x.reshape(n, -1)), rcond=1e-3)[0]
    return x - (basis @ fit).reshape(x.shape)


def detrend(x: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Smoothness-priors detrending (Tarvainen et al. 2002): x minus its smooth trend."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 5:
        return x - x.mean()
    # The matrix I + lam^2 D2'D2 has only five diagonals; the upper three are stored here.
    bands = np.zeros((3, n))
    bands[0, 2:] = 1.0
    bands[1, 1:] = -4.0
    bands[1, [1, -1]] = -2.0
    bands[2] = 6.0
    bands[2, [0, -1]], bands[2, [1, -2]] = 1.0, 5.0
    bands *= lam ** 2
    bands[2] += 1.0
    return x - solveh_banded(bands, x)


@lru_cache(maxsize=16)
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
    """Plane-Orthogonal-to-Skin projection with overlap-add (Wang et al. 2017, Alg. 1).

    Every 1.6 s stretch is scaled to the same size before the stretches are added up, so a
    short disturbance (a light change, a quick movement) cannot drown the pulse around it."""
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
    size = p.std(axis=1, keepdims=True)
    p = np.divide(p, size, out=np.zeros_like(p), where=size > 1e-12)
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


def adaptive_mix(rgb: np.ndarray, background: np.ndarray | None = None, fs: float = FS,
                 win_s: float = 10.0, hop_s: float = 0.5, load: float = 0.1) -> np.ndarray:
    """Colour mix that is worked out from the recording itself, for every stretch of ``win_s`` seconds.

    A heartbeat changes red, green and blue by a known ratio (PBV_DIR). Of all mixes that keep this
    change at full size, the one with the least movement is used, so whatever else moves in the
    colours is reduced as far as possible. ``background`` is the colour of the wall behind the
    person: it shows the same camera corrections (exposure, white balance) and lamps but no blood,
    so its colours can be used to cancel them. ``load`` keeps the mix from fitting the noise."""
    x = np.log(np.maximum(np.asarray(rgb, dtype=float), 1.0))
    blood = PBV_DIR
    if background is not None:
        x = np.hstack([x, np.log(np.maximum(np.asarray(background, dtype=float), 1.0))])
        blood = np.concatenate([PBV_DIR, np.zeros(x.shape[1] - 3)])
    n = len(x)
    x = np.stack([bandpass(c, fs, FILTER_LO, SNR_BAND[1]) for c in x.T])
    size = x.std(axis=1)
    alive = size > 1e-9  # a channel that never changes, such as over-exposed red, says nothing
    if not np.any(blood[alive]):
        return np.zeros(n)
    x, blood = x[alive] / size[alive, None], blood[alive] / size[alive]

    l = min(int(win_s * fs), n)
    starts = np.append(np.arange(0, n - l, int(hop_s * fs)), n - l)
    seg = sliding_window_view(x, l, axis=1)[:, starts].transpose(1, 0, 2)  # (stretches, channels, l)
    win = signal.windows.hann(l, sym=False) + 1e-3
    cov = (seg * win) @ seg.transpose(0, 2, 1) / win.sum()
    k = len(blood)
    cov += (load * np.trace(cov, axis1=1, axis2=2) / k + 1e-12)[:, None, None] * np.eye(k)
    mix = np.linalg.solve(cov, np.broadcast_to(blood[:, None], (len(cov), k, 1)))
    y = (mix.transpose(0, 2, 1) @ seg)[:, 0]
    y /= np.sqrt((y ** 2) @ win / win.sum())[:, None] + 1e-12  # every stretch counts the same, as in pos()
    at = (starts[:, None] + np.arange(l)).ravel()
    return (np.bincount(at, weights=(y * win).ravel(), minlength=n)
            / np.bincount(at, weights=np.tile(win, len(starts)), minlength=n))


def joint_mix(traces: list[np.ndarray], background: np.ndarray | None = None, fs: float = FS,
              load: float = 0.1, width_hz: float = 0.4) -> np.ndarray:
    """One mix of all colours of the given face regions and the wall, with separate weights for every frequency.

    Like adaptive_mix, it keeps the colour change of blood and as little as possible of the rest. The
    slow wandering of a camera's white balance has other colours than its fine noise, so the best mix
    for a slow heart is not the best mix for a fast one. The weights come from the whole recording.
    The result is scaled so that the noise is equally strong at every rate."""
    colours = list(traces) + ([background] if background is not None else [])
    x = np.log(np.maximum(np.hstack([np.asarray(c, dtype=float) for c in colours]), 1.0))
    blood = np.concatenate([np.tile(PBV_DIR, len(traces)), np.zeros(x.shape[1] - 3 * len(traces))])
    n = len(x)
    x = np.stack([bandpass(c, fs, 0.5, 4.5) for c in x.T])
    size = x.std(axis=1)
    alive = size > 1e-9
    if not np.any(blood[alive]):
        return np.zeros(n)
    x, blood = x[alive] / size[alive, None], blood[alive] / size[alive]
    k = len(blood)

    freqs = np.fft.rfftfreq(n, 1 / fs)
    use = np.flatnonzero((freqs > 0.55) & (freqs < 4.2))
    s = np.fft.rfft(x * signal.windows.tukey(n, 0.1), axis=1)[:, use]
    pairs = np.einsum("af,bf->fab", s, s.conj()).real
    grid = np.arange(0.6, 4.21, 0.1)
    near = np.exp(-0.5 * ((grid[:, None] - freqs[use]) / width_hz) ** 2)
    cov = np.tensordot(near / near.sum(axis=1, keepdims=True), pairs, axes=(1, 0))
    cov += (load * np.trace(cov, axis1=1, axis2=2) / k + 1e-12)[:, None, None] * np.eye(k)
    mix = np.linalg.solve(cov, np.broadcast_to(blood[:, None], (len(grid), k, 1)))[:, :, 0]
    mix /= np.sqrt(mix @ blood)[:, None]
    weights = np.stack([np.interp(freqs, grid, w) for w in mix.T])
    return np.fft.irfft((weights * np.fft.rfft(x, axis=1)).sum(axis=0), n)


def joint_mixes(traces: list[np.ndarray], background: np.ndarray | None = None) -> list[np.ndarray]:
    """One joint mix for every pair of face regions. A region under hair or a cap has little noise but
    no pulse either. It would spoil one mix of all three, but there is always a pair without it."""
    groups = itertools.combinations(traces, 2) if len(traces) > 2 else [traces]
    return [joint_mix(list(group), background) for group in groups]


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


def cut_windows(signals: list[np.ndarray], starts: list[int], length: int) -> np.ndarray:
    """Cut the signals into windows -> (windows, signals, samples).

    Every piece is scaled to the same spread, so a region with motion, glare or shadow cannot drown
    the others - and a covered region that is quiet only because it has no pulse cannot take over,
    which plain inverse-variance weighting would allow."""
    x = np.array([[s[a:a + length] for s in signals] for a in starts], dtype=float).reshape(len(starts), len(signals), length)
    x -= x.mean(axis=2, keepdims=True)
    size = np.sqrt((x ** 2).mean(axis=2, keepdims=True))
    return np.divide(x, size, out=np.zeros_like(x), where=size > 1e-12)


def fuse(windows: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Average of the signals in every window, weighted by quality -> (windows, samples)."""
    return np.tensordot(windows, quality / (quality.sum() or 1.0), axes=(1, 0))


def region_quality(windows: np.ndarray, fused: np.ndarray, rates_hz: list[float | None]) -> np.ndarray:
    """Pulse strength over noise power for each signal at the tracked rate, over all windows (best = 1).

    Strength is the part of the signal that moves together with the fused signal within +-0.1 Hz
    of the rate; noise is its power away from the rate and its harmonic.
    """
    known = [i for i, f0 in enumerate(rates_hz) if f0 is not None]
    if not known:
        return np.ones(windows.shape[1])
    f0 = np.array([rates_hz[i] for i in known])[:, None]
    win = signal.windows.hann(windows.shape[2], sym=False)
    freqs = np.fft.rfftfreq(4096, 1 / FS)
    use = freqs <= SNR_BAND[1]
    freqs = freqs[use]
    near = np.abs(freqs - f0) <= 0.1
    away = (freqs >= SNR_BAND[0]) & (np.abs(freqs - f0) > 0.15) & (np.abs(freqs - 2 * f0) > 0.2)
    spec = np.fft.rfft(windows[known] * win, 4096)[:, :, use]
    ref = np.where(near, np.fft.rfft(fused[known] * win, 4096)[:, use], 0)
    ref /= np.maximum(np.sqrt((np.abs(ref) ** 2).sum(axis=1, keepdims=True)), 1e-12)
    strength = np.einsum("wf,wsf->s", ref.conj(), spec).real
    noise = np.einsum("wsf,wf->s", np.abs(spec) ** 2, away / away.sum(axis=1, keepdims=True))
    q = np.divide(np.clip(strength, 0, None), noise, out=np.zeros(len(noise)), where=noise > 0)
    return q / q.max() if q.max() > 0 else np.ones(len(q))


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
    step = (freqs[1] - freqs[0]) * 60 / TRACK_BPM_PER_STEP
    n, k = e.shape
    back = np.zeros((n, k), dtype=int)
    score = e[0].copy()
    rows = np.arange(k)
    for i in range(1, n):
        # A jump that costs more than the whole spread of the scores can never pay off, so it is left out.
        reach = min(k - 1, int(np.sqrt(2 * np.ptp(score)) / step) + 1)
        jump = np.arange(-reach, reach + 1)
        cand = sliding_window_view(np.pad(score, reach, constant_values=-np.inf), jump.size) - 0.5 * (jump * step) ** 2
        best = cand.argmax(axis=1)
        back[i] = rows + jump[best]
        score = cand[rows, best] + e[i]
    path = np.empty(n, dtype=int)
    path[-1] = int(score.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return freqs[path]


def _changing_rate_shares(windows: np.ndarray, band, harmonic: float = 0.0,
                          over_noise: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """How well each window fits a pulse whose rate rises or falls while it lasts.

    -> frequencies (Hz) and (windows, changes, frequencies): the share of the pulse-band power that a
    rate explains if it is f in the middle of the window and changes by CERTAIN_CHANGES bpm per second.
    A plain spectrum smears such a pulse over several rates; here the change is taken out first.
    ``over_noise``: power compared with the usual noise of the recording instead of the share."""
    n = windows.shape[1]
    x = (windows - windows.mean(axis=1, keepdims=True)) * signal.windows.hann(n, sym=False)
    t = (np.arange(n) - (n - 1) / 2) / FS
    freqs = np.arange(CERTAIN_NFFT) * FS / CERTAIN_NFFT
    at = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))
    ref = (freqs >= SNR_BAND[0]) & (freqs <= SNR_BAND[1])

    def power(change_bpm):
        return np.abs(np.fft.fft(x * np.exp(-1j * np.pi * change_bpm / 60 * t ** 2), CERTAIN_NFFT)) ** 2

    out = np.zeros((len(x), len(CERTAIN_CHANGES), at.size))
    if over_noise and len(x):
        level = np.full((len(x), 1), np.median(power(0.0)[:, ref]) / np.log(2))  # median -> mean power of noise
    for k, change in enumerate(CERTAIN_CHANGES):
        p = power(change)
        total = level if over_noise else p[:, ref].sum(axis=1, keepdims=True)
        found = p[:, at] + (harmonic * power(2 * change)[:, 2 * at] if harmonic else 0.0)
        out[:, k] = np.divide(found, total, out=np.zeros(found.shape), where=total > 0)
    return freqs[at], out


@lru_cache(maxsize=4)
def _rate_moves(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What can happen within one second, for ``n`` neighbouring rates: (changes, rate before, rate
    after), (change before, change after) and how common each change is."""
    step = 60 * FS / CERTAIN_NFFT
    away = step * (np.arange(n)[None, :] - np.arange(n)[:, None])
    rate = np.exp(-0.5 * ((away[None] - CERTAIN_CHANGES[:, None, None]) / CERTAIN_JITTER) ** 2)
    left = CERTAIN_DRIFT * np.sqrt(1 - CERTAIN_KEEP ** 2)
    change = np.exp(-0.5 * ((CERTAIN_CHANGES[None, :] - CERTAIN_KEEP * CERTAIN_CHANGES[:, None]) / left) ** 2)
    common = np.exp(-0.5 * (CERTAIN_CHANGES / CERTAIN_DRIFT) ** 2)
    return (rate / rate.sum(axis=2, keepdims=True), change / change.sum(axis=1, keepdims=True),
            common / common.sum())


def rate_probability(evidence: np.ndarray) -> np.ndarray:
    """Probability of every rate in every window, given the whole recording (forward-backward algorithm).

    ``evidence``: (windows, changes, frequencies) for windows of 10 s that start one second apart. The
    rate rises and falls like a heart rate does. The evidence adds up over time: a weak pulse becomes
    clear in a longer recording, while noise, which points to a different rate every few seconds,
    does not. -> (windows, frequencies), every row adds up to 1."""
    move, change, common = _rate_moves(evidence.shape[2])
    n = len(evidence)
    weight = np.ones(n)
    weight[0] += CERTAIN_EDGE
    weight[-1] += CERTAIN_EDGE
    e = evidence * weight[:, None, None]
    # No single window rules a rate out completely, otherwise two that contradict each other leave nothing.
    like = np.exp(np.maximum(e - e.max(axis=(1, 2), keepdims=True), -300.0))
    before, after = np.empty_like(like), np.ones_like(like)
    before[0] = like[0] * common[:, None]
    before[0] /= before[0].sum()
    for i in range(1, n):
        before[i] = change.T @ (before[i - 1][:, None] @ move)[:, 0] * like[i]
        before[i] /= before[i].sum()
    for i in range(n - 2, -1, -1):
        after[i] = (move @ (change @ (after[i + 1] * like[i + 1]))[:, :, None])[:, :, 0]
        after[i] /= after[i].max()
    p = (before * after).sum(axis=1)
    total = p.sum(axis=1, keepdims=True)
    # Before and after a disturbance everything can point to different rates. Then no rate is clear.
    return np.divide(p, total, out=np.full(p.shape, 1 / p.shape[1]), where=total > 0)


def _probability_near(p: np.ndarray, freqs: np.ndarray, rates_hz: list[float | None]) -> np.ndarray:
    return np.array([row[np.abs(freqs - f) * 60 <= CERTAIN_BPM].sum() if f else 0.0 for row, f in zip(p, rates_hz)])


def rate_certainty(windows: np.ndarray, rates_hz: list[float | None], band=HR_BAND,
                   harmonic: float = 0.0) -> np.ndarray:
    """How clearly the tracked rate stands out from every other possible rate, per window (0 to 1).

    The result is the probability that the rate is within CERTAIN_BPM of the reported one. It is a
    measure of clarity, not a promise that the rhythm comes from a heart."""
    if not any(rates_hz):
        return np.zeros(len(rates_hz))
    freqs, shares = _changing_rate_shares(windows, band, harmonic)
    return _probability_near(rate_probability(CERTAIN_GAIN * shares), freqs, rates_hz)


def rates_from_both(fused: np.ndarray, joint: np.ndarray, rates_hz: list[float | None],
                    band=HR_BAND) -> tuple[list[float | None], np.ndarray]:
    """Rate (Hz) and certainty per window from the fused signals and the joint mixes together.

    ``fused``: (windows, samples), ``joint``: (mixes, windows, samples).
    ``rates_hz`` is the rate followed in the fused signals alone. It stays None where there is no signal."""
    if not any(rates_hz):
        return rates_hz, np.zeros(len(rates_hz))
    freqs, shares = _changing_rate_shares(fused, band)
    power = np.mean([_changing_rate_shares(mix, band, over_noise=True)[1] for mix in joint], axis=0)
    p = rate_probability(CERTAIN_GAIN * SHARE_PART * shares + MIX_GAIN * power)
    # Highest point of the probability, then its centre of gravity within 4 bpm: finer than one step.
    top = freqs[uniform_filter1d(p, 5, axis=1, mode="constant").argmax(axis=1)]
    near = p * (np.abs(freqs - top[:, None]) * 60 <= 4.0)
    centre = (near * freqs).sum(axis=1) / near.sum(axis=1)
    rates = [float(c) if f else None for c, f in zip(centre, rates_hz)]
    return rates, _probability_near(p, freqs, rates)


def nearest_peak(spec: Spectrum, f_hz: float, band=HR_BAND, reach_hz: float = 0.1) -> float:
    """Exact position of the spectral peak next to a tracked frequency."""
    idx = np.flatnonzero((np.abs(spec.freqs - f_hz) <= reach_hz)
                         & (spec.freqs >= band[0]) & (spec.freqs <= band[1]))
    if idx.size == 0 or spec.psd[idx].max() <= 0:
        return float(f_hz)
    i = idx[np.argmax(spec.psd[idx])]
    return float(f_hz) if i in (idx[0], idx[-1]) else _parabolic_peak(spec.freqs, spec.psd, i)


def _track(windows: np.ndarray, band, harmonic: float = 0.0) -> list[float | None]:
    """Tracked rate (Hz) for every row of ``windows``, None where there is no signal at all."""
    if not len(windows):
        return []
    n = windows.shape[1]
    x = (windows - windows.mean(axis=1, keepdims=True)) * signal.windows.hann(n, sym=False)
    f = np.fft.rfftfreq(4096, 1 / FS)
    specs = [Spectrum(f, p) for p in np.abs(np.fft.rfft(x, 4096)) ** 2]
    m = (f >= band[0]) & (f <= band[1])
    shares = np.array([power_share(sp, band) for sp in specs])
    score = shares
    if harmonic:
        twice = np.array([sp.psd[2 * np.flatnonzero(m)] for sp in specs])
        total = np.array([sp.psd[(f >= SNR_BAND[0]) & (f <= SNR_BAND[1])].sum() for sp in specs])[:, None]
        score = shares + harmonic * np.divide(twice, total, out=np.zeros_like(twice), where=total > 0)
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
    certain: float = 0.0


def grade(snr: float, *, face_present: float | None = None, motion: float | None = None,
          luma: float | None = None, clip: float | None = None, agree: float | None = None,
          peak_diff: float | None = None, finger_ok: bool | None = None,
          template: float | None = None, certain: float | None = None) -> tuple[str, list[str]]:
    """Map the individual quality checks onto Good / Fair / Poor with actionable reasons.

    With ``certain`` (rate_certainty) a window is judged by how clear the rate is there. A weak
    signal or a deviating cross-check then only lowers the grade."""
    th = THRESHOLDS
    poor: list[str] = []
    fair: list[str] = []
    unclear = poor if certain is None else fair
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
    if certain is not None and certain < th["certain_min"]:
        poor.append("The rate is not clear enough here")
    if snr < th["snr_fair_db"]:
        unclear.append("Pulse signal is weak (low SNR)")
    elif snr < th["snr_good_db"]:
        fair.append("Pulse signal is moderate")
    if agree is not None:
        if agree > th["agree_fair_bpm"]:
            unclear.append("The two colour methods disagree")
        elif agree > th["agree_good_bpm"]:
            fair.append("The two colour methods differ slightly")
    if peak_diff is not None and peak_diff > th["peak_vs_fft_bpm"]:
        fair.append("Beat-count and spectrum estimates differ")
    if template is not None:
        if template < th["template_fair"]:
            unclear.append("Beat shape is inconsistent")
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


def trimmed_mean(v, share: float = 0.1) -> float:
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
    return {"hr_bpm": round(trimmed_mean(hrs), 1),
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


def _fuse_and_track(windows: np.ndarray, band) -> tuple[np.ndarray, list[float | None], np.ndarray]:
    """Fused window signals, tracked rates (Hz) and the weight of every signal (sum 1)."""
    quality = np.ones(windows.shape[1])
    fused = fuse(windows, quality)
    rates = _track(fused, band)
    if len(quality) > 1:
        quality = region_quality(windows, fused, rates)
        fused = fuse(windows, quality)
        rates = _track(fused, band)
    return fused, rates, quality / quality.sum()


WINDOW_S = 10.0  # length of the windows that each give one rate


def analyze_face(t_ms, rgb, *, regions=None, background=None, face_present=None, motion=None,
                 luma=None, clip=None, lamp: list[tuple[slice, float]] = (), mains_hz: int | None = None,
                 window_s: float = WINDOW_S, band=HR_BAND) -> dict:
    """Full-session analysis of face ROI colour traces.

    With ``regions`` (forehead, left_cheek, right_cheek) the pulse is extracted from each region
    separately and combined by quality; without them the overall trace is used. Two methods read
    every region, POS and the adaptive colour mix, which also uses the colour of the wall behind
    the person (``background``) if there is one. They are combined by quality as well. Mixes of two
    regions together are a second opinion on the rate and on how clear it is. ``lamp``: rhythms to
    take out before that, as [(samples, Hz), ...] from ``suspected_lamp``. ``mains_hz``: 50 or 60, if known."""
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
    wall = resample_uniform(t_ms, background)[1] if background is not None and len(background) == len(t_ms) else None
    flicker = []
    for fps, part in speed_sections(t_ms):
        for line in find_flicker(fps, [v[part] for v in traces.values()], None if wall is None else wall[part],
                                 mains_hz=mains_hz):
            flicker.append({**line, "part": part})
    starts, length = _window_starts(tu.size, window_s, 1.0)

    def remove(line: dict):
        line["removed"] = True
        for v in [c, *traces.values()] + ([] if wall is None else [wall]):
            v[line["part"]] = remove_rhythm(v[line["part"]], line["hz"])

    for line in flicker:
        for part, hz in lamp:
            if part == line["part"] and abs(hz - line["expected"]) <= FLICKER_SEARCH_HZ:
                line["hz"] = hz
        if line["strength"] >= FLICKER_REMOVE or any(part == line["part"] and hz == line["hz"] for part, hz in lamp):
            remove(line)
    methods = [pos(v) for v in traces.values()] + [adaptive_mix(v, wall) for v in traces.values()]
    pieces = cut_windows([pulse_filter(x, SNR_BAND) for x in methods], starts, length)
    fused, rates, weights = _fuse_and_track(pieces, band)
    mixes = joint_mixes(list(traces.values()), wall)
    joint = np.array([[mix[s:s + length] for s in starts] for mix in mixes])
    rates, certain = rates_from_both(fused, joint, rates, band)
    _, rates_chrom, _ = _fuse_and_track(
        cut_windows([pulse_filter(chrom(v), SNR_BAND) for v in traces.values()], starts, length), band)
    sg = pulse_filter(green(c), SNR_BAND)

    windows: list[WindowResult] = []
    for s, x, f0, fc, sure in zip(starts, fused, rates, rates_chrom, certain):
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
            certain=sure,
        )
        windows.append(WindowResult(t_end, round(hr, 1), round(fc * 60, 1) if fc else None,
                                    round(fg * 60, 1) if fg else None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons, round(float(sure), 3)))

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
    summary["certainty"] = _mean_certainty(certain)
    summary["method"] = "POS (Wang et al. 2017) + adaptive colour mix"
    by_region = weights.reshape(2, -1)  # row 0: POS, row 1: adaptive mix
    if len(traces) > 1:
        summary["region_weights"] = {k: round(float(w), 2) for k, w in zip(traces, by_region.sum(axis=0))}
    agree = [abs(w.hr - w.hr_chrom) for w in windows if w.hr and w.hr_chrom]
    summary["pos_chrom_median_diff"] = round(float(np.median(agree)), 1) if agree else None
    summary["top_issues"] = _top_issues(windows)
    wave = bandpass(full, FS, FILTER_LO, band[1])
    k = len(traces)
    return {"mode": "face", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu[:n], wave),
            "spectrum": _spectrum_payload(spec_all),
            "_signal": wave, "_steady": steady_rate(wave, rates, starts, length),
            "_rgb": c, "_hr": _median_bpm(rates),
            "_fused": fused, "_fused_pos": fuse(pieces[:, :k], weights[:k]), "_rates": rates,
            "_starts": starts, "_length": length, "_flicker": flicker, "_mixes": mixes,
            "_region_hr": {name: _median_bpm(_track(fuse(pieces[:, i::k], weights[i::k]), band))
                           for i, name in enumerate(traces)} if k > 1 else {}}


def suspected_lamp(analysis: dict) -> list[tuple[slice, float]]:
    """Rhythms that could be the faint flicker of a lamp: the rate stays where a lamp would show up."""
    out = []
    for line in analysis["_flicker"]:
        middle = [s + analysis["_length"] / 2 for s in analysis["_starts"]]
        inside = [f for m, f in zip(middle, analysis["_rates"]) if f and line["part"].start <= m < line["part"].stop]
        same = [f for f in inside if abs(f - line["expected"]) <= FLICKER_NEAR_HZ]
        if not line["removed"] and len(same) >= max(3, len(inside) / 3):
            out.append((line["part"], float(np.median(same))))
    return out


def _mean_certainty(certain: np.ndarray) -> float:
    return round(float(np.mean(certain)), 3) if len(certain) else 0.0


def _top_issues(windows: list[WindowResult]) -> list[str]:
    reasons = {r for w in windows for r in w.reasons}
    return sorted(reasons, key=lambda r: (-sum(r in w.reasons for w in windows), r))[:4]


def _median_bpm(rates: list[float | None]) -> float | None:
    hz = [f for f in rates if f is not None]
    return float(np.median(hz)) * 60 if hz else None


def analyze_finger(t_ms, rgb, *, sat=None, window_s: float = WINDOW_S, band=FINGER_BAND) -> dict:
    """Contact PPG from the rear camera with the flash on: inverted red-channel mean."""
    tu, c = resample_uniform(t_ms, rgb)
    sat_u = resample_uniform(t_ms, np.asarray(sat, dtype=float))[1] if sat is not None and len(sat) == len(t_ms) else None
    duration = tu[-1] - tu[0]
    if duration < 8:
        raise ValueError("recording too short: need at least 8 seconds")
    th = THRESHOLDS
    sig_all = pulse_filter(-c[:, 0], band)
    starts, length = _window_starts(tu.size, window_s, 1.0)
    # A fingertip pulse has a strong second harmonic, so a rate also gets credit for power at
    # twice its frequency; otherwise slow pulses could be reported at double their rate.
    segs = np.array([sig_all[s:s + length] for s in starts])
    rates = _track(segs, band, harmonic=0.5)
    certain = rate_certainty(segs, rates, band, harmonic=0.5)
    windows: list[WindowResult] = []
    for s, x, f0, sure in zip(starts, segs, rates, certain):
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
                               clip=_window_stat(sat_u, tu, t0, t1, np.mean), certain=sure)
        windows.append(WindowResult(t_end, round(hr, 1), None, None,
                                    round(hr_peaks, 1) if hr_peaks else None,
                                    round(snr, 2), level, reasons, round(float(sure), 3)))
    tail = slice(max(0, tu.size - int(30 * FS)), tu.size)
    spec_all = welch_psd(sig_all[tail])
    f_all = peak_frequency(spec_all, band)
    summary = _summarize(windows)
    summary["hr_spectrum_last30s"] = round(f_all * 60, 1) if f_all else None
    summary["snr_db_last30s"] = round(snr_db(spec_all, f_all, (band[0], 4.0)), 2) if f_all else None
    summary["duration_s"] = round(float(duration), 1)
    summary["certainty"] = _mean_certainty(certain)
    summary["method"] = "Contact PPG (inverted red channel, rear camera + flash)"
    summary["pos_chrom_median_diff"] = None
    summary["top_issues"] = _top_issues(windows)
    return {"mode": "finger", "summary": summary,
            "windows": [w.__dict__ for w in windows],
            "waveform": _downsample(tu, sig_all),
            "spectrum": _spectrum_payload(spec_all),
            "_signal": sig_all, "_steady": steady_rate(sig_all, rates, starts, length),
            "_rgb": c, "_hr": _median_bpm(rates)}
