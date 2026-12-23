"""Simulated camera recordings of a face with a known heart rate.

Follows the skin reflection model of Wang et al. 2017: light x (gloss + skin + pulse) + noise,
separately for the forehead and both cheeks. Noise, movement, talking, screen light, shadows and
frame timing are random but come from the seed, so two program versions can be compared on exactly
the same recordings. The noise level was set so that the original engine made about the same error
that published POS benchmarks report on real videos (roughly 4 to 5 bpm).

These are NOT recordings of people. They show whether the software got better or worse. They
cannot tell how accurate it is on real faces.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

PBV = np.array([0.33, 0.77, 0.53]) / 0.77  # colour direction of blood in skin, green = 1
REGIONS = ("forehead", "left_cheek", "right_cheek")
AREA = np.array([0.42, 0.29, 0.29])  # share of the pixels in each region
FS = 60.0  # internal time grid, Hz

# amp: pulse size, white/ar: camera noise, the rest: how strong each disturbance is.
CONDITIONS = {
    "still_bright": dict(amp=0.0036, white=0.0014, ar=0.0019),
    "still_dim": dict(amp=0.0030, white=0.0026, ar=0.0027),
    "darker_skin": dict(amp=0.0017, white=0.0016, ar=0.0016),
    "one_region_bad": dict(amp=0.0034, white=0.0014, ar=0.0018, bad_region=True),
    "talking": dict(amp=0.0034, white=0.0014, ar=0.0018, talk=3.2),
    "small_moves": dict(amp=0.0034, white=0.0014, ar=0.0018, move=2.6),
    "screen_light": dict(amp=0.0034, white=0.0015, ar=0.0018, screen=1.7),
    "slow_camera": dict(amp=0.0032, white=0.0018, ar=0.0023, slow=True),
}


def _band_noise(rng, n, lo, hi):
    x = signal.sosfilt(signal.butter(2, [lo, hi], btype="bandpass", fs=FS, output="sos"), rng.normal(size=n + 600))[600:]
    return x / (x.std() + 1e-12)


def _slow_noise(rng, n, hi):
    x = signal.sosfilt(signal.butter(2, hi, btype="lowpass", fs=FS, output="sos"), rng.normal(size=n + 1800))[1800:]
    return x / (x.std() + 1e-12)


def _correlated(rng, dt, tau, shape):
    rho = np.exp(-dt / tau)
    return signal.lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], rng.normal(size=shape), axis=0)


def _sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -60, 60)))


def _seed_of(name: str) -> int:
    h = 7
    for ch in name:
        h = (h * 31 + ord(ch)) % 2 ** 31
    return h


def session(condition: str, seed: int, *, duration_s: float = 30.0, hr: float | None = None,
            pulse: bool = True, rate_curve: np.ndarray | None = None) -> tuple[dict, dict]:
    """One recording -> (trace for evidence.analyze, truth).

    ``hr``: average rate, random if None. ``rate_curve``: rate over time on the 60 Hz grid.
    ``pulse=False`` gives the same scene without any heartbeat.
    """
    p = dict(talk=0.0, move=0.0, bad_region=False, screen=0.0, slow=False) | CONDITIONS[condition]
    rng = np.random.default_rng([_seed_of(condition), seed])
    dur = float(duration_s)
    n = int((dur + 2) * FS)
    t = np.arange(n) / FS

    # Heart: mean rate, slow drift, breathing-related variation, beat shape with harmonics.
    if hr is None:
        hr = rng.uniform(50, 105) if rng.random() < 0.8 else rng.uniform(105, 145)
    breath = rng.uniform(0.18, 0.33)
    swing = rng.uniform(0.8, 4.0) * np.clip(1.4 - (hr - 60) / 100, 0.3, 1.4)
    drift = (rng.uniform(-4, 4) * (t / dur - 0.5)
             + rng.uniform(0.5, 2.0) * np.sin(2 * np.pi * rng.uniform(0.02, 0.06) * t + rng.uniform(0, 6.28)))
    rate = hr + drift + swing * np.sin(2 * np.pi * breath * t + rng.uniform(0, 6.28))
    if rate_curve is not None:
        rate = rate_curve[:n] + (rate - hr)
    phase = 2 * np.pi * np.cumsum(rate / 60) / FS + rng.uniform(0, 6.28)
    a2, a3 = rng.uniform(0.15, 0.5), rng.uniform(0, 0.15)
    th2, th3 = rng.uniform(0, 6.28, 2)
    depth = 1 + 0.12 * np.sin(2 * np.pi * breath * t + rng.uniform(0, 6.28))

    def beat(delay):
        q = np.interp(t - delay, t, phase)
        return depth * (np.sin(q) + a2 * np.sin(2 * q + th2) + a3 * np.sin(3 * q + th3))

    amp = p["amp"] * np.exp(rng.normal(0, 0.35)) if pulse else 0.0

    # Skin and light, with slow changes of exposure and white balance.
    skin = np.array([112.0, 76.0, 60.0]) if condition == "darker_skin" else np.array([182.0, 132.0, 108.0])
    skin = skin * rng.uniform(0.85, 1.1)
    if condition == "still_dim":
        skin = skin * 0.55
    light = 1 + rng.normal(0, 0.04, 3)
    exposure = 1 + 0.010 * _slow_noise(rng, n, 0.08) + 0.0012 * _slow_noise(rng, n, 0.5)
    balance = 1 + 0.0025 * np.stack([_slow_noise(rng, n, 0.06) for _ in range(3)], 1)

    # Head movement: always a little sway, plus nods and posture shifts when moving.
    move = np.stack([0.35 * _slow_noise(rng, n, 0.35) + 0.05 * _band_noise(rng, n, 0.6, 2.0) for _ in range(3)], 1)
    motion_metric = 0.006
    if p["move"]:
        for k in range(3):
            move[:, k] += p["move"] * _slow_noise(rng, n, 0.7)
        for _ in range(rng.integers(2, 6)):
            c, f, a, k = rng.uniform(1, dur - 1), rng.uniform(0.5, 1.6), rng.uniform(1.5, 4), rng.integers(3)
            move[:, k] += p["move"] * a * np.exp(-((t - c) / 0.9) ** 2) * np.sin(2 * np.pi * f * (t - c))
        for _ in range(rng.integers(0, 3)):
            c, a, k = rng.uniform(2, dur - 2), rng.uniform(-5, 5), rng.integers(3)
            move[:, k] += p["move"] * a * _sigmoid((t - c) / 0.15)
        motion_metric = 0.022
    talk = np.zeros(n)
    if p["talk"]:
        speaking, t0 = np.zeros(n), rng.uniform(0, 3)
        while t0 < dur:
            length = rng.uniform(1.5, 5)
            speaking[(t >= t0) & (t < t0 + length)] = 1
            t0 += length + rng.uniform(0.4, 2.5)
        speaking = np.convolve(speaking, np.ones(12) / 12, mode="same")
        talk = p["talk"] * speaking * (0.8 * _band_noise(rng, n, 0.8, 4.5) + 0.5 * _slow_noise(rng, n, 0.8))
        motion_metric = 0.016
    screen = np.zeros((n, 3))
    if p["screen"]:
        t0, now = rng.uniform(0.5, 2), np.zeros(3)
        while t0 < dur + 2:  # the picture on the screen changes and tints the face
            new = p["screen"] * (rng.normal(0, 0.0085, 1) * np.ones(3) + rng.normal(0, 0.0045, 3))
            screen += (new - now) * _sigmoid((t - t0) / 0.04)[:, None]
            now = new
            t0 += rng.exponential(1.8) + 0.3
    bad = rng.integers(3) if (p["bad_region"] or rng.random() < 0.15) else None

    # Camera timing: jitter, dropped frames, sometimes a slow camera.
    fps, jitter, lost = (30.0 if rng.random() < 0.8 else rng.uniform(24, 30)), 0.003, 0.02
    if p["slow"]:
        fps, jitter, lost = rng.uniform(16, 22), 0.008, 0.05
    nf = int(dur * fps)
    tf = np.cumsum(np.full(nf, 1 / fps) + rng.normal(0, jitter, nf).clip(-0.4 / fps, 0.4 / fps))
    tf = tf - tf[0]
    tf = tf[(rng.random(nf) > lost) & (tf < dur)]

    frames = {}
    delays = [0.0, rng.uniform(0.0, 0.025), rng.uniform(0.0, 0.025)]
    for i, name in enumerate(REGIONS):
        strength, white, corr = rng.uniform(0.7, 1.25), p["white"], p["ar"]
        shade_gain, gloss_gain = rng.normal(0, 0.0018, 3), rng.normal(0, 0.030, 3)
        gloss0 = rng.uniform(0.04, 0.14)
        mouth = 0.0 if not p["talk"] else (0.35 if i == 0 else 1.0)
        if i == bad:
            strength *= rng.uniform(0.0, 0.35)
            white *= 2.0
            corr *= rng.uniform(3, 6)
            gloss_gain *= 2.0
            shade_gain *= 2.0
        shade = move @ shade_gain + mouth * talk * rng.normal(0, 0.006)
        gloss = move @ gloss_gain + mouth * talk * rng.normal(0, 0.05)
        diffuse = (skin * rng.uniform(0.92, 1.06) * (1 + shade)[:, None]
                   * (1 + amp * strength * beat(delays[i])[:, None] * PBV))
        specular = gloss0 * (skin @ [0.299, 0.587, 0.114]) * light * (1 + gloss)[:, None]
        colour = exposure[:, None] * balance * (diffuse * (1 - gloss0) + specular) * (1 + screen * rng.uniform(0.7, 1.2))
        seen = np.stack([np.interp(tf, t, colour[:, c]) for c in range(3)], 1)
        noise = (white * np.sqrt(0.33 / AREA[i]) * rng.normal(size=seen.shape)
                 + corr * (0.55 * _correlated(rng, 1 / fps, 0.35, (len(tf), 1)) + 0.85 * _correlated(rng, 1 / fps, 0.25, seen.shape)))
        frames[name] = seen * (1 + noise)

    rgb = sum(w * frames[k] for w, k in zip(AREA, REGIONS))
    k = len(tf)
    trace = {"mode": "face", "t": np.round(tf * 1000, 2).tolist(), "rgb": np.round(rgb, 3).tolist(),
             "regions": {name: np.round(v, 3).tolist() for name, v in frames.items()},
             "face_present": [1] * k,
             "motion": np.round(np.abs(rng.normal(motion_metric, 0.003, k)), 4).tolist(),
             "luma": np.round(rgb @ [0.299, 0.587, 0.114], 2).tolist(), "clip": [0.0] * k}
    return trace, {"hr": float(rate[t <= dur].mean()), "hr_end": float(rate[(t > dur - 10) & (t <= dur)].mean())}


def cover_region(trace: dict, seed: int) -> dict:
    """Replace one region by something dark without a pulse, such as hair or a cap."""
    rng = np.random.default_rng(seed)
    i = int(rng.integers(3))
    old = np.array(trace["regions"][REGIONS[i]])
    n = len(old)
    new = np.array([60.0, 52.0, 48.0]) * (1 + 0.004 * np.sin(np.arange(n) / 200)[:, None] + rng.normal(0, 0.0006, (n, 3)))
    trace["regions"][REGIONS[i]] = np.round(new, 3).tolist()
    trace["rgb"] = np.round(np.array(trace["rgb"]) + AREA[i] * (new - old), 3).tolist()
    return trace


def falling_rate(seed: int, duration_s: float) -> np.ndarray:
    """Rate settling after exercise, for example from 135 down to 95 bpm."""
    rng = np.random.default_rng(seed)
    rng.uniform()
    t = np.arange(int((duration_s + 2) * FS)) / FS
    rest = rng.uniform(80, 100)
    return rest + (rng.uniform(120, 150) - rest) * np.exp(-t / rng.uniform(18, 35))
