"""Simulated camera recordings of a face with a known heart rate.

Follows the skin reflection model of Wang et al. 2017: light x (gloss + skin + pulse) + noise,
separately for the forehead and both cheeks. Noise, movement, talking, screen light, shadows and
frame timing are random but come from the seed, so two program versions can be compared on exactly
the same recordings. The colour noise was set after recordings from one real laptop camera. The heart
rate rises and falls by a few bpm, as it does in people at rest (Nunan et al. 2010).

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
BRIGHTNESS = 0.0054  # brightness noise inside the pulse band (exposure control, tiny head movements)
EYE = 0.044  # one unit of head movement in outer eye distances (about 4 mm)
# Colour noise, set after recordings from a real laptop camera, in 8 bit levels: a constant floor (per
# root Hz) and the slow wandering of the white balance (level times Hz per root Hz). Blue suffers most.
CHROMA, WANDER = 0.10, 0.14
TO_RGB = np.array([[0.0, -0.344, 1.772], [1.402, -0.714, 0.0]])  # what noise in Cb and Cr does to R, G, B
# Natural changes of a resting heart rate in bpm: slower than 0.04 Hz, and around 0.1 Hz.
SLOW, WAVES = 2.4, 1.6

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
            pulse: bool = True, rate_curve: np.ndarray | None = None, rhythm: str | None = None,
            fps: float | None = None) -> tuple[dict, dict]:
    """One recording -> (trace for evidence.analyze, truth).

    ``hr``: average rate, random if None. ``rate_curve``: rate over time on the 60 Hz grid.
    ``pulse=False`` gives the same scene without any heartbeat. ``rhythm`` adds a second rhythm that
    is not the heart: "light" (a pulsing coloured lamp or screen) or "nod" (moving to music).
    ``fps``: frame rate of the camera, as chosen by the condition if None.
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
    natural = np.random.default_rng([_seed_of(condition) + 111, seed])
    calm = np.clip(1.25 - (hr - 60) / 120, 0.4, 1.25)  # a fast heart beats more evenly
    drift = drift + calm * (SLOW * np.exp(natural.normal(0, 0.5)) * _band_noise(natural, n, 0.008, 0.04)
                            + WAVES * np.exp(natural.normal(0, 0.4)) * _band_noise(natural, n, 0.07, 0.13))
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

    # A rhythm that is not the heart, at least 12 bpm away from it.
    extra = np.random.default_rng([_seed_of(condition) + 55, seed])
    lamp, truth = np.zeros((n, 3)), {}
    if rhythm:
        other = extra.uniform(50, 130)
        while abs(other - hr) < 12:
            other = extra.uniform(50, 130)
        q = 2 * np.pi * other / 60 * t + extra.uniform(0, 6.28)
        wave = np.sin(q) + extra.uniform(0, 0.4) * np.sin(2 * q + extra.uniform(0, 6.28))
        truth["false_rate"] = float(other)
        if rhythm == "light":
            lamp = extra.uniform(0.004, 0.02) * wave[:, None] * (1 + extra.normal(0, 0.4, 3))
        else:
            move = move + extra.uniform(1.5, 6.0) * wave[:, None] * np.eye(3)[extra.integers(2)]

    # Camera timing: jitter, dropped frames, sometimes a slow camera.
    wanted = fps
    fps, jitter, lost = (30.0 if rng.random() < 0.8 else rng.uniform(24, 30)), 0.003, 0.02
    if p["slow"]:
        fps, jitter, lost = rng.uniform(16, 22), 0.008, 0.05
    fps = wanted or fps
    nf = int(dur * fps)
    tf = np.cumsum(np.full(nf, 1 / fps) + rng.normal(0, jitter, nf).clip(-0.4 / fps, 0.4 / fps))
    tf = tf - tf[0]
    tf = tf[(rng.random(nf) > lost) & (tf < dur)]

    # Brightness noise in the pulse band: partly shared (exposure control), partly different per region.
    bright = np.random.default_rng([_seed_of(condition) + 77, seed])
    shared = 0.85 * _band_noise(bright, n, 0.25, 3.5)
    level = BRIGHTNESS * np.exp(bright.normal(0, 0.3))
    tint = np.random.default_rng([_seed_of(condition) + 133, seed])
    floor, wander = CHROMA * np.exp(tint.normal(0, 0.5)), WANDER * np.exp(tint.normal(0, 0.6))
    same_light, same_tint = tint.uniform(0, 1), tint.uniform(0, 0.8)  # how much of it the wall shows as well

    def balance_noise():
        x = tint.normal(size=(n + 1800, 2)) * 2 * np.pi * wander / np.sqrt(2 * FS)
        return signal.lfilter([1], [1, -np.exp(-2 * np.pi * 0.03 / FS)], x, axis=0)[1800:]

    common = balance_noise()

    def colour_noise(area, green):
        slow = np.sqrt(same_tint) * common + np.sqrt(1 - same_tint) * balance_noise()
        slow = np.stack([np.interp(tf, t, slow[:, c]) for c in range(2)], 1)
        grain = floor * np.sqrt(len(tf) / dur / 2 * 0.33 / area) * tint.normal(size=slow.shape)
        return np.sqrt(green / 132) * (slow + grain) @ TO_RGB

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
        own = np.random.default_rng([_seed_of(condition) + 99, seed, i])
        flicker = shared + 0.55 * _band_noise(own, n, 0.25, 3.5)
        colour = colour * (1 + level * flicker[:, None] * (1 + own.normal(0, 0.07, 3))) * (1 + lamp * own.uniform(0.7, 1.2))
        seen = np.stack([np.interp(tf, t, colour[:, c]) for c in range(3)], 1)
        noise = (white * np.sqrt(0.33 / AREA[i]) * rng.normal(size=seen.shape)
                 + corr * (0.55 * _correlated(rng, 1 / fps, 0.35, (len(tf), 1)) + 0.85 * _correlated(rng, 1 / fps, 0.25, seen.shape)))
        frames[name] = seen * (1 + noise) + colour_noise(AREA[i], skin[1])

    # The wall behind the person sees the light but not the heartbeat; the tracker sees the head move.
    wall = (np.array([120.0, 116.0, 108.0]) * extra.uniform(0.4, 1.5) * exposure[:, None] * balance
            * (1 + 0.5 * level * (np.sqrt(same_light) * shared + np.sqrt(1 - same_light) * 0.85 * _band_noise(tint, n, 0.25, 3.5)))[:, None]
            * (1 + screen * extra.uniform(0.1, 0.7)) * (1 + lamp * extra.uniform(0.3, 1.0)))
    wall = np.stack([np.interp(tf, t, wall[:, c]) for c in range(3)], 1) * (1 + 0.0004 * extra.normal(size=(len(tf), 3)))
    wall = wall + colour_noise(3.0, wall[:, 1].mean())
    recoil = extra.uniform(0.0005, 0.004) * beat(0.0) if pulse else np.zeros(n)  # every beat moves the head a little
    head = np.stack([np.interp(tf, t, EYE * move[:, 0]), np.interp(tf, t, EYE * move[:, 1] + recoil)], 1)
    head = head - head[0] + 0.004 * extra.normal(size=head.shape)

    rgb = sum(w * frames[k] for w, k in zip(AREA, REGIONS))
    k = len(tf)
    trace = {"mode": "face", "t": np.round(tf * 1000, 2).tolist(), "rgb": np.round(rgb, 3).tolist(),
             "regions": {name: np.round(v, 3).tolist() for name, v in frames.items()},
             "face_present": [1] * k,
             "motion": np.round(np.abs(rng.normal(motion_metric, 0.003, k)), 4).tolist(),
             "luma": np.round(rgb @ [0.299, 0.587, 0.114], 2).tolist(), "clip": [0.0] * k,
             "background": np.round(wall, 3).tolist(), "head": np.round(head, 4).tolist()}
    truth["rate"] = [round(float(rate[(t >= s) & (t < s + 1)].mean()), 2) for s in range(int(dur))]  # second by second
    return trace, truth | {"hr": float(rate[t <= dur].mean()), "hr_end": float(rate[(t > dur - 10) & (t <= dur)].mean())}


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


def first_seconds(trace: dict, seconds: float) -> dict:
    """The start of a recording, as the app sees it when it looks for a clear rate early."""
    n = int(np.searchsorted(trace["t"], trace["t"][0] + 1000 * seconds, side="right"))
    return {k: ({r: v[:n] for r, v in x.items()} if isinstance(x, dict) else x[:n] if isinstance(x, list) else x)
            for k, x in trace.items()}


def falling_rate(seed: int, duration_s: float) -> np.ndarray:
    """Rate settling after exercise, for example from 135 down to 95 bpm."""
    rng = np.random.default_rng(seed)
    rng.uniform()
    t = np.arange(int((duration_s + 2) * FS)) / FS
    rest = rng.uniform(80, 100)
    return rest + (rng.uniform(120, 150) - rest) * np.exp(-t / rng.uniform(18, 35))
