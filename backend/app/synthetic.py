"""Synthetic ROI colour traces for tests and the clearly labelled offline demo sample.

The pulse is injected along the blood-volume-pulse colour direction reported for skin
(de Haan & van Leest 2014, normalised PBV ~ [0.33, 0.77, 0.53]) on top of illumination
drift, intensity "motion" noise, sensor noise and irregular frame timestamps.
These traces are NOT physiological recordings.
"""
from __future__ import annotations

import numpy as np

PBV = np.array([0.33, 0.77, 0.53])


def pulse_wave(t: np.ndarray, hr_bpm: float, hrv_bpm: float = 2.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Slowly varying instantaneous HR -> integrate phase.
    drift = hrv_bpm * np.sin(2 * np.pi * 0.1 * t + rng.uniform(0, 2 * np.pi))
    inst_hz = (hr_bpm + drift) / 60.0
    phase = 2 * np.pi * np.cumsum(inst_hz * np.gradient(t))
    # Systolic peak plus a dicrotic component (2nd harmonic).
    return np.sin(phase) + 0.35 * np.sin(2 * phase + 0.8)


def face_trace(hr_bpm: float = 72.0, duration_s: float = 30.0, fps: float = 30.0,
               amp: float = 0.004, noise: float = 0.002, motion: float = 0.0,
               flicker_hz: float | None = None, seed: int = 0, regions: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    n = int(duration_s * fps)
    dt = 1000.0 / fps
    jitter = rng.normal(0, 3.0, n)  # ms
    t_ms = np.cumsum(np.full(n, dt) + jitter)
    t_ms -= t_ms[0]
    drop = rng.random(n) < 0.03  # dropped frames
    t_ms = t_ms[~drop]
    t = t_ms / 1000.0
    base = np.array([182.0, 132.0, 108.0])
    illum = 1 + 0.02 * np.sin(2 * np.pi * 0.05 * t) + 0.01 * t / duration_s
    pulse = pulse_wave(t, hr_bpm, seed=seed)
    rgb = base[None, :] * illum[:, None]
    rgb = rgb * (1 + amp * pulse[:, None] * PBV[None, :] / PBV[1])
    if motion > 0:
        # Intensity-direction motion (specular / shading): random walk + 0.4 Hz sway.
        mv = motion * (np.cumsum(rng.normal(0, 1, t.size)) / np.sqrt(t.size)
                       + np.sin(2 * np.pi * 0.4 * t))
        rgb = rgb * (1 + mv[:, None] * np.array([1.0, 1.0, 1.0])[None, :])
    if flicker_hz:
        rgb = rgb * (1 + 0.003 * np.sin(2 * np.pi * flicker_hz * t))[:, None]
    rgb = rgb + rng.normal(0, noise * base.mean(), rgb.shape)
    k = t.size
    out = {
        "mode": "face",
        "synthetic": True,
        "true_hr_bpm": hr_bpm,
        "t": np.round(t_ms, 2).tolist(),
        "rgb": np.round(rgb, 3).tolist(),
        "face_present": [1] * k,
        "motion": np.round(np.abs(rng.normal(0.01 + motion, 0.003, k)), 4).tolist(),
        "luma": np.round(rgb @ np.array([0.299, 0.587, 0.114]), 2).tolist(),
        "clip": [0.0] * k,
    }
    if regions:
        # Per-region colours (forehead, left cheek, right cheek) whose mean is exactly the
        # combined trace. A separate generator keeps the combined trace unchanged.
        rr = np.random.default_rng(seed + 1000)
        gains = np.array([1.04, 0.98, 0.98])  # forehead slightly brighter; mean gain 1
        extra = rr.normal(0, 1.5 * noise * base.mean(), (3,) + rgb.shape)
        extra -= extra.mean(axis=0, keepdims=True)
        out["regions"] = {name: np.round(rgb * g + e, 3).tolist()
                          for name, g, e in zip(("forehead", "left_cheek", "right_cheek"), gains, extra)}
    # Two references without a heartbeat: the wall behind the person and the head position.
    rb = np.random.default_rng(seed + 2000)
    wall = np.array([120.0, 116.0, 108.0]) * illum[:, None]
    if flicker_hz:
        wall = wall * (1 + 0.003 * np.sin(2 * np.pi * flicker_hz * t))[:, None]
    out["background"] = np.round(wall * (1 + rb.normal(0, 0.0004, rgb.shape)), 3).tolist()
    sway = (0.01 + 5 * motion) * np.sin(2 * np.pi * 0.1 * t[:, None] + np.array([0.0, 1.0]))
    out["head"] = np.round(sway - sway[0] + rb.normal(0, 0.003, (k, 2)), 4).tolist()
    return out


def finger_trace(hr_bpm: float = 68.0, duration_s: float = 30.0, fps: float = 30.0,
                 amp: float = 0.03, noise: float = 0.003, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = int(duration_s * fps)
    t_ms = np.cumsum(np.full(n, 1000.0 / fps) + rng.normal(0, 3.0, n))
    t_ms -= t_ms[0]
    t = t_ms / 1000.0
    pulse = pulse_wave(t, hr_bpm, seed=seed)
    base = np.array([215.0, 40.0, 30.0])
    absorb = 1 - amp * pulse  # more blood -> less reflected red
    rgb = base[None, :] * absorb[:, None] * (1 + 0.01 * np.sin(2 * np.pi * 0.03 * t))[:, None]
    rgb = rgb + rng.normal(0, noise * base[0], rgb.shape)
    return {
        "mode": "finger",
        "synthetic": True,
        "true_hr_bpm": hr_bpm,
        "t": np.round(t_ms, 2).tolist(),
        "rgb": np.round(rgb, 3).tolist(),
        "sat": [0.0] * t.size,
    }
