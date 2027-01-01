"""Run v1, v2 and this version on the same simulated recordings (see simulator.py).

    python validation/compare_versions.py --v1 ../v1 --v2 ../v2          # about 3 minutes

v1: github.com/Gauravtiwari31/HiperPulse, the last commit before the merge.
v2: github.com/sg721642/hiperpulse.

v2 gets the colours of the two tracked cheeks. In its own app the cheeks are two fixed boxes,
so its real recordings are at best as good as this. The recordings are simulated and the
simulator was written for this version, so read the table as "same input, same rules", never
as accuracy on people.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark as bm  # noqa: E402


GROUPS = bm.GROUPS[:6]  # without the false rhythms and the automatic length, which only this version knows


def load(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def middle(windows) -> float:
    rates = [w["hr"] for w in windows if w["hr"]]
    return float(np.median(rates)) if rates else np.nan


def measure(job):
    """[(estimate before any check, number shown or None, labelled "Poor signal"), ...] for v1, v2, v3."""
    group, condition, seed, v1, v2 = job
    trace, truth = bm.recording(group, condition, seed)
    out = []
    a = load("v1_dsp", Path(v1) / "backend/app/dsp.py").analyze_face(
        trace["t"], trace["rgb"], **{k: trace[k] for k in ("face_present", "motion", "luma", "clip")})
    out.append((middle(a["windows"]), a["summary"]["hr_bpm"], a["summary"]["level"] == "poor"))

    t = np.array(trace["t"]) / 1000 + np.arange(len(trace["t"])) * 1e-9  # v2 wants strictly rising times
    b = load("v2_signal", Path(v2) / "app/signal.py").analyze({
        "source": "synthetic", "timestamps": t.tolist(), "clipping": trace["clip"],
        "left": trace["regions"]["left_cheek"], "right": trace["regions"]["right_cheek"]})
    raw = next(c["value"] for c in b["checks"] if c["name"] == "search_boundary_bpm")
    out.append((float(raw), b["bpm"], False))

    c = bm.engine(str(bm.CURRENT)).analyze(trace)
    out.append((middle(c["windows"]), c["summary"]["hr_bpm"], False))
    return group, truth["hr"], out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--sessions", type=int, default=40, help="recordings per condition (default 40)")
    ap.add_argument("--first-seed", type=int, default=30000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args()
    todo = [(g, c, s, args.v1, args.v2) for g in GROUPS for c in bm.sim.CONDITIONS
            for s in range(args.first_seed, args.first_seed + (args.sessions if g == "main" else max(1, args.sessions // 3)))]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        results = pool.map(measure, todo, chunksize=4)
    print(f"{len(results)} simulated recordings, {time.time() - t0:.0f} s. Each cell: v1 | v2 | v3\n")
    print("| Recordings | n | Average error before any check (bpm) | Within 5 bpm before any check (%) "
          "| Number shown and trusted (%) | Average error of those (bpm) | Of those, off by > 5 bpm "
          "| Also shown as \"Poor signal\" (off by > 5 bpm) |")
    print("|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        rows = [(hr, out) for group, hr, out in results if group == g]
        fake = g == "no heartbeat"  # no right answer: every number is wrong
        cells = {k: [] for k in ("raw", "near", "shown", "error", "wrong", "poor")}
        for k in range(3):
            raw = np.array([abs(o[k][0] - hr) for hr, o in rows])
            off = {p: np.array([np.inf if fake else abs(o[k][1] - hr) for hr, o in rows
                                if o[k][1] is not None and o[k][2] == p]) for p in (False, True)}
            cells["raw"].append("–" if fake else f"{np.nanmean(raw):.2f}")
            cells["near"].append("–" if fake else f"{100 * np.mean(raw <= bm.WRONG_BPM):.0f}")
            cells["shown"].append(f"{100 * len(off[False]) / len(rows):.0f}")
            cells["error"].append("–" if fake or not len(off[False]) else f"{off[False].mean():.2f}")
            cells["wrong"].append(f"{int((off[False] > bm.WRONG_BPM).sum())} of {len(off[False])}")
            cells["poor"].append(f"{len(off[True])} ({int((off[True] > bm.WRONG_BPM).sum())})" if k == 0 else "–")
        print(f"| {'8 usual conditions' if g == 'main' else g} | {len(rows)} | " + " | ".join(" / ".join(v) for v in cells.values()) + " |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
