"""Measure the heart-rate engine on simulated recordings with a known answer (see simulator.py).

    python validation/benchmark.py                              # about a minute
    python validation/benchmark.py --sessions 48                # more recordings per condition
    python validation/benchmark.py --compare ../old/backend/app # same recordings, two versions

Run it before and after every change to backend/app/dsp.py or evidence.py. Use a new
--first-seed for a final check, so the change was not tuned on the recordings it is judged by.
The recordings are simulated: the result says "better or worse", never "accurate on people".
"""
from __future__ import annotations

import os

# One thread per process: many small matrices run faster that way.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import simulator as sim  # noqa: E402

CURRENT = HERE.parent / "backend" / "app"
GROUPS = ("main", "no heartbeat", "slow heart 44-58", "fast heart 110-170", "one region covered", "falling rate, 45 s")
WRONG_BPM = 5.0
_engines: dict[str, object] = {}


def engine(path: str):
    """Load the evidence module of any version of backend/app."""
    if path not in _engines:
        name = f"engine_{len(_engines)}"
        spec = importlib.util.spec_from_file_location(name, Path(path) / "__init__.py", submodule_search_locations=[path])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[name] = pkg
        spec.loader.exec_module(pkg)
        _engines[path] = importlib.import_module(name + ".evidence")
    return _engines[path]


def recording(group: str, condition: str, seed: int):
    rng = np.random.default_rng(seed * 13 + 5)
    if group == "no heartbeat":
        return sim.session(condition, seed, pulse=False)
    if group.startswith("slow"):
        return sim.session(condition, seed, hr=rng.uniform(44, 58))
    if group.startswith("fast"):
        return sim.session(condition, seed, hr=rng.uniform(110, 170))
    if group == "one region covered":
        trace, truth = sim.session(condition, seed)
        return sim.cover_region(trace, seed), truth
    if group.startswith("falling"):
        return sim.session(condition, seed, duration_s=45, hr=100, rate_curve=sim.falling_rate(seed * 13 + 5, 45))
    return sim.session(condition, seed)


def measure(job):
    """[(estimate before any check, number shown or None, number for the last 10 s or None), ...]"""
    group, condition, seed, paths = job
    trace, truth = recording(group, condition, seed)
    out = []
    for path in paths:
        a = engine(path).analyze(trace)
        rates = [w["hr"] for w in a["windows"] if w["hr"]]
        out.append((float(np.median(rates)) if rates else np.nan, a["summary"]["hr_bpm"], a["summary"].get("hr_end_bpm")))
    return group, condition, truth, out


def row(results, k: int) -> dict:
    raw = np.array([abs(o[k][0] - t["hr"]) for _, _, t, o in results])
    shown = np.array([abs(o[k][1] - t["hr"]) for _, _, t, o in results if o[k][1] is not None])
    end = np.array([abs(o[k][2] - t["hr_end"]) for _, _, t, o in results if o[k][2] is not None])
    return {"n": len(results), "raw": np.nanmean(raw), "near": 100 * np.mean(raw <= WRONG_BPM),
            "shown": 100 * len(shown) / len(results), "error": shown.mean() if len(shown) else np.nan,
            "wrong": int((shown > WRONG_BPM).sum()), "end": end.mean() if len(end) else np.nan}


def run(sessions: int, first_seed: int, paths: list[str], jobs: int, groups=GROUPS):
    todo = [(g, c, s, paths) for g in groups for c in sim.CONDITIONS
            for s in range(first_seed, first_seed + (sessions if g == "main" else max(1, sessions // 3)))]
    if jobs == 1:
        return [measure(j) for j in todo]
    with Pool(jobs) as pool:
        return pool.map(measure, todo, chunksize=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, default=24, help="recordings per condition (default 24)")
    ap.add_argument("--first-seed", type=int, default=20000)
    ap.add_argument("--compare", help="backend/app folder of another version to run on the same recordings")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = ap.parse_args()
    paths = [str(Path(args.compare).resolve())] if args.compare else []
    paths.append(str(CURRENT))
    t0 = time.time()
    results = run(args.sessions, args.first_seed, paths, args.jobs)

    def cell(rows, key, fmt):
        return " → ".join("–" if np.isnan(r[key]) else format(r[key], fmt) for r in rows)

    main_rows = [(c.replace("_", " "), [r for r in results if r[0] == "main" and r[1] == c]) for c in sim.CONDITIONS]
    main_rows.append(("**all 8 conditions**", [r for r in results if r[0] == "main"]))
    main_rows += [(f"**{g}**", [r for r in results if r[0] == g]) for g in GROUPS[1:]]
    print(f"{len(results)} simulated recordings, {time.time() - t0:.0f} s"
          + (f"; each cell: {args.compare} → this version" if args.compare else "") + "\n")
    print("| Simulated condition | n | Raw error (bpm) | Raw within 5 bpm (%) | Number shown (%) | Error when shown (bpm) | Shown and off by > 5 bpm | Last 10 s error (bpm) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, subset in main_rows:
        rows = [row(subset, k) for k in range(len(paths))]
        if "no heartbeat" in name:  # there is no right answer: every number shown is wrong
            print(f"| {name} | {rows[0]['n']} | – | – | {cell(rows, 'shown', '.0f')} | – | – | – |")
            continue
        print(f"| {name} | {rows[0]['n']} | {cell(rows, 'raw', '.2f')} | {cell(rows, 'near', '.0f')} | {cell(rows, 'shown', '.0f')} "
              f"| {cell(rows, 'error', '.2f')} | {' → '.join(str(r['wrong']) for r in rows)} | {cell(rows, 'end', '.2f')} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
