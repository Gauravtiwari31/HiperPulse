"""Accuracy report: camera estimate vs. reference device (fingertip pulse oximeter).

Input: the CSV exported from the app's Validation tab (one row per session).
Output: a Markdown table (stdout + validation/out/report.md) and Bland-Altman plots.

Usage:
    python validation/analyze.py validation/data/sessions.csv
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


def load(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("estimate_bpm", "reference_bpm"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "null") else None
    return rows


def metrics(pairs: list[tuple[float, float]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"n": 0}
    err = [e - r for e, r in pairs]
    mae = sum(abs(x) for x in err) / n
    rmse = math.sqrt(sum(x * x for x in err) / n)
    mape = 100 * sum(abs(e - r) / r for e, r in pairs) / n
    bias = sum(err) / n
    sd = math.sqrt(sum((x - bias) ** 2 for x in err) / (n - 1)) if n > 1 else 0.0
    r = None
    if n > 2:
        me = sum(e for e, _ in pairs) / n
        mr = sum(x for _, x in pairs) / n
        num = sum((e - me) * (x - mr) for e, x in pairs)
        de = math.sqrt(sum((e - me) ** 2 for e, _ in pairs))
        dr = math.sqrt(sum((x - mr) ** 2 for _, x in pairs))
        r = num / (de * dr) if de > 0 and dr > 0 else None
    mean_ref = sum(x for _, x in pairs) / n
    # Yardstick used in smartphone HR studies (ANSI/AAMI EC13-style): RMSE <= max(5 bpm, 10%).
    criterion = rmse <= max(5.0, 0.10 * mean_ref)
    return {"n": n, "mae": mae, "rmse": rmse, "mape": mape, "bias": bias, "sd": sd,
            "loa": (bias - 1.96 * sd, bias + 1.96 * sd), "r": r,
            "within5": 100 * sum(abs(x) <= 5 for x in err) / n, "criterion": criterion}


def fmt(m: dict) -> str:
    if not m["n"]:
        return "| 0 | – | – | – | – | – | – | – |"
    r = f"{m['r']:.2f}" if m["r"] is not None else "–"
    return (f"| {m['n']} | {m['mae']:.1f} | {m['rmse']:.1f} | {m['mape']:.1f}% | {r} | "
            f"{m['bias']:+.1f} ({m['loa'][0]:+.1f} to {m['loa'][1]:+.1f}) | {m['within5']:.0f}% | "
            f"{'yes' if m['criterion'] else 'no'} |")


def plot(groups: dict[str, list[tuple[float, float]]], path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plot", file=sys.stderr)
        return
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    allp = [p for ps in groups.values() for p in ps]
    colors = {"face": "#2f6fde", "finger": "#c2410c"}
    for mode, ps in groups.items():
        if not ps:
            continue
        ax.scatter([(e + r) / 2 for e, r in ps], [e - r for e, r in ps], s=28,
                   label=mode, color=colors.get(mode, "#555"), alpha=0.85)
    m = metrics(allp)
    if m["n"] > 1:
        ax.axhline(m["bias"], color="#d93a40", lw=1.5, label=f"bias {m['bias']:+.1f}")
        for v in m["loa"]:
            ax.axhline(v, color="#d93a40", lw=1, ls="--")
        ax.text(ax.get_xlim()[1], m["loa"][1], " +1.96 SD", va="bottom", ha="right", fontsize=8)
        ax.text(ax.get_xlim()[1], m["loa"][0], " −1.96 SD", va="top", ha="right", fontsize=8)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("Mean of camera and reference (bpm)")
    ax.set_ylabel("Camera − reference (bpm)")
    ax.set_title("HiperPulse vs. pulse oximeter (Bland–Altman)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    print(f"plot: {path}")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    rows = load(Path(argv[1]))
    OUT.mkdir(exist_ok=True)
    withheld = defaultdict(int)
    groups: dict[tuple, list] = defaultdict(list)
    modes: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["reference_bpm"] is None:
            continue
        if r["estimate_bpm"] is None:
            withheld[r["mode"]] += 1
            continue
        p = (r["estimate_bpm"], r["reference_bpm"])
        groups[(r["mode"], r["condition"])].append(p)
        modes[r["mode"]].append(p)

    head = ("| Group | n | MAE (bpm) | RMSE (bpm) | MAPE | Pearson r | Bias (95% LoA) | within ±5 | "
            "RMSE ≤ max(5 bpm, 10%) |\n|---|---|---|---|---|---|---|---|---|")
    lines = ["# HiperPulse validation report", "",
             f"Source: `{argv[1]}` · {len(rows)} sessions.", "", head]
    for mode in sorted(modes):
        lines.append(f"| **{mode} (all)** " + fmt(metrics(modes[mode])))
        for (m, cond), ps in sorted(groups.items()):
            if m == mode:
                lines.append(f"| {mode} · {cond} " + fmt(metrics(ps)))
    lines += ["", "Sessions where HiperPulse withheld the estimate (quality Poor): " +
              (", ".join(f"{k}: {v}" for k, v in withheld.items()) or "none"),
              "", "Withheld sessions are excluded from the error metrics; report them alongside.",
              "The criterion column is a yardstick from smartphone HR studies, not a certification.",
              "", "![Bland-Altman](bland_altman.png)"]
    report = "\n".join(lines)
    print(report)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    plot(modes, OUT / "bland_altman.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
