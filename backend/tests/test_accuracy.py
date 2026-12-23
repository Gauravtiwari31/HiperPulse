"""Accuracy guard on simulated recordings with a known heart rate (validation/simulator.py).

A small, fixed set that runs in seconds, so an accuracy regression fails the build. The full
benchmark is validation/benchmark.py. Simulated signals, not recordings of people.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))

import benchmark  # noqa: E402

PATHS = [str(benchmark.CURRENT)]


@pytest.fixture(scope="module")
def results():
    return benchmark.run(3, 20000, PATHS, jobs=1)


def _row(results, group):
    return benchmark.row([r for r in results if r[0] == group], 0)


def test_typical_conditions(results):
    r = _row(results, "main")
    assert r["raw"] < 2.5 and r["near"] >= 90, r
    assert r["shown"] >= 50 and r["error"] < 1 and r["wrong"] == 0, r


def test_no_heartbeat_shows_no_number(results):
    assert _row(results, "no heartbeat")["shown"] == 0


@pytest.mark.parametrize("group", ["slow heart 44-58", "fast heart 110-170", "one region covered"])
def test_difficult_groups_show_no_wrong_number(results, group):
    r = _row(results, group)
    assert r["wrong"] == 0 and r["near"] >= 75, r


def test_end_value_follows_a_falling_rate(results):
    assert _row(results, "falling rate, 45 s")["end"] < 2.5
