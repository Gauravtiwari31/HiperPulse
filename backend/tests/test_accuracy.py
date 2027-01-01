"""Accuracy guard on simulated recordings with a known heart rate (validation/simulator.py).

A small, fixed set, so an accuracy regression fails the build. The limits lie between the results
of version 3.0.0 and this version, so going back to the old engine would fail too. The full benchmark
is validation/benchmark.py. Simulated signals, not recordings of people.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))

import benchmark  # noqa: E402

PATHS = [str(benchmark.CURRENT)]


@pytest.fixture(scope="module")
def results():
    return benchmark.run(3, 20000, PATHS, jobs=min(4, os.cpu_count() or 1))


def _row(results, group):
    return benchmark.row([r for r in results if r[0] == group], 0)


def test_typical_conditions(results):
    r = _row(results, "main")
    assert r["raw"] < 9 and r["near"] >= 75, r
    assert r["shown"] >= 12 and r["error"] < 1.5 and r["wrong"] == 0, r


def test_automatic_length_shows_more_and_nothing_wrong(results):
    r = _row(results, "automatic length")
    assert r["near"] >= 85 and r["shown"] >= 40 and r["error"] < 1.5 and r["wrong"] == 0 and r["rough_wrong"] == 0, r
    assert r["seconds"] < 80, r  # it stops as soon as the rate is clear, not always after 90 s


@pytest.mark.parametrize("group", ["no heartbeat", "automatic length, no heartbeat"])
def test_no_heartbeat_shows_no_number(results, group):
    assert _row(results, group)["shown"] == 0 and _row(results, group)["rough"] == 0


@pytest.mark.parametrize("group", ["pulsing lamp", "moving to music"])
def test_other_rhythms_are_not_taken_for_a_heartbeat(results, group):
    assert _row(results, group)["wrong"] == 0


@pytest.mark.parametrize("group, near", [("slow heart 44-58", 25), ("fast heart 110-170", 50),
                                         ("one region covered", 60), ("falling rate, 45 s", 50)])
def test_difficult_groups_show_no_wrong_number(results, group, near):
    r = _row(results, group)
    assert r["wrong"] == 0 and r["near"] >= near, r


def test_end_value_follows_a_falling_rate(results):
    assert _row(results, "falling rate, 45 s")["end"] < 2.5
