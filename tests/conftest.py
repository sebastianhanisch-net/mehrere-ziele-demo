"""Gemeinsame Fixtures: die Handinstanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Handinstanz (erfunden): fünf Sendungen A bis E, Gewicht je 1, Kapazität 2, drei Ziele. Von Hand addiert sind die zehn Paare
AB (10,10,2), AC (10,2,10), AD (14,6,2), AE (12,4,4), BC (2,10,10), BD (6,14,2), BE (4,12,4), CD (6,6,10), CE (4,4,12), DE (8,8,4); alle zehn sind nichtdominiert."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mzd_algorithm as A  # noqa: E402
from mzd_scenario import Instance, hand_instance  # noqa: E402

HAND = {"AB": (10, 10, 2), "AC": (10, 2, 10), "AD": (14, 6, 2), "AE": (12, 4, 4), "BC": (2, 10, 10), "BD": (6, 14, 2), "BE": (4, 12, 4), "CD": (6, 6, 10), "CE": (4, 4, 12), "DE": (8, 8, 4)}


@pytest.fixture
def hand() -> Instance:
    return hand_instance()


@pytest.fixture
def hand_front(hand):
    return A.front_dp(hand)[0]


def brute_front(inst):
    """Unabhängige Definition: alle Teilmengen in reinem Python, Dominanz paarweise (nur für kleine n)."""
    n, m = inst.n, inst.m
    vecs = set()
    for mask in range(1 << n):
        idx = [i for i in range(n) if (mask >> i) & 1]
        if sum(inst.w[i] for i in idx) <= inst.cap:
            vecs.add(tuple(sum(inst.P[i][k] for i in idx) for k in range(m)))
    return sorted(v for v in vecs if not any(A.dominates(u, v) for u in vecs))
