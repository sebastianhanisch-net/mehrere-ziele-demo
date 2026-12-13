"""Instanzen des Mehrziel-Rucksacks (erfundene Daten): Zufallsfamilien, Handinstanz, konstruierte Familie.

Gegenstände = Sendungen mit Gewicht (Ladevolumen) w_i in U{1..20}; Kapazität ⌊Σw / 2⌋; m Ziele, alle maximiert, Profite ganzzahlig in 1..R.
Zufall nur über SplitMix64 (mzd_rng): gleiche Zufalls-Seeds geben auf jeder Plattform dieselben Instanzen.

Familien: `unc` Profite unabhängig U{1..R}; `neg` negativ korreliert (bis auf das Rauschen konstante Summe m·(R+1)/2, aufgeteilt nach Dirichlet(1, …, 1) über normierte
Exponentialzahlen; Aufteilungen mit einem Wert über R werden verworfen, die Verteilung ist also nur abgeschnitten gleichverteilt; dazu je Komponente Rauschen U{-⌊R/10⌋..⌊R/10⌋}, auf 1..R beschnitten); `pos` gleichläufig (gemeinsamer Anteil b ∈ U{1..R} plus dasselbe Rauschen).
Hinweis: `neg` bei m = 2 ist hier **nicht** dieselbe Familie wie in den Nachbar-Demos mit zwei Zielen (dort ist nur p₂ verrauscht).
"""

from dataclasses import dataclass

import mzd_constants as C
from mzd_rng import MASK, SplitMix64

FAM_ID = {C.FAMILY_UNC: 0, C.FAMILY_NEG: 1, C.FAMILY_POS: 2, C.FAMILY_CONSTRUCTED: 3, C.FAMILY_HAND: 4}


@dataclass(frozen=True)
class Instance:
    w: tuple          # Gewichte (ganze Zahlen)
    P: tuple          # n Zeilen mit je m Profiten
    cap: int
    label: str = ""

    @property
    def n(self) -> int:
        return len(self.w)

    @property
    def m(self) -> int:
        return len(self.P[0])


def seed_rng(*parts: int) -> SplitMix64:
    """Zufallsstrom aus mehreren ganzen Zahlen (ohne eingebaute Hashfunktion, plattformfest)."""
    state = SplitMix64(C.SEED_BASE)
    for p in parts:
        state = SplitMix64((state.next_u64() ^ ((int(p) + 1) * 0x9E3779B97F4A7C15)) & MASK)
    return state


def _clip(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def generate(n: int, m: int, fam: str, R: int, idx: int) -> Instance:
    """Instanz Nummer idx (zugleich das Zufalls-Seed) der Zelle (n, m, Familie, R)."""
    rng = seed_rng(m, n, FAM_ID[fam], R, idx)
    w = tuple(1 + rng.below(C.W_MAX) for _ in range(n))
    k = R // 10
    rows = []
    for _ in range(n):
        if fam == C.FAMILY_UNC:
            row = [1 + rng.below(R) for _ in range(m)]
        elif fam == C.FAMILY_POS:
            b = 1 + rng.below(R)
            row = [_clip(b + rng.below(2 * k + 1) - k, 1, R) for _ in range(m)]
        elif fam == C.FAMILY_NEG:
            S = m * (R + 1) / 2.0
            while True:  # Zeilen mit einer Komponente über R werden neu gezogen
                e = [rng.expovariate(1.0) for _ in range(m)]
                tot = sum(e)
                u = [x / tot * S for x in e]
                if max(u) <= R:
                    break
            row = [_clip(int(x + 0.5) + rng.below(2 * k + 1) - k, 1, R) for x in u]
        else:
            raise ValueError(f"unbekannte Familie {fam!r}")
        rows.append(tuple(row))
    return Instance(w, tuple(rows), sum(w) // 2, f"{fam} n={n} m={m} R={R} Nr. {idx}")


# Handinstanz: fünf erfundene Sendungen, Gewicht je 1, Kapazität 2, drei Ziele (von Hand rechenbar)
HAND_ITEMS = {"A": (9, 1, 1), "B": (1, 9, 1), "C": (1, 1, 9), "D": (5, 5, 1), "E": (3, 3, 3)}


def hand_instance() -> Instance:
    return Instance((1,) * 5, tuple(HAND_ITEMS[k] for k in sorted(HAND_ITEMS)), 2, "Handinstanz")


def constructed(n: int, m: int, c: int = 5) -> Instance:
    """n Gegenstände, Gewicht 1, Kapazität n/2; Gegenstand j hat den Typ j mod m: Profit c im Ziel seines Typs, sonst 1 (Konstruktion, kein Zufall)."""
    rows = []
    for j in range(n):
        p = [1] * m
        p[j % m] = c
        rows.append(tuple(p))
    return Instance((1,) * n, tuple(rows), n // 2, f"konstruiert n={n} m={m}")


def build(fam: str, n: int, m: int, R: int, idx: int) -> Instance:
    """Instanz nach Familie; Handinstanz und konstruierte Familie ignorieren R (und die Handinstanz auch n, m)."""
    if fam == C.FAMILY_HAND:
        return hand_instance()
    if fam == C.FAMILY_CONSTRUCTED:
        return constructed(n, m)
    return generate(n, m, fam, R, idx)
