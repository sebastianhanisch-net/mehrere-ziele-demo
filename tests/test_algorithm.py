"""Handinstanz (5 Gegenstände, Gewicht je 1, Kapazität 2): jede Einheit gegen von Hand gerechnete Werte (DEMO-PLAYBOOK §1b)."""

import math
from fractions import Fraction

import numpy as np
import pytest

import mzd_algorithm as A
from conftest import HAND, brute_front
from mzd_rng import SplitMix64
from mzd_scenario import Instance, constructed

ZEHN = sorted(HAND.values())


def test_front_der_handinstanz_hat_zehn_punkte(hand):
    assert [tuple(r) for r in A.front_dp(hand)[0]] == ZEHN
    assert [tuple(r) for r in A.front_enum(hand)] == ZEHN
    assert brute_front(hand) == ZEHN


def test_zwei_ziele_front_nadir_und_tabelle_stimmen(hand):
    # erste zwei Ziele: Paare (14,6), (10,10), (6,14) bilden die Front, Nadir (6, 6)
    two = Instance(hand.w, tuple(p[:2] for p in hand.P), hand.cap)
    F2 = A.front_dp(two)[0]
    assert [tuple(r) for r in F2] == [(6, 14), (10, 10), (14, 6)]
    assert tuple(A.nadir_true(F2)) == (6, 6)
    assert tuple(A.table_nadir(A.payoff_rows(F2, "lex"))) == (6, 6)  # Zeilen AD (14,6), BD (6,14)


def test_ideal_nadir_und_tabelle_bei_drei_zielen(hand, hand_front):
    F = hand_front
    assert tuple(A.ideal_of(F)) == (14, 14, 12)
    assert tuple(A.nadir_true(F)) == (2, 2, 2)
    rows = A.payoff_rows(F, "lex")
    assert [tuple(r) for r in rows] == [HAND["AD"], HAND["BD"], HAND["CE"]]
    tn = A.table_nadir(rows)
    assert tuple(tn) == (4, 4, 2)
    # Abweichung (Tabelle - wahr) / (Ideal - wahr) = 2/12, 2/12, 0 = 1/6, 1/6, 0
    assert [round(x, 12) for x in A.nadir_deviation(tn, A.nadir_true(F), A.ideal_of(F))] == [round(1 / 6, 12), round(1 / 6, 12), 0.0]


def test_spaltenminimum_ueber_alle_zulaessigen_vektoren_waere_kein_nadir(hand):
    V = A.all_vectors(hand)
    assert tuple(V.min(axis=0)) == (0, 0, 0)  # die leere Menge: nicht das Nadir der Front


def test_gleichstandsregel_lex_trifft_beliebig_kann_schlechter_sein():
    # P = (4,1), Q = (4,5), R = (2,2), Kapazität 1: Front {(4,5)}; P ist schwach dominiert (gleiches f1)
    inst = Instance((1, 1, 1), ((4, 1), (4, 5), (2, 2)), 1)
    F = A.front_dp(inst)[0]
    assert [tuple(r) for r in F] == [(4, 5)]
    assert tuple(A.table_nadir(A.payoff_rows(F, "lex"))) == (4, 5)
    V = A.all_vectors(inst)
    worst = set()
    for s in range(60):
        worst.add(tuple(A.table_nadir(A.payoff_rows(F, "beliebig", SplitMix64(s), V))))
    assert (4, 1) in worst and (4, 5) in worst   # beliebige Wahl: manchmal P, dann (4, 1) = schlechter als das wahre (4, 5)
    assert all(w[1] <= 5 and w[0] == 4 for w in worst)


def _cheb_exakt_brueche(F, a, ideal, nadir):
    """Unabhängiger Weg: Brüche (fractions), Tschebyscheff-Wert, dann Summe der g_k, dann lexikographisch."""
    z = [int(i) + 1 for i in ideal]
    D = [max(zz - int(nn), 1) for zz, nn in zip(z, nadir)]
    best = None
    for f in F:
        g = [Fraction(z[k] - int(f[k]), D[k]) for k in range(len(f))]
        key = (max(Fraction(a[k]) * g[k] for k in range(len(f))), sum(g), tuple(int(x) for x in f))
        if best is None or key < best[0]:
            best = (key, tuple(int(x) for x in f))
    return best[1]


def test_tschebyscheff_wahres_nadir_gegen_tabelle_handrechnung(hand_front):
    F = hand_front
    ideal, true = A.ideal_of(F), A.nadir_true(F)
    tab = A.table_nadir(A.payoff_rows(F, "lex"))
    diffs = []
    for a in A.compositions(6, 3):                      # Gewichte a/6, a_k >= 1: 10 Vektoren
        pt = tuple(F[A.cheb_pick(F, a, ideal, true)])
        pb = tuple(F[A.cheb_pick(F, a, ideal, tab)])
        assert pt == _cheb_exakt_brueche(F, a, ideal, true) and pb == _cheb_exakt_brueche(F, a, ideal, tab)
        if pt != pb:
            diffs.append((a, pt, pb))
    assert diffs == [((1, 4, 1), HAND["BE"], HAND["BD"]), ((4, 1, 1), HAND["AE"], HAND["AD"])]
    # Handrechnung a = (4,1,1): z = (15,15,13); wahres D = (13,13,11): AE max(4*3/13, 11/13, 9/11)/6 = 2/13 < AD 1/6
    assert max(Fraction(4 * 3, 13), Fraction(11, 13), Fraction(9, 11)) / 6 == Fraction(2, 13) < Fraction(1, 6)
    # Tabellen-D = (11,11,11): AD 1/6 < AE 2/11
    assert Fraction(1, 6) < Fraction(2, 11)


def test_gleichstand_bei_gewicht_222_die_zweite_stufe_entscheidet(hand_front):
    F = hand_front
    ideal = A.ideal_of(F)
    tab = A.table_nadir(A.payoff_rows(F, "lex"))
    # mit Tabellen-Nadir haben CD und DE beide 3/11; g-Summen 21/11 gegen 23/11: CD gewinnt
    assert tuple(F[A.cheb_pick(F, (2, 2, 2), ideal, tab)]) == HAND["CD"]
    assert tuple(F[A.cheb_pick(F, (2, 2, 2), ideal, A.nadir_true(F))]) == HAND["CD"]
    z = ideal + 1
    D = z - tab
    wert = {n: max(Fraction(2 * int(z[k] - HAND[n][k]), int(D[k])) / 6 for k in range(3)) for n in ("CD", "DE")}
    assert wert["CD"] == wert["DE"] == Fraction(3, 11)
    assert sum(Fraction(int(z[k] - HAND["CD"][k]), int(D[k])) for k in range(3)) == Fraction(21, 11)
    assert sum(Fraction(int(z[k] - HAND["DE"][k]), int(D[k])) for k in range(3)) == Fraction(23, 11)


def test_unterstuetzt_gegen_schwach_unterstuetzt_dreier_beispiel():
    T3 = np.array([(5, 3, 0), (5, 0, 3), (5, 1, 1)])
    q = T3[2]
    sup, _ = A.supported_flags(T3)
    assert list(sup) == [True, True, False]               # (5,1,1): für kein λ > 0 Maximierer
    assert A.supported_weak_lp(T3, q)                      # aber schwach unterstützt (λ = (1,0,0))
    assert not A.supported_hull(T3, q)                     # Geoffrion: (5, 1,5, 1,5) dominiert q
    assert not A.supported_grid(T3, 60)[2]


def test_handinstanz_sieben_von_zehn_unterstuetzt_drei_verfahren_stimmen(hand_front):
    F = hand_front
    sup_lp, _ = A.supported_flags(F)
    sup_hull = np.array([A.supported_hull(F, p) for p in F])
    sup_grid = A.supported_grid(F, 60)
    assert list(sup_lp) == list(sup_hull) == list(sup_grid)
    namen = {tuple(F[i]): n for n in HAND for i in range(len(F)) if tuple(F[i]) == HAND[n]}
    assert {namen[tuple(F[i])] for i in range(len(F)) if sup_lp[i]} == {"AB", "AC", "BC", "AD", "BD", "CD", "CE"}
    for n in ("AE", "BE", "DE"):                           # von der Hülle in allen drei Zielen strikt dominiert
        assert not A.supported_weak_lp(F, np.array(HAND[n]))
    # 0,6 AD + 0,4 AC = (12,4; 4,4; 5,2) dominiert AE = (12, 4, 4) strikt in f2 und f3
    mix = [Fraction(3, 5) * a + Fraction(2, 5) * b for a, b in zip(HAND["AD"], HAND["AC"])]
    assert mix == [Fraction(62, 5), Fraction(22, 5), Fraction(26, 5)] and all(x >= y for x, y in zip(mix, HAND["AE"]))


def test_bei_zwei_zielen_fallen_unterstuetzt_und_schwach_unterstuetzt_zusammen():
    rng = SplitMix64(2026121205)
    for _ in range(40):
        n = 3 + rng.below(6)
        inst = Instance(tuple(1 + rng.below(5) for _ in range(n)), tuple((1 + rng.below(9), 1 + rng.below(9)) for _ in range(n)), 0)
        inst = Instance(inst.w, inst.P, sum(inst.w) // 2)
        F = A.front_dp(inst)[0]
        strikt, _ = A.supported_flags(F)
        schwach = [A.supported_weak_lp(F, p) for p in F]
        assert list(strikt) == schwach == [A.supported_hull(F, p) for p in F]


def test_konstruierte_familie_geschlossene_formel_gleich_dp():
    assert [A.constructed_front_size(12, m) for m in (2, 3, 4)] == [7, 19, 44]
    assert (A.constructed_front_size(60, 2), A.constructed_front_size(60, 3)) == (31, 331)
    for n, m in ((12, 2), (12, 3), (12, 4), (18, 3), (22, 3), (15, 4)):
        inst = constructed(n, m)
        F = A.front_dp(inst)[0]
        assert len(F) == A.constructed_front_size(n, m), (n, m)
        assert len({int(r.sum()) for r in F}) == 1          # alle Frontpunkte liegen in einer Hyperebene
    assert len(A.front_enum(constructed(12, 3))) == 19 == len(brute_front(constructed(12, 3)))


def test_gewichtsvektoren_zahl_ist_binomialkoeffizient():
    for m in (2, 3, 4):
        for q in range(m, 10):
            assert sum(1 for _ in A.compositions(q, m)) == A.weight_count(q, m) == math.comb(q - 1, m - 1)
    assert A.weight_count(512, 3) == 130305


def test_projektion_treppe_der_handinstanz(hand_front):
    F = hand_front
    # Anteil der Frontpunkte, die in der Projektion auf zwei Ziele dominiert sind: 7, 6, 6 von 10
    assert [round(A.projection_dominated_share(F, i, j) * 10) for i, j in A.pairs(3)] == [7, 6, 6]
    assert [A.stair(F, i, j) for i, j in A.pairs(3)] == [(3, 3), (4, 4), (4, 4)]


def test_zusammenfallende_projektionen_zaehlen_einmal():
    F = np.array([(5, 1, 2), (5, 1, 3), (1, 5, 4), (4, 4, 1)])         # (5,1) tritt zweimal auf
    n_front, n_distinct = A.stair(F, 0, 1)
    assert (n_front, n_distinct) == (4, 3)


def test_rechteckzerlegung_handinstanz_aufzaehlung_und_milp_gleich(hand, hand_front):
    F = hand_front
    V = A.all_vectors(hand)
    ideal = A.ideal_of(F)
    enum = A.EnumSolver(V)
    r2 = A.rectangles(enum, (0, int(ideal[1])), (0, int(ideal[2])), True)
    assert (r2.scalarizations, enum.calls, len(r2.found), r2.infeasible) == (16, 26, 10, 6)   # 26 Löser-Aufrufe = 2,6 je Frontpunkt
    assert sorted(r2.found) == ZEHN and enum.ties == 0
    enum1 = A.EnumSolver(V)
    r1 = A.rectangles(enum1, (0, int(ideal[1])), (0, int(ideal[2])), False)
    assert (r1.scalarizations, enum1.calls, r1.infeasible) == (16, 16, 6)
    milp = A.EpsSolver(hand)
    rm = A.rectangles(milp, (0, int(ideal[1])), (0, int(ideal[2])), True)
    assert rm.found == r2.found and milp.calls == 26                                          # dieselben Vektoren in derselben Reihenfolge


def test_kette_bei_zwei_zielen_hat_2p_plus_1_aufrufe(hand):
    two = Instance(hand.w, tuple(p[:2] for p in hand.P), hand.cap)
    enum = A.EnumSolver(A.all_vectors(two))
    found, aborted = A.chain_m2(enum)
    assert sorted(found) == [(6, 14), (10, 10), (14, 6)] and not aborted and enum.calls == 7   # 2·3 + 1
    milp = A.EpsSolver(two)
    found2, _ = A.chain_m2(milp)
    assert found2 == found and milp.calls == 7


def test_raster_findet_nicht_die_ganze_front_aber_das_ganzzahlige_schon(hand, hand_front):
    F = hand_front
    enum = A.EnumSolver(A.all_vectors(hand))
    ideal = A.ideal_of(F)
    r3 = A.grid_scan(enum, 3, ideal)
    assert r3.scalarizations == 9 and len(set(r3.found) & set(ZEHN)) < 10
    enum2 = A.EnumSolver(A.all_vectors(hand))
    r15 = A.grid_scan(enum2, 15, ideal)
    assert r15.scalarizations == 15 * 13 and set(ZEHN) <= set(r15.found)


def test_absichtlich_falsche_dominanz_wird_gefunden():
    """Selbsttest: ein Prüfer, der nur zwei von drei Zielen vergleicht, weicht auf mindestens 15 von 30 Mini-Instanzen ab."""
    def falsche_front(vectors):
        vs = sorted(set(vectors))
        return sorted(v for v in vs if not any(A.dominates(u[:2], v[:2]) for u in vs))

    rng = SplitMix64(7)
    abweichend = 0
    for _ in range(30):
        n = 8
        inst = Instance(tuple(1 + rng.below(20) for _ in range(n)), tuple(tuple(1 + rng.below(100) for _ in range(3)) for _ in range(n)), 0)
        inst = Instance(inst.w, inst.P, sum(inst.w) // 2)
        richtig = [tuple(int(x) for x in r) for r in A.front_dp(inst)[0]]
        falsch = falsche_front([tuple(int(x) for x in v) for v in A.all_vectors(inst)])
        abweichend += falsch != richtig
    assert abweichend >= 15
