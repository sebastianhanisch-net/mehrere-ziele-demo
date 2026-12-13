"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1 und 2, lauter gleiche Werte, Kapazität deckt alles, leere Treppe, Gleichstände.

Jeder Test prüft einen Randfall einer eigenen Routine; die Erwartung steht von Hand da."""

import math

import numpy as np
import pytest

import mzd_algorithm as A
import mzd_constants as C
import mzd_evaluation as ev
from mzd_rng import SplitMix64
from mzd_scenario import Instance, build, generate, hand_instance, seed_rng


def _inst(w, P, cap=None):
    return Instance(tuple(w), tuple(tuple(r) for r in P), sum(w) // 2 if cap is None else cap)


def test_ein_gegenstand_kapazitaet_null_front_ist_der_nullvektor():
    inst = _inst([1], [(5, 6, 7)])               # Kapazität ⌊1/2⌋ = 0
    F = A.front_dp(inst)[0]
    assert F.tolist() == [[0, 0, 0]]
    assert A.ideal_of(F).tolist() == A.nadir_true(F).tolist() == [0, 0, 0]
    rows = A.payoff_rows(F, "lex")
    assert A.table_nadir(rows).tolist() == [0, 0, 0] and A.nadir_deviation(A.table_nadir(rows), A.nadir_true(F), A.ideal_of(F)) == []
    assert A.cheb_pick(F, (1, 1, 1), A.ideal_of(F), A.nadir_true(F)) == 0
    assert A.stair(F, 0, 1) == (1, 1) and A.projection_dominated_share(F, 0, 1) == 0.0


def test_genau_zwei_gegenstaende():
    """n = 2, Kapazität 1: jeder Gegenstand allein, beide nichtdominiert (m = 2) oder einer dominiert den anderen."""
    F = A.front_dp(_inst([2, 2], [(3, 1), (1, 3)], cap=2))[0]
    assert sorted(map(tuple, F.tolist())) == [(1, 3), (3, 1)]
    F = A.front_dp(_inst([2, 2], [(3, 3), (1, 1)], cap=2))[0]
    assert F.tolist() == [[3, 3]]
    F = A.front_dp(_inst([1, 1], [(3, 1), (1, 3)], cap=2))[0]          # beide passen: ein Punkt
    assert F.tolist() == [[4, 4]]


def test_lauter_gleiche_werte_geben_genau_einen_frontpunkt():
    inst = _inst([3] * 8, [(5, 5, 5)] * 8)                     # Kapazität 12 → vier Gegenstände, alle Vektoren gleich
    F = A.front_dp(inst)[0]
    assert F.tolist() == [[20, 20, 20]]
    rec = ev.record_of(inst, (8, 3, 9, 100, 0), with_beliebig=True, with_support=True)
    assert rec["size"] == 1 and rec["wrong"] == {"lex": 0, "rand": 0, "beliebig": 0} and rec["cheb_diff"] == {"lex": 0, "rand": 0, "beliebig": 0}
    assert rec["unsup_share"] == 0.0 and rec["proj_dominated"] == 0.0 and rec["stair_share_max"] == 1.0
    a = ev.aggregate([rec], ("lex", "rand", "beliebig"))
    assert a["rules"]["lex"]["dev_mean"] == 0.0 and a["unsup_sd"] == 0.0 and a["unsup_none"] == 1


def test_kapazitaet_deckt_alles_dann_ein_punkt():
    inst = _inst([1, 2, 3], [(1, 2), (3, 1), (2, 2)], cap=100)
    assert A.front_dp(inst)[0].tolist() == [[6, 5]]
    inst0 = _inst([5, 6], [(1, 2), (3, 1)], cap=4)             # nichts passt
    assert A.front_dp(inst0)[0].tolist() == [[0, 0]]


def test_gewicht_gleich_kapazitaet_ist_zulaessig():
    F = A.front_dp(_inst([4, 5], [(1, 1), (9, 9)], cap=5))[0]
    assert F.tolist() == [[9, 9]]                              # Gewicht 5 ≤ 5: erlaubt (Grenze inklusive)
    F = A.front_dp(_inst([4, 5], [(1, 1), (9, 9)], cap=4))[0]
    assert F.tolist() == [[1, 1]]


def test_gleichstand_der_tschebyscheff_wahl_zweistufig_lexikographisch():
    """Zwei Frontpunkte mit gleichem Maximum UND gleicher Summe: der lexikographisch kleinere gewinnt (dokumentierte Regel)."""
    F = np.array([[10, 0], [0, 10]])
    ideal, nadir = A.ideal_of(F), A.nadir_true(F)
    assert A.cheb_pick(F, (1, 1), ideal, nadir) == 1            # (0,10) ist lexikographisch kleiner als (10,0)
    assert A.cheb_pick(F, (3, 1), ideal, nadir) == 0            # größeres Gewicht auf Ziel 1: der Punkt mit hohem f1 gewinnt


def test_tschebyscheff_mit_spanne_null_wird_durch_eins_ersetzt():
    F = np.array([[5, 1], [5, 2]])                              # Ziel 1 hat Spanne 0 (Ideal = Nadir = 5)
    ideal, nadir = A.ideal_of(F), A.nadir_true(F)
    assert (ideal - nadir).tolist() == [0, 1]
    # z = Ideal + 1 = (6, 3), D = z - Nadir = (1, 2): keine Division durch null; beide Punkte haben Maximum 1, (5,2) die kleinere Summe (1,5 gegen 2)
    assert A.cheb_pick(F, (1, 1), ideal, nadir) == 1


def test_zwei_frontpunkte_ein_zielpaar_treppe():
    F = np.array([[5, 1, 0], [1, 5, 0]])
    assert A.stair(F, 0, 1) == (2, 2)
    assert A.stair(F, 0, 2) == (1, 1)                            # Projektion (5,0) dominiert (1,0): nur ein Punkt auf der Treppe
    G = np.array([[5, 1, 0], [5, 1, 1]])                         # beide fallen in (0,1) zusammen
    assert A.stair(G, 0, 1) == (2, 1)


def test_gewichtsvektoren_ohne_zulaessiges_a():
    assert A.weight_count(2, 3) == 0 and A.weight_count(3, 3) == 1 and list(A.compositions(3, 3)) == [(1, 1, 1)]
    assert A.weight_count(12, 4) == math.comb(11, 3)


def test_erzeuger_grenzen_und_wiederholbarkeit():
    for fam in C.RANDOM_FAMILIES:
        for m in (2, 4):
            for n in (C.N_MIN, C.N_MAX):
                for R in C.R_CHOICES:
                    a, b = generate(n, m, fam, R, 3), generate(n, m, fam, R, 3)
                    assert a == b and a.n == n and a.m == m
                    assert all(1 <= x <= C.W_MAX for x in a.w) and a.cap == sum(a.w) // 2
                    assert all(1 <= x <= R for row in a.P for x in row), (fam, n, m, R)
                    assert generate(n, m, fam, R, 4) != a
    assert generate(10, 3, "unc", 100, 0) != generate(10, 3, "neg", 100, 0)


def test_neg_summe_ist_fast_konstant_pos_ist_gleichlaeufig():
    neg = generate(22, 3, C.FAMILY_NEG, 100, 0)
    sums = [sum(r) for r in neg.P]
    assert max(sums) - min(sums) <= 3 * 2 * (100 // 10) + 3      # konstante Summe 3·101/2, dazu Rauschen ±10 je Komponente und Rundung
    pos = generate(22, 3, C.FAMILY_POS, 100, 0)
    corr = np.corrcoef(np.array(pos.P).T)
    assert corr[0, 1] > 0.5
    unc = generate(22, 3, C.FAMILY_UNC, 100, 0)
    assert abs(np.corrcoef(np.array(unc.P).T)[0, 1]) < 0.7


def test_build_der_festen_familien_ignoriert_r_und_zufalls_seed():
    assert build(C.FAMILY_HAND, 18, 4, 10, 77) == hand_instance() == build(C.FAMILY_HAND, 5, 3, 100, 0)
    assert build(C.FAMILY_CONSTRUCTED, 18, 3, 10, 5) == build(C.FAMILY_CONSTRUCTED, 18, 3, 100, 6)


def test_konstruierte_familie_n_nicht_durch_m_teilbar_und_ungerade():
    from mzd_scenario import constructed

    for n, m in ((13, 3), (11, 4), (17, 2)):
        inst = constructed(n, m)
        assert len(A.front_dp(inst)[0]) == A.constructed_front_size(n, m), (n, m)


def test_hypervolumenverhaeltnis_eines_einzelpunkts_und_leeres_archiv():
    F = np.array([[3, 3, 3]])
    assert A.hv_ratio(np.zeros((0, 3), dtype=np.int64), F, (2, 2, 2)) == 0.0
    assert A.hv_ratio(F, F, (2, 2, 2)) == 1.0
    assert A.hv_ratio(np.array([[1, 1, 1]]), F, (2, 2, 2)) == 0.0                # Archivpunkt unter der Referenz zählt nicht
    F4 = np.array([[3, 3, 3, 3]])
    assert A.hv_ratio(F4, F4, (2, 2, 2, 2)) == 1.0


def test_nsga_auf_sehr_kleiner_instanz_und_population_groesser_als_loesungsraum():
    inst = _inst([1, 1, 1], [(1, 2, 3), (3, 2, 1), (2, 2, 2)], cap=1)
    arch, snaps, evals = A.nsga2_m(inst, 50, 400, A.StreamNP(seed_rng(1)), checkpoints=(100,))
    F = A.front_dp(inst)[0]
    assert evals == 400 and A.found_fraction(arch, F) == 1.0 and 100 in snaps
    inst1 = _inst([1], [(1, 2, 3)], cap=1)
    arch1 = A.nsga2_m(inst1, 20, 100, A.StreamNP(seed_rng(2)))[0]
    assert arch1.tolist() == [[1, 2, 3]]


def test_e5_auf_der_handinstanz_und_eine_frontpunkt_instanz():
    hand = hand_instance()
    r = ev.run_e5_one(hand, A.front_dp(hand)[0], 100, (20000,), (1, 2, 3))
    assert r["budgets"]["20000"]["found"] == 10                 # 5 Gegenstände: 32 Teilmengen, die Evolution findet alle zehn
    one = _inst([2, 2], [(3, 3, 3), (1, 1, 1)], cap=2)
    r = ev.run_e5_one(one, A.front_dp(one)[0], 20, (100,), (4,))
    assert r["budgets"]["100"]["found"] == 1 and r["budgets"]["100"]["full"] and r["budgets"]["100"]["hv"] == 1.0


def test_solver_status_fehler_zaehlt_nicht_als_unzulaessig(monkeypatch):
    """Status 1 (Zeitgrenze) ist weder „Optimum“ noch „unzulässig“."""
    import scipy.optimize as so

    class Res:
        status, x, message = 1, None, "Zeitgrenze"

    monkeypatch.setattr(so, "milp", lambda *a, **k: Res())
    with pytest.raises(A.SolverStatusError):
        A.EpsSolver(hand_instance())(((0, 5), (0, 5)), False)
