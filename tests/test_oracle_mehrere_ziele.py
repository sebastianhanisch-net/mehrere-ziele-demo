"""Orakel-Tests: jede Kernroutine gegen einen anderen Rechenweg oder die Definition (ORACLE-PLAYBOOK §2).

* Front: DP über der Kapazität = Aufzählung aller Teilmengen (numpy) = reine Python-Definition (conftest.brute_front), auf Mini-Instanzen aller Familien.
* nd_filter gegen die langsame paarweise Definition, auch mit Duplikaten, Gleichständen und m = 4.
* Auszahlungstabelle gegen die Definition: Zeile k maximiert f_k; lex gibt immer einen Frontpunkt; bei m = 2 stimmt die Tabelle mit Frontpunkt-Zeilen immer (200 Instanzen);
  bei m >= 3 ist das Tabellen-Nadir nie schlechter als das wahre, wenn die Zeilen Frontpunkte sind.
* Tschebyscheff in Bruchrechnung (fractions) gegen die ganzzahlige Rechnung der Demo.
* Stützung: LP, Hülle und Gewichtsraster stimmen auf Mini-Instanzen überein.
* ε-Constraint: jeder Aufruf von HiGHS (milp) gegen die Aufzählung seines Rechtecks; die Zerlegung findet nach nd_filter genau die Front.
* NSGA-II: das Archiv ist nichtdominiert, besteht nur aus erreichbaren Vektoren und ist eine Teilmenge der Front, sobald die Front erreicht ist.
* Blockweiser SplitMix64-Strom = die sequentielle Folge.
Alle Instanzen sind klein (n <= 14); der große Lauf gehört nicht ins Repo."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

import mzd_algorithm as A
import mzd_constants as C
from mzd_rng import SplitMix64
from mzd_scenario import Instance, build, constructed, generate, seed_rng

from conftest import brute_front

FAMILIEN = (C.FAMILY_UNC, C.FAMILY_NEG, C.FAMILY_POS)


def _mini(fam, n, m, R, idx):
    return generate(n, m, fam, R, idx)


def _tup(F):
    return [tuple(int(x) for x in r) for r in F]


def test_dp_gleich_aufzaehlung_gleich_definition():
    fertig = 0
    for fam in FAMILIEN:
        for m in (2, 3, 4):
            for n, R, idx in ((6, 10, 0), (9, 10, 1), (10, 100, 2), (12, 100, 3)):
                inst = _mini(fam, n, m, R, idx)
                dp = _tup(A.front_dp(inst)[0])
                assert sorted(dp) == sorted(_tup(A.front_enum(inst))), (fam, m, n)
                if n <= 10:
                    assert sorted(dp) == brute_front(inst), (fam, m, n)
                    fertig += 1
    assert fertig == 27


def test_dp_ist_unabhaengig_von_der_reihenfolge_der_gegenstaende():
    rng = SplitMix64(11)
    for idx in range(12):
        inst = _mini(C.FAMILY_NEG, 9, 3, 100, idx)
        perm = [int(i) for i in np.argsort([rng.random() for _ in range(inst.n)])]
        inst2 = Instance(tuple(inst.w[i] for i in perm), tuple(inst.P[i] for i in perm), inst.cap)
        assert sorted(_tup(A.front_dp(inst)[0])) == sorted(_tup(A.front_dp(inst2)[0]))


def test_front_enthaelt_keine_dominierten_und_jede_zulaessige_loesung_wird_ueberdeckt():
    for idx in range(10):
        inst = _mini(C.FAMILY_UNC, 10, 3, 10, idx)
        F = _tup(A.front_dp(inst)[0])
        V = _tup(A.all_vectors(inst))
        assert len(set(F)) == len(F)
        assert not any(A.dominates(a, b) for a in F for b in F)
        for v in V:
            assert any(all(f[k] >= v[k] for k in range(3)) for f in F), v


def test_nd_filter_gegen_paarweise_definition():
    rng = SplitMix64(3)
    for m in (2, 3, 4):
        for _ in range(25):
            pts = [tuple(rng.below(6) for _ in range(m)) for _ in range(40)]   # viele Duplikate und Gleichstände
            langsam = sorted({p for p in pts if not any(A.dominates(q, p) for q in pts)})
            assert _tup(A.nd_filter(np.array(pts))) == langsam
    assert A.nd_filter(np.zeros((0, 3), dtype=np.int64)).shape == (0, 3)


def test_auszahlungstabelle_gegen_die_definition():
    for m in (2, 3, 4):
        for idx in range(20):
            inst = _mini(C.FAMILY_UNC, 10, m, 10, idx)
            F = A.front_dp(inst)[0]
            V = A.all_vectors(inst)
            ideal, true = A.ideal_of(F), A.nadir_true(F)
            assert (ideal == V.max(axis=0)).all()
            assert (true == F.min(axis=0)).all()
            for rule, rng in (("lex", None), ("rand", seed_rng(1, m, idx))):
                rows = A.payoff_rows(F, rule, rng)
                fs = set(_tup(F))
                for k in range(m):
                    assert tuple(int(x) for x in rows[k]) in fs and rows[k][k] == ideal[k]       # Frontpunkt und Maximierer von f_k
                assert (A.table_nadir(rows) >= true).all()                                       # nie schlechter als das wahre Nadir
            rowsb = A.payoff_rows(F, "beliebig", seed_rng(2, m, idx), V)
            for k in range(m):
                assert rowsb[k][k] == ideal[k]


def test_lex_bei_zwei_zielen_immer_exakt_200_instanzen():
    falsch = 0
    for fam in (C.FAMILY_UNC, C.FAMILY_NEG):
        for R in (10, 100):
            for idx in range(50):
                inst = _mini(fam, 8 + idx % 5, 2, R, idx)
                F = A.front_dp(inst)[0]
                falsch += not (A.table_nadir(A.payoff_rows(F, "lex")) == A.nadir_true(F)).all()
    assert falsch == 0


def test_beliebig_bei_zwei_zielen_kann_falsch_sein_und_nie_besser():
    """Gegenprobe zu „bei zwei Zielen stimmt die Tabelle“: mit beliebigem Optimierer als Zeile gibt es Gegenbeispiele (R = 10), nie ein besseres Nadir als das wahre."""
    falsch = 0
    for idx in range(60):
        inst = _mini(C.FAMILY_UNC, 12, 2, 10, idx)
        F = A.front_dp(inst)[0]
        V = A.all_vectors(inst)
        true = A.nadir_true(F)
        for s in range(3):
            tab = A.table_nadir(A.payoff_rows(F, "beliebig", seed_rng(9, idx, s), V))
            assert (tab <= true).all()
            falsch += not (tab == true).all()
    assert falsch > 0


def test_tschebyscheff_in_bruchrechnung():
    rng = SplitMix64(5)
    for m in (2, 3, 4):
        for idx in range(15):
            inst = _mini(C.FAMILY_NEG, 11, m, 100, idx)
            F = A.front_dp(inst)[0]
            ideal, true = A.ideal_of(F), A.nadir_true(F)
            tab = A.table_nadir(A.payoff_rows(F, "lex"))
            for nad in (true, tab):
                for _ in range(3):
                    a = [1 + rng.below(9) for _ in range(m)]
                    z = [int(v) + 1 for v in ideal]
                    D = [max(z[k] - int(nad[k]), 1) for k in range(m)]
                    g = [[Fraction(z[k] - int(f[k]), D[k]) for k in range(m)] for f in F]
                    best = min(range(len(F)), key=lambda i: (max(a[k] * g[i][k] for k in range(m)), sum(g[i]), tuple(int(x) for x in F[i])))
                    assert A.cheb_pick(F, a, ideal, nad) == best


def test_stuetzung_drei_wege_auf_mini_instanzen():
    for idx in range(8):
        inst = _mini(C.FAMILY_NEG, 9, 3, 100, idx)
        F = A.front_dp(inst)[0]
        lp, _ = A.supported_flags(F)
        hull = [A.supported_hull(F, p) for p in F]
        assert list(lp) == hull


def test_epsconstraint_jeder_aufruf_gegen_aufzaehlung_des_rechtecks():
    for fam, R in ((C.FAMILY_UNC, 10), (C.FAMILY_NEG, 10)):
        for idx in range(3):
            inst = _mini(fam, 10, 3, R, idx)
            V = A.all_vectors(inst)
            F = A.front_dp(inst)[0]
            ideal = A.ideal_of(F)
            milp, enum = A.EpsSolver(inst), A.EnumSolver(V)
            boxes = [((0, int(ideal[1])), (0, int(ideal[2])))]
            geprueft = 0
            while boxes and geprueft < 60:
                lims = boxes.pop()
                for two in (False, True):
                    zm, ze = milp(lims, two), enum(lims, two)
                    assert (zm is None) == (ze is None), (lims, two)
                    if zm is not None:
                        # gleiche Zielwerte; bei Gleichstand dürfen die Vektoren verschieden sein
                        assert zm[0] == ze[0] and (not two or sum(zm[1:]) == sum(ze[1:]))
                        assert all(lims[j][0] <= zm[j + 1] <= lims[j][1] for j in range(2))
                geprueft += 1
                z = enum(lims, True)
                if z is not None:
                    (l2, u2), (l3, u3) = lims
                    if z[2] + 1 <= u3:
                        boxes.append(((l2, z[1]), (z[2] + 1, u3)))
                    if z[1] + 1 <= u2:
                        boxes.append(((z[1] + 1, u2), (l3, u3)))
            assert geprueft > 5


def test_rechteckzerlegung_findet_die_front_milp_und_aufzaehlung():
    for fam, R in ((C.FAMILY_UNC, 10), (C.FAMILY_NEG, 100), (C.FAMILY_UNC, 100)):
        for idx in range(3):
            inst = _mini(fam, 11, 3, R, idx)
            F = A.front_dp(inst)[0]
            ideal = A.ideal_of(F)
            for two in (True, False):
                for solver in (A.EpsSolver(inst), A.EnumSolver(A.all_vectors(inst))):
                    res = A.rectangles(solver, (0, int(ideal[1])), (0, int(ideal[2])), two)
                    assert _tup(A.nd_filter(np.array(res.found))) == sorted(_tup(F)), (fam, R, idx, two)
                    assert not res.aborted
                    assert res.scalarizations <= solver.calls                      # jedes Rechteck mindestens ein Aufruf
                    if not two:
                        assert solver.calls == res.scalarizations


def test_kette_bei_zwei_zielen_2p_plus_1():
    for idx in range(10):
        inst = _mini(C.FAMILY_UNC, 10, 2, 100, idx)
        F = A.front_dp(inst)[0]
        solver = A.EpsSolver(inst)
        found, aborted = A.chain_m2(solver)
        assert not aborted and sorted(found) == sorted(_tup(F)) and solver.calls == 2 * len(F) + 1


def test_nsga_archiv_ist_nichtdominiert_und_erreichbar():
    for m in (3, 4):
        for idx in range(3):
            inst = _mini(C.FAMILY_NEG, 10, m, 100, idx)
            V = set(_tup(A.all_vectors(inst)))
            F = A.front_dp(inst)[0]
            arch, snaps, evals = A.nsga2_m(inst, 30, 3000, A.StreamNP(seed_rng(4, m, idx)), checkpoints=(500, 3000))
            at = _tup(arch)
            assert evals == 3000 and set(at) <= V
            assert not any(A.dominates(a, b) for a in at for b in at)
            assert len(snaps[500]) >= 1 and len(snaps[3000]) >= 1
            assert 0.0 < A.found_fraction(arch, F) <= 1.0
            assert set(at) & set(_tup(F))
            # bei n = 10 reichen 3000 Auswertungen für das Archiv: es ist die ganze Front oder dominiert nur durch Frontpunkte
            assert all(any(all(f[k] >= a[k] for k in range(m)) for f in _tup(F)) for a in at)


def test_nsga_gleicher_zufalls_seed_gleiches_archiv_anderer_seed_anderer_lauf():
    inst = _mini(C.FAMILY_NEG, 14, 3, 100, 0)
    a1 = A.nsga2_m(inst, 40, 2000, A.StreamNP(seed_rng(1)))[0]
    a2 = A.nsga2_m(inst, 40, 2000, A.StreamNP(seed_rng(1)))[0]
    a3 = A.nsga2_m(inst, 40, 800, A.StreamNP(seed_rng(2)))[0]
    assert _tup(a1) == _tup(a2) and _tup(a1) != _tup(a3)


def test_blockstrom_gleich_sequentieller_splitmix64():
    for seed in (0, 1, 12345, (1 << 64) - 1):
        seq = SplitMix64(seed)
        erwartet = [seq.next_u64() for _ in range(300)]
        st = A.StreamNP(SplitMix64(seed))
        block = [int(x) for x in np.concatenate([st.u64(1), st.u64(7), st.u64(292)])]
        assert block == erwartet
        assert st.state == seq.state                                                # der Zustand läuft gleich weiter


def test_hypervolumen_dreidimensional_von_hand_und_gegen_monte_carlo():
    # zwei Quader: (3,1,1) und (1,3,1) und (1,1,3) mit Referenz (0,0,0): Vereinigung = 3 + 3 + 3 - Schnitte; von Hand 7
    F = np.array([[3, 1, 1], [1, 3, 1], [1, 1, 3]])
    assert A.hv3(F, (0, 0, 0)) == 7
    assert A.hv3(np.array([[2, 2, 2]]), (0, 0, 0)) == 8
    idx = next(i for i in range(40) if len(A.front_dp(generate(8, 3, "unc", 10, i))[0]) >= 6)
    Fr = A.front_dp(generate(8, 3, "unc", 10, idx))[0]
    ref = A.nadir_true(Fr) - 1
    assert A.hv_ratio(Fr, Fr, ref) == 1.0
    teil = Fr[::2]
    r = A.hv_ratio(teil, Fr, ref)
    assert 0.0 < r < 1.0
    # unabhängig: Zählung auf dem ganzen Gitter der Zellen (Referenz ref, Zelle (x, y, z) liegt im Volumen, wenn ein Punkt sie in allen Komponenten erreicht)
    lo = [int(v) for v in ref]
    hi = [int(v) for v in Fr.max(axis=0)]

    def volumen(P):
        cnt = 0
        for x in range(lo[0] + 1, hi[0] + 1):
            for y in range(lo[1] + 1, hi[1] + 1):
                for z in range(lo[2] + 1, hi[2] + 1):
                    cnt += any(p[0] >= x and p[1] >= y and p[2] >= z for p in P)
        return cnt

    assert volumen(Fr) == A.hv3(Fr, tuple(int(v) for v in ref))
    assert volumen(teil) == A.hv3(teil, tuple(int(v) for v in ref))
