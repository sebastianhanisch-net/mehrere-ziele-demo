"""Verdikte und kleine Auswerte-Einheiten an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Schwelle und jede im Text genannte Zahl steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Zufalls-Seeds; jede Auswerte-Einheit hat ein Mini-Beispiel mit von Hand gerechnetem Ergebnis."""

import math

import numpy as np
import pytest

import mzd_algorithm as A
import mzd_constants as C
import mzd_evaluation as ev


# --- E1 ------------------------------------------------------------------------------------------------------------------------------------
def test_nadir_verdict_wrong_with_too_small_span():
    kind, text = ev.verdict_nadir(3, 28, 30, 0.1234, "lex")
    assert kind == "warning"
    assert text == "Bei m = 3 ist die Tabelle in 28 von 30 Instanzen falsch, die Spanne zwischen Ideal und Nadir im Mittel 12,3 % zu klein (Regel lex)."


def test_nadir_verdict_boundary_zero_deviation_still_reads_too_small():
    kind, text = ev.verdict_nadir(3, 1, 30, 0.0, "rand")
    assert kind == "warning" and "0,0 % zu klein" in text and "1 von 30" in text


def test_nadir_verdict_negative_deviation_means_table_worse_than_true():
    kind, text = ev.verdict_nadir(2, 9, 30, -0.0567, "beliebig")
    assert kind == "warning" and "um 5,7 % der Spanne schlechter als das wahre" in text and "(Regel beliebig)" in text


def test_nadir_verdict_no_error_two_goals_and_other_cases():
    kind, text = ev.verdict_nadir(2, 0, 30, 0.0, "lex")
    assert kind == "success" and "allen 30 Instanzen" in text and "zu erwarten" in text
    kind, text = ev.verdict_nadir(3, 0, 30, 0.0, "lex")
    assert kind == "success" and "allen 30 Instanzen" in text and "zu erwarten" not in text      # der Satz „zu erwarten“ gilt nur bei zwei Zielen
    kind, text = ev.verdict_nadir(2, 0, 30, 0.0, "beliebig")
    assert kind == "success" and "zu erwarten" not in text                                         # nicht bei der Regel beliebig


def test_nadir_verdict_single_instance_says_nothing_about_others():
    kind, text = ev.verdict_nadir(3, 1, 1, 0.2, "lex")
    assert kind == "warning" and text.startswith("In dieser Instanz ist die Tabelle falsch") and "von 1" not in text
    kind, text = ev.verdict_nadir(3, 0, 1, 0.0, "lex")
    assert kind == "success" and "einzelne Instanz sagt nichts über andere" in text


def test_cheb_verdict():
    kind, text = ev.verdict_cheb(0, 750)
    assert kind == "success" and "allen 750" in text
    kind, text = ev.verdict_cheb(19, 750)
    assert kind == "warning" and "19 von 750" in text and "2,5 %" in text and "ob einen schlechteren, ist nicht gemessen" in text


# --- E2 ------------------------------------------------------------------------------------------------------------------------------------
def test_step_z_by_hand():
    # Differenz 0,1; SE_a² = SE_b² = 0,01/30 → √(0,02/30) = 0,025820 → z = 3,873
    assert ev.step_z(0.4, 0.1, 0.5, 0.1, 30) == pytest.approx(0.1 / math.sqrt(0.02 / 30))
    assert ev.step_z(0.5, 0.1, 0.4, 0.1, 30) == pytest.approx(-3.873, abs=1e-3)
    assert ev.step_z(0.3, 0.0, 0.3, 0.0, 30) == 0.0
    assert ev.step_z(0.3, 0.0, 0.4, 0.0, 30) == math.inf and ev.step_z(0.4, 0.0, 0.3, 0.0, 30) == -math.inf


def test_growth_verdict_threshold_two_is_clear():
    _, t = ev.verdict_growth("Zelle", 0.1234, 2.0, 0.05, 1.99)
    assert "von m = 2 auf 3 um 0,123 (z = 2,0, steigt klar)" in t
    assert "von 3 auf 4 um 0,050 (z = 2,0, nicht unterscheidbar)" in t        # 1,99 rundet im Text auf 2,0, bleibt aber unter der Schwelle
    _, t = ev.verdict_growth("Zelle", -0.05, -2.0, -0.01, -1.0)
    assert "fällt klar" in t and "(z = -1,0, nicht unterscheidbar)" in t and t.startswith("Zelle:")


# --- E3 ------------------------------------------------------------------------------------------------------------------------------------
def test_stair_verdict():
    kind, text = ev.verdict_stair(0.25, 40, 3)
    assert kind == "info" and "höchstens 25,0 % der 40 Frontpunkte" in text
    assert "alle 12 Punkte" in ev.verdict_stair(1.0, 12, 2)[1]


def test_select_points_rules():
    F = np.array([[i, 100 - i, 5] for i in range(50)])
    assert np.array_equal(ev.select_points(F, 60, C.SELECTIONS[0], 1), F)            # unter der Obergrenze: alles
    top = ev.select_points(F, 5, C.SELECTIONS[1], 1)
    assert top[:, 0].tolist() == [49, 48, 47, 46, 45]
    s1, s1b, s2 = (ev.select_points(F, 10, C.SELECTIONS[0], seed) for seed in (1, 1, 2))
    assert len(s1) == 10 and np.array_equal(s1, s1b) and not np.array_equal(s1, s2)
    assert {tuple(r) for r in s1} <= {tuple(r) for r in F}


def test_projection_summary_of_the_hand_instance(hand_front):
    ps = ev.projection_summary(hand_front)
    assert sorted(p["dominated_share"] for p in ps["pairs"]) == pytest.approx([0.6, 0.6, 0.7])
    assert sorted(p["distinct"] for p in ps["pairs"]) == [3, 4, 4] and ps["stair_max"] == pytest.approx(0.4)


# --- E4 ------------------------------------------------------------------------------------------------------------------------------------
def test_cost_verdict_names_counter_denominator_and_method():
    kind, text = ev.verdict_cost("K2", 78, 13, None, "K2 bei m = 3, n = 18")
    assert kind == "info" and text.startswith("K2 bei m = 3, n = 18: 78 Löser-Aufrufe ÷ 13 Frontpunkte = 6,00 je Frontpunkt.")
    assert "je Instanz" not in text
    _, text = ev.verdict_cost("K2", 78, 13, (2.5, 10.0), "x")
    assert "(je Instanz 2,5 bis 10,0)" in text
    kind, text = ev.verdict_cost("K2", 5, 0, None, "x")
    assert kind == "warning" and "Kein Frontpunkt" in text


def test_run_e4_on_the_hand_instance(hand, hand_front):
    r2 = ev.run_e4(hand, hand_front, "K2", 0)
    assert (r2["P"], r2["calls"], r2["scal"], r2["infeasible"], r2["front_found"], r2["front_complete"], r2["aborted"]) == (10, 26, 16, 6, 10, True, False)
    r1 = ev.run_e4(hand, hand_front, "K1", 0)
    assert (r1["calls"], r1["scal"], r1["infeasible"], r1["front_complete"]) == (16, 16, 6, True)
    rg = ev.run_e4(hand, hand_front, "Raster", 3)
    assert rg["scal"] == 9 and not rg["front_complete"] and rg["outside_front"] == 0
    ch = ev.run_chain_m2(hand)
    assert (ch["P"], ch["calls"], ch["found"], ch["complete"]) == (3, 7, 3, True)


def test_run_e4_deadline_in_the_past_aborts_and_says_so(hand, hand_front):
    r = ev.run_e4(hand, hand_front, "K2", 0, deadline=-1.0)
    assert r["aborted"] and not r["front_complete"]


# --- E5 ------------------------------------------------------------------------------------------------------------------------------------
def test_evolution_verdict_text():
    kind, text = ev.verdict_evolution(3, 18, 20000, 0.9, 50, 0.9987)
    assert kind == "info"
    assert "Bei 3 Zielen, n = 18, 20000 Auswertungen findet NSGA-II 45,0 der 50 Frontpunkte (90,0 %)" in text and "Hypervolumen-Verhältnis ist 0,9987" in text
    assert "wird nicht gemacht" in text


def test_front_groups_by_hand():
    F = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10], [4, 3, 3], [3, 4, 3], [3, 3, 4]])
    g = ev.front_groups(F)
    assert g["extreme"].tolist() == [True, True, True, False, False, False]
    assert g["mitte"].tolist() == [False, False, False, True, True, False]     # unteres Drittel: zwei der drei ausgeglichenen Punkte (stabile Ordnung bei Gleichstand)
    assert g["rand"].sum() == 2 and g["rand"][:3].sum() == 2
    assert not (g["mitte"] & g["rand"]).any()


def test_run_e5_one_reports_consistent_counts(hand, hand_front):
    r = ev.run_e5_one(hand, hand_front, 20, (200, 1000), (1, 2, 3))
    for b in ("200", "1000"):
        d = r["budgets"][b]
        assert d["P"] == 10 and 0 <= d["found"] <= 10 and 0.0 <= d["hv"] <= 1.0 + 1e-12
        assert d["full"] == (d["found"] == 10)
        assert sum(t for _, t in d["groups"].values()) >= 10          # Extrempunkte und Drittel überlappen sich nicht vollständig, mindestens alle Punkte sind in einer Gruppe
        assert all(0 <= f <= t for f, t in d["groups"].values())
    assert r["budgets"]["1000"]["found"] >= r["budgets"]["200"]["found"]     # derselbe Lauf, das Archiv wächst nur


# --- Aggregation ---------------------------------------------------------------------------------------------------------------------------
def test_aggregate_by_hand():
    recs = [
        {"size": 4, "wrong": {"lex": 1}, "dev": {"lex": [0.0, 0.5, 0.25]}, "cheb_diff": {"lex": 3}, "unsup_share": 0.0, "proj_dominated": 0.5, "stair_share_mean": 0.5, "stair_share_max": 0.75},
        {"size": 6, "wrong": {"lex": 0}, "dev": {"lex": []}, "cheb_diff": {"lex": 0}, "unsup_share": 0.5, "proj_dominated": 0.25, "stair_share_mean": 0.25, "stair_share_max": 0.5},
    ]
    a = ev.aggregate(recs, ("lex", "rand"))
    assert a["N"] == 2 and a["size_mean"] == 5.0 and a["size_max"] == 6 and a["size_min"] == 4
    assert set(a["rules"]) == {"lex"}                                              # eine Regel ohne Datensatz fehlt, statt zu raten
    r = a["rules"]["lex"]
    assert (r["wrong"], r["cheb_diff"], r["cheb_pairs"]) == (1, 3, 2 * C.N_WEIGHTS)
    assert r["dev_mean"] == pytest.approx(0.25) and r["dev_max"] == 0.5
    assert a["unsup_mean"] == 0.25 and a["unsup_none"] == 1 and a["unsup_sd"] == pytest.approx(math.sqrt(0.125))
    assert a["stair_share_max"] == 0.75 and a["proj_dominated_mean"] == 0.375


def test_instance_record_of_the_hand_instance(hand):
    rec = ev.record_of(hand, (5, 3, ev.FAM_ID["hand"], 0, 0), with_support=True)
    assert rec["size"] == 10 and rec["wrong"]["lex"] == 1
    assert rec["dev"]["lex"] == pytest.approx([2 / 12, 2 / 12, 0.0], abs=1e-5)      # Tabelle (4,4,2), wahr (2,2,2), Ideal (14,14,12)
    assert rec["unsup_share"] == pytest.approx(0.3)
    assert rec["proj_dominated"] == pytest.approx((0.7 + 0.6 + 0.6) / 3)


def test_frozen_functions_exist_without_the_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "_FROZEN_PATH", tmp_path / "fehlt.json")
    ev.load_frozen.cache_clear()
    try:
        assert ev.load_frozen() == {"meta": {}, "grid": {}, "e4": {}, "e5": {}}
        assert ev.frozen_cell(18, 3, "unc", 100) is None
    finally:
        ev.load_frozen.cache_clear()
