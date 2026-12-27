"""Aussagen der README und der App: jede Zahl wird aus `mzd_frozen.json` neu gerechnet und muss wörtlich in der README stehen (DEMO-PLAYBOOK §4, §11a).

* Die Tabellen der README erzeugt `mzd_evaluation.readme_*_table()`; der Test prüft, dass sie wörtlich dort stehen.
* Gegenfälle stehen neben den Befunden und sind hier einzeln belegt: `beliebig` für „die Tabelle stimmt bei zwei Zielen“, positiv korreliert für „die Front ist groß“,
  negativ korreliert mit Werten bis 100 für „der Anteil steigt“.
* Keine Laufzeitschwellen: Löser und Evolution nur als Zähler und Anteile, die Stichprobenprüfung (`--check`) mit Bändern.
* Die Statistik der App (30 feste Instanzen je Zelle) und die eingefrorene Datei sind dieselbe Rechnung: eine Zelle der Datei wird live nachgerechnet."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mzd_constants as C
import mzd_evaluation as ev

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
FZ = ev.load_frozen()
S = ev.frozen_summary()


def de(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return de(100 * x, d) + " %"


def cells_of(pred):
    out = {}
    for key, recs in FZ["grid"].items():
        n, m, fam, R = key.split("|")
        k = (int(n), int(m), fam, int(R))
        if pred(*k):
            out[k] = recs
    return out


def agg(k):
    return ev.frozen_cell(*k)


# --- Aufbau der Datei ----------------------------------------------------------------------------------------------------------------------
def test_frozen_file_has_every_cell_with_thirty_instances():
    assert FZ["meta"]["ninst"] == C.NINST == 30 and FZ["meta"]["n_weights"] == C.N_WEIGHTS and FZ["meta"]["weight_res"] == C.WEIGHT_RES
    erwartet = {f"{n}|{m}|{fam}|{R}" for n in C.E2_N_FROZEN for m in (2, 3, 4) for fam, R in ev.FAM_R_ORDER} | {f"18|{m}|pos|{R}" for m in (2, 3, 4) for R in (10, 100)}
    assert set(FZ["grid"]) == erwartet and len(erwartet) == 54
    assert all(len(recs) == 30 for recs in FZ["grid"].values())
    assert set(FZ["e4"]) == {"unc|10", "neg|10", "unc|100", "neg|100"}
    assert set(FZ["e5"]) == {f"{n}|{m}|{f}" for n in (18, 22) for f in ("unc", "neg") for m in (3, 4)}
    assert all(len(runs) == 50 for runs in FZ["e5"].values())


def test_support_only_up_to_n22():
    for k, recs in cells_of(lambda n, m, f, R: True).items():
        assert ("unsup_share" in recs[0]) == (k[0] <= 22), k


def test_tables_stand_verbatim_in_the_readme():
    for name in ("nadir", "size", "support", "e4", "e5", "e5_groups"):
        table = getattr(ev, f"readme_{name}_table")()
        assert table in README.replace("\r\n", "\n"), name


def test_a_frozen_cell_equals_a_live_recomputation_of_the_same_instances():
    """Die App rechnet 30 feste Instanzen live; die Datei ist dieselbe Rechnung: eine Zelle (n = 12, m = 3) wird komplett nachgerechnet."""
    live = [ev.instance_record(12, 3, "neg", 10, i, with_beliebig=True, with_support=True) for i in range(30)]
    for a, b in zip(live, FZ["grid"]["12|3|neg|10"]):
        assert a["size"] == b["size"] and a["wrong"] == b["wrong"] and a["cheb_diff"] == b["cheb_diff"] and a["dev"] == b["dev"]
        assert abs(a["unsup_share"] - b["unsup_share"]) < 1e-6 and a["proj_dominated"] == b["proj_dominated"]
    assert ev.aggregate(live, ("lex", "rand", "beliebig"))["rules"] == ev.frozen_cell(12, 3, "neg", 10)["rules"]


# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------
def test_two_goals_the_table_is_right_in_every_cell():
    z2 = cells_of(lambda n, m, f, R: m == 2 and f in ("unc", "neg"))
    assert len(z2) == 16
    for k, recs in z2.items():
        a = agg(k)
        assert a["rules"]["lex"]["wrong"] == 0 and a["rules"]["rand"]["wrong"] == 0 and a["rules"]["lex"]["cheb_diff"] == 0 and a["rules"]["rand"]["cheb_diff"] == 0, k
    assert "in allen 16 Zellen mit m = 2" in README and "in 0 von 30 Instanzen falsch" in README and "in 0 von 750 Paaren" in README
    assert S["m2_lex_wrong_max"] == S["m2_rand_wrong_max"] == S["m2_cheb_diff_max"] == 0


def test_three_and_four_goals_table_wrong_ranges():
    assert S["n_cells_big"] == 24
    lo, hi = S["m34_n18_wrong"]
    assert f"in {lo} bis {hi} von 30 Instanzen, in den 8 Zellen mit n = 12 in {S['m34_n12_wrong'][0]} bis {S['m34_n12_wrong'][1]} von 30" in README
    assert (lo, hi) == (23, 30) and S["m34_n12_wrong"] == (18, 30)
    # jede Zelle mit m >= 3 und n >= 12 ist in mindestens 18 von 30 falsch: auch die Kernaussage der App-Einleitung („in vielen Instanzen“)
    assert all(agg(k)["rules"]["lex"]["wrong"] >= 18 for k in cells_of(lambda n, m, f, R: m >= 3 and f in ("unc", "neg")))
    a, b = S["m34_n18_dev_mean"]
    assert f"im Mittel {pct(a)} bis {pct(b)} zu klein" in README and f"{pct(S['m34_n18_dev_max'])}" in README
    assert f"{pct(S['m34_n18_dev_max'])} bei n ≥ 18 ({pct(S['m34_n12_dev_max'])} bei n = 12)" in README and S["m34_n12_dev_max"] > S["m34_n18_dev_max"]
    c, d = S["m34_n18_cheb"]
    assert f"in {pct(c)} bis {pct(d)} der 750 Paare" in README
    e, f = S["m34_n12_cheb"]
    assert f"in {pct(e)} bis {pct(f)} (m ≥ 3, n = 12)" in README


def test_table_is_never_worse_than_true_nadir_with_front_point_rows():
    for k, recs in cells_of(lambda n, m, f, R: f in ("unc", "neg", "pos")).items():
        for r in recs:
            for rule in ("lex", "rand"):
                assert min(r["dev"][rule], default=0.0) >= 0.0, (k, rule)


def test_counter_case_arbitrary_optimiser_is_wrong_at_two_goals_and_never_better():
    b = S["beliebig_m2"]
    assert set(b) == {f"{n}|{f}|{R}" for n in (12, 18) for f, R in ev.FAM_R_ORDER}
    assert all(v > 0 for v in b.values())                                                       # in jeder der acht Zellen mindestens eine falsche Tabelle
    o12 = " / ".join(str(b[f"12|{f}|{R}"]) for f, R in ev.FAM_R_ORDER)
    o18 = " / ".join(str(b[f"18|{f}|{R}"]) for f, R in ev.FAM_R_ORDER)
    assert f"bei n = 12 in {o12} und bei n = 18 in {o18}" in README
    for k, recs in cells_of(lambda n, m, f, R: m == 2 and f in ("unc", "neg") and n in (12, 18)).items():
        assert all(max(r["dev"]["beliebig"], default=0.0) <= 0.0 for r in recs), k              # nie besser als das wahre Nadir
    # und die Regeln unterscheiden sich: lex, rand und beliebig weichen irgendwo voneinander ab
    assert any(agg(k)["rules"]["rand"]["wrong"] != agg(k)["rules"]["lex"]["wrong"] for k in cells_of(lambda n, m, f, R: m >= 3 and f in ("unc", "neg")))


def test_counter_case_positive_correlation():
    pos = {k: agg(k) for k in cells_of(lambda n, m, f, R: f == "pos")}
    assert len(pos) == 6
    sizes = [a["size_mean"] for a in pos.values()]
    assert f"(Mittel {de(min(sizes))} bis {de(max(sizes))} Punkte)" in README and f"die Front bleibt bei {de(min(sizes))} bis {de(max(sizes))} Punkten im Mittel klein" in README
    w = {(m, R): pos[(18, m, "pos", R)]["rules"]["lex"]["wrong"] for m in (2, 3, 4) for R in (10, 100)}
    assert (w[(2, 10)], w[(2, 100)], w[(3, 10)], w[(3, 100)], w[(4, 10)], w[(4, 100)]) == (0, 0, 0, 1, 2, 10)
    assert "bei m = 3 in 0 und 1, bei m = 4 in 2 und 10" in README
    # Gegenprobe zur Frontgröße: positiv korreliert hat kleine Fronten, negativ korreliert (gleiches n, R, m) deutlich größere
    for m in (3, 4):
        assert pos[(18, m, "pos", 100)]["size_mean"] * 10 < agg((18, m, "neg", 100))["size_mean"]


def test_preset_help_texts_state_only_measured_things():
    """Die Hilfetexte der Presets nennen Zahlen und Aussagen über die Zellen; jede wird hier an der Datei belegt."""
    h = C.PRESET_HELP
    unc = agg((18, 3, "unc", 100))
    assert unc["rules"]["lex"]["wrong"] >= 27 and "in fast allen der 30 Instanzen" in h["Drei Ziele, Nadir falsch"]          # 28 von 30
    assert agg((18, 2, "unc", 100))["rules"]["lex"]["wrong"] == 0 and "in allen 30 Instanzen" in h["Zwei Ziele: die Tabelle stimmt"]
    big = agg((22, 4, "neg", 100))
    assert f"im Mittel {de(big['size_mean'])} Punkte (30 Instanzen" in h["Vier Ziele, große Front"] and big["size_mean"] > 400
    assert big["stair_share_mean"] < 0.5                                                                                         # „nur einen Teil“
    ar = agg((12, 2, "unc", 10))
    assert ar["rules"]["beliebig"]["wrong"] > 0 and "Gleichstände machen die Tabelle auch bei zwei Zielen falsch" in h["Beliebige Wahl bei Gleichstand"]
    assert "zehn Frontpunkte" in h["Handinstanz"] and "(2, 2, 2)" in h["Handinstanz"] and "(4, 4, 2)" in h["Handinstanz"]


# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------
def test_front_growth_ratios_and_thresholds():
    lo3, hi3 = S["front_ratio_n30_m3"]
    lo4, hi4 = S["front_ratio_n30_m4"]
    assert f"bei drei Zielen im Mittel das {de(lo3)}- bis {de(hi3)}-Fache" in README and f"bei vier Zielen das {de(lo4)}- bis {de(hi4)}-Fache" in README
    lo3b, hi3b = S["front_ratio_n12_m3"]
    lo4b, hi4b = S["front_ratio_n12_m4"]
    assert f"bei n = 12 das {de(lo3b)}- bis {de(hi3b)}-Fache und {de(lo4b)}- bis {de(hi4b)}-Fache" in README
    biggest = max(r["size"] for recs in cells_of(lambda n, m, f, R: f in ("unc", "neg")).values() for r in recs)
    assert biggest == 5591 and "Größte gemessene Front: 5591 Punkte (negativ korreliert, Werte bis 100, n = 30, m = 4)" in README
    assert max(r["size"] for r in FZ["grid"]["30|4|neg|100"]) == biggest
    t30, t22 = S["sizes_n30"], S["sizes_n_le_22"]
    assert (t30["N"], t30["gt100"], t30["gt500"], t30["gt2000"], t30["gt5000"]) == (240, 180, 56, 10, 2)
    assert (t22["N"], t22["gt100"], t22["gt500"], t22["gt2000"], t22["gt5000"]) == (720, 166, 15, 1, 0)
    assert f"haben {t30['gt100']} mehr als 100, {t30['gt500']} mehr als 500, {t30['gt2000']} mehr als 2000 und {t30['gt5000']} mehr als 5000 Punkte; bei n ≤ 22 (720 Instanzen) {t22['gt100']}, {t22['gt500']}, {t22['gt2000']} und {t22['gt5000']}" in README


def test_unsupported_share_steps_counts_and_counter_cases():
    st = S["steps"]
    assert (st["cells"], st["total"], st["up_clear"], st["unclear"], st["down_clear"], st["m23_clear"], st["m34_clear"], st["both_clear"]) == (12, 24, 13, 11, 0, 10, 3, 3)
    assert (f"in {st['m23_clear']} von 12 Zellen klar (z ≥ 2), von m = 3 → 4 in {st['m34_clear']} von 12; insgesamt {st['up_clear']} von {st['total']} Schritten steigen klar, "
            f"{st['unclear']} sind nicht unterscheidbar (|z| < 2), keiner fällt klar; beide Schritte steigen klar in {st['both_clear']} von 12 Zellen") in README
    t = S["step_table"]
    # Gegenfälle: negativ korreliert, Werte bis 100, n = 12 und 18
    for n in (12, 18):
        m2, m3, m4 = t[f"{n}|neg|100"]["means"]
        assert f"n = {n} ({de(m2, 3)} / {de(m3, 3)} / {de(m4, 3)}" in README
    assert abs(t["12|neg|100"]["z"][0]) < 2 and abs(t["12|neg|100"]["z"][1]) < 2           # n = 12: flach
    assert t["18|neg|100"]["z"][0] >= 2 and -2 < t["18|neg|100"]["z"][1] < 0               # n = 18: Schritt 3 → 4 fällt, aber nicht unterscheidbar
    nn = S["no_unsup_n18"]
    assert nn == {"m2": [16, 240], "m3": [2, 240], "m4": [1, 240]}
    assert "16 von 240 bei m = 2, 2 von 240 bei m = 3, 1 von 240 bei m = 4" in README
    # die Zahl der Zellen mit dem Anteil in jeder Zelle liegt zwischen 0 und 1; bei n = 30 gibt es keine Stützung (nicht gemessen)
    assert all("unsup_mean" not in agg(k) for k in cells_of(lambda n, m, f, R: n == 30))


# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------
def test_projection_and_stair_ranges():
    for m in (3, 4):
        d1, d2 = S[f"proj_dom_m{m}"]
        s1, s2 = S[f"stair_m{m}"]
        assert f"{pct(d1)} bis {pct(d2)}" in README and f"{pct(s1)} bis {pct(s2)}" in README
    assert S["stair_m3"][1] < 0.4 and S["stair_m4"][1] < 0.21 and S["proj_dom_m3"][0] > 0.6 and S["proj_dom_m4"][0] > 0.79


# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------
def _e4(key, meth):
    return FZ["e4"][key][meth]


def test_e4_counts_are_consistent_and_every_answer_checked():
    for key, cell in FZ["e4"].items():
        for meth in ("K2", "K1"):
            for r in cell[meth]:
                assert r["front_complete"] and not r["aborted"] and r["front_found"] == r["P"], (key, meth)
                assert r["calls"] >= r["scal"] and r["infeasible"] <= r["scal"] and r["returned"] >= r["P"] and r["outside_front"] == r["returned_distinct"] - r["P"]
            if meth == "K1":
                assert all(r["calls"] == r["scal"] for r in cell["K1"])                       # einstufig: ein Aufruf je Skalarisierung
        for meth in [k for k in cell if k.startswith("G")]:
            assert all(r["outside_front"] == 0 and not r["front_complete"] and r["front_found"] < r["P"] for r in cell[meth]), (key, meth)
        for r in cell["chain"]:
            assert r["complete"] and r["calls"] == 2 * r["P"] + 1                               # Kette bei m = 2: (2P + 1)


def test_e4_k1_is_cheaper_than_k2_on_the_same_instances_but_returns_more_outside_the_front():
    mehr = 0
    for key, cell in FZ["e4"].items():
        n1 = len(cell["K1"])
        k2 = cell["K2"][:n1]
        c2, c1 = sum(r["calls"] for r in k2), sum(r["calls"] for r in cell["K1"])
        assert c1 < c2, key
        o1, o2 = sum(r["outside_front"] for r in cell["K1"]), sum(r["outside_front"] for r in k2)
        assert o1 >= o2, key
        mehr += o1 > o2
        if key == "unc|100":
            assert o1 == o2 == 262                                                              # der Gegenfall steht in der README
    # je Instanz: K1 ist in 15 von 18 Paaren billiger (Summe über die Zellen 6 + 6 + 3 + 3)
    paare = [(a["calls"], b["calls"]) for cell in FZ["e4"].values() for a, b in zip(cell["K1"], cell["K2"][:len(cell["K1"])])]
    assert len(paare) == 18 and sum(c1 < c2 for c1, c2 in paare) == 15
    assert "je Instanz in 15 von 18 Fällen" in README
    assert mehr == 3 and "in drei der vier Zellen mehr Rückgaben außerhalb der Front (in der Zelle unkorreliert, Werte bis 100: gleich viele, 262)" in README


def test_e4_k2_costs_more_per_point_than_the_chain_at_two_goals():
    for key, cell in FZ["e4"].items():
        n_ch = len(cell["chain"])
        k2 = sum(r["calls"] for r in cell["K2"]) / sum(r["P"] for r in cell["K2"])
        ch = sum(r["calls"] for r in cell["chain"]) / sum(r["P"] for r in cell["chain"])
        assert k2 > 1.5 * ch and 2.0 < ch < 2.4, key
        assert n_ch == len(cell["K2"])


def test_e4_k2_scalarizations_per_front_point_range_in_the_readme():
    werte = [sum(r["scal"] for r in cell["K2"]) / sum(r["P"] for r in cell["K2"]) for cell in FZ["e4"].values()]
    assert len(werte) == 4 and f"in den vier Zellen {de(min(werte))} bis {de(max(werte))} Teilprobleme" in README
    assert min(werte) > 2                                                   # in jeder Zelle mehr als 2 je Frontpunkt


def test_e4_readme_sentences():
    assert "Das feste Raster findet in keiner der gemessenen Zellen die ganze Front" in README
    for key, cell in FZ["e4"].items():
        assert all(not r["front_complete"] for meth in cell if meth.startswith("G") for r in cell[meth])


def test_e4_retries_are_counted_and_recorded():
    n_retry = {key: sum(r.get("retries", 0) for meth in ("K2", "K1") for r in cell[meth]) for key, cell in FZ["e4"].items()}
    assert n_retry == {"unc|10": 0, "neg|10": 0, "unc|100": 2, "neg|100": 0}
    assert "(2 Wiederholungen in der Zelle unkorreliert, Werte bis 100;" in README and "`retries`" in README
    assert all("retries" not in r for key in ("unc|10", "neg|10") for r in FZ["e4"][key]["K2"])   # diese Zellen liefen vor Einführung der Wiederholung (ohne Status 4)


# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------
def test_e5_ranges_and_groups():
    rows = ev.e5_rows()
    assert len(rows) == 8
    m3 = [r["20000"]["found"] for r in rows if r["m"] == 3]
    m4 = [r["20000"]["found"] for r in rows if r["m"] == 4]
    assert f"im Mittel {de(min(m3), 3)} bis {de(max(m3), 3)} der Front bei m = 3 und {de(min(m4), 3)} bis {de(max(m4), 3)} bei m = 4" in README
    full = [r["20000"]["full"] for r in rows]
    assert f"die ganze Front in {min(full)} bis {max(full)} von 50 Läufen je Zelle" in README
    hi = [r["200000"]["found"] for r in rows]
    assert f"bei 200 000 Auswertungen {de(min(hi), 3)} bis {de(max(hi), 3)}" in README
    assert f"im Mittel bei mindestens {de(min(r['20000']['hv'] for r in rows), 4)} und im Minimum bei mindestens {de(min(r['20000']['hvmin'] for r in rows), 4)}" in README
    assert f"Minimum eines einzelnen Laufs: {de(min(r['20000']['min'] for r in rows), 3)} der Front" in README
    # die Hypervolumen-Verhältnisse sind hoch, obwohl Punkte fehlen: das Maß verdeckt
    assert all(r["20000"]["hv"] > 0.997 and r["20000"]["found"] < 0.995 for r in rows)
    # Gruppe mit dem kleinsten Anteil je Zelle: nie die Mitte; sechsmal die Extrempunkte, zweimal der Rand (m = 3, unkorreliert, n = 18 und 22)
    lowest = {}
    for r in rows:
        g = r["20000"]["groups"]
        share = {k: g[k][0] / g[k][1] for k in g}
        lowest[(r["n"], r["m"], r["fam"])] = min(share, key=share.get)
    assert "mitte" not in lowest.values()
    assert sorted(k for k, v in lowest.items() if v == "rand") == [(18, 3, "unc"), (22, 3, "unc")] and sum(v == "extreme" for v in lowest.values()) == 6
    assert "in sechs Zellen sind es die Extrempunkte, in zwei (m = 3, unkorreliert) der Rand" in README
    g = {(r["n"], r["m"], r["fam"]): {k: r["20000"]["groups"][k][0] / r["20000"]["groups"][k][1] for k in r["20000"]["groups"]} for r in rows}
    assert pct(g[(22, 4, "unc")]["extreme"]) == "79,1 %" and pct(g[(22, 4, "unc")]["rand"]) == "79,8 %"
    assert pct(g[(22, 3, "neg")]["mitte"]) == "87,0 %" and pct(g[(22, 3, "neg")]["rand"]) == "89,4 %" and g[(22, 3, "neg")]["mitte"] < g[(22, 3, "neg")]["rand"]
    assert "Bei n = 22, m = 4, unkorreliert liegen Extrempunkte (79,1 %) und Rand (79,8 %) nahe beieinander" in README


def test_e5_counter_case_small_instances_are_nearly_complete():
    r = next(r for r in ev.e5_rows() if (r["n"], r["m"], r["fam"]) == (18, 3, "unc"))
    assert r["20000"]["found"] > 0.99 and r["20000"]["full"] == 42 and "n = 18, m = 3, unkorreliert: 0,994, 42 von 50 Läufen mit ganzer Front" in README


# --- Vergleich mit dem Plan ----------------------------------------------------------------------------------------------------------------
PLAN = {
    "wrong_n18": (25, 30), "wrong_n12": (19, 30), "cheb_n18": (0.18, 0.49), "cheb_n12": (0.151, 0.300), "beliebig_n12": (11, 2, 9, 1), "beliebig_n18": (10, 0, 12, 1),
    "front_neg100_n30": (59.9, 402.8, 1581), "unsup_neg100_n18": (0.725, 0.722, 0.725),
}


def test_comparison_with_the_plan_is_in_the_readme():
    """Vom Plan (Vormessung mit numpy-Zufall) abweichende Werte stehen mit beiden Zahlen in der README (Abschnitt „Befunde und Korrekturen“)."""
    m2, m3, m4 = S["step_table"]["18|neg|100"]["means"]
    assert (m2, m3, m4) != PLAN["unsup_neg100_n18"] and abs(m3 - m2) > 0.05
    assert "0,725 / 0,722 / 0,725 bei n = 18" in README and f"{de(m2, 3)} / {de(m3, 3)} / {de(m4, 3)} bei n = 18" in README and f"z = {de(S['step_table']['18|neg|100']['z'][0])}" in README
    sizes = [agg((30, m, "neg", 100))["size_mean"] for m in (2, 3, 4)]
    assert tuple(round(x, 1) for x in sizes) == (58.4, 409.6, 1774.6)                        # Plan: 59,9 / 402,8 / 1581


# --- Stichprobenprüfung des Erzeugers ------------------------------------------------------------------------------------------------------
def test_check_of_the_generator_reports_no_deviation():
    sys.path.insert(0, str(ROOT / "tools"))
    import mzd_make_tables as T

    assert T.check(full=False) == []


# --- Testzahl -----------------------------------------------------------------------------------------------------------------------------
def test_readme_test_count_matches_collection():
    out = subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "--collect-only", "-q", "tests"], cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                         env={**__import__("os").environ, "OMP_NUM_THREADS": "1"}, timeout=300).stdout
    m = re.search(r"(\d+) tests? collected", out) or re.search(r"(\d+) tests? ", out.strip().splitlines()[-1])
    assert m, out[-300:]
    assert f"Testzahl: {m.group(1)} " in README, (m.group(1), "Testzahl in der README anpassen")
