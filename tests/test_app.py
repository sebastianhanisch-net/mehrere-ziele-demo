"""End-to-end über Streamlits AppTest: Standard, jedes Preset, jede Ansicht, jede Familie, jeder Regler an seinen Grenzen, jeder Button; kein Python-Fehler,
insbesondere kein `StreamlitDuplicateElementId` (mehrere st.plotly_chart ohne eindeutiges key=) und keine `StreamlitAPIException` bei Slidern mit berechneten Grenzen.
Inhalte: die Verdikte der Standardansicht stehen da, die Zahlen stimmen mit der Rechnung überein."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mzd_algorithm as A
import mzd_constants as C
import mzd_evaluation as ev
from mzd_scenario import build

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at) -> str:
    teile = [e.value for e in at.markdown] + [e.value for e in at.caption] + [e.value for e in at.success] + [e.value for e in at.warning] + [e.value for e in at.info] + [e.value for e in at.error]
    return "\n".join(teile)


def _regler(at, key):
    for art in ("slider", "number_input", "select_slider", "selectbox", "radio"):
        for w in list(getattr(at.sidebar, art)) + list(getattr(at.main, art)):
            if w.key == key:
                return w
    raise KeyError(key)


def test_app_laedt_ohne_ausnahme_und_zeigt_die_kernfrage_mit_verdikt():
    at = _fresh_app()
    t = _texte(at)
    assert "Kernfrage" in t and "Auszahlungstabelle" in t
    # Standardfall: drei Ziele, 18 Sendungen, unkorreliert, Werte bis 100, 30 feste Instanzen
    recs = [ev.instance_record(18, 3, "unc", 100, i, with_beliebig=False) for i in range(30)]
    a = ev.aggregate(recs)
    _, verdict = ev.verdict_nadir(3, a["rules"]["lex"]["wrong"], 30, a["rules"]["lex"]["dev_mean"], "lex")
    assert verdict in t


def test_beispielinstanz_zahlen_stimmen_mit_der_rechnung():
    at = _fresh_app()
    inst = build("unc", 18, 3, 100, 0)
    F = A.front_dp(inst)[0]
    werte = {m.label: m.value for m in at.metric}
    assert werte["Punkte der Front |F|"] == str(len(F))
    assert werte["Ideal (je Ziel das Maximum)"] == "(" + ", ".join(str(int(x)) for x in A.ideal_of(F)) + ")"
    assert werte["wahres Nadir (Front)"] == "(" + ", ".join(str(int(x)) for x in A.nadir_true(F)) + ")"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft_und_zeigt_was_der_name_sagt(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])
    werte = {m.label: m.value for m in at.metric}
    t = _texte(at)
    if name == "Handinstanz":
        assert werte["Punkte der Front |F|"] == "10" and werte["wahres Nadir (Front)"] == "(2, 2, 2)" and werte["Nadir aus der Tabelle"] == "(4, 4, 2)"
    elif name == "Zwei Ziele: die Tabelle stimmt":
        assert "allen 30 Instanzen" in t and "zu erwarten" in t
    elif name == "Beliebige Wahl bei Gleichstand":
        assert "Regel beliebig" in t and "Instanzen falsch" in t
    elif name == "Konstruierte Familie":
        assert "Formel / DP" in " ".join(str(c) for tbl in at.dataframe for c in tbl.value.columns)
    elif name == "Vier Ziele, große Front":
        assert int(werte["Punkte der Front |F|"]) > 20
    elif name == "Drei Ziele, Nadir falsch":
        assert "Instanzen falsch" in t


@pytest.mark.parametrize("fam", C.FAMILIES)
@pytest.mark.parametrize("m", (2, 3, 4))
def test_jede_familie_bei_jedem_m_ohne_fehler(fam, m):
    at = _fresh_app()
    _regler(at, "fam_select").set_value(fam)
    _regler(at, "m_slider").set_value(m)
    _regler(at, "n_slider").set_value(C.N_MIN)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (fam, m, [str(e) for e in at.exception])


@pytest.mark.parametrize("form", C.FORMS)
@pytest.mark.parametrize("sel", C.SELECTIONS)
def test_jede_darstellungsform_und_auswahl(form, sel):
    at = _fresh_app()
    _regler(at, "form_select").set_value(form)
    _regler(at, "selection_select").set_value(sel)
    _regler(at, "t_slider").set_value(C.T_MIN)          # Obergrenze unter der Frontgröße: die Auswahl greift
    at.run(timeout=TIMEOUT)
    assert not at.exception, (form, sel, [str(e) for e in at.exception])


@pytest.mark.parametrize("form", ("3D", "Streudiagramm-Matrix", "Parallelkoordinaten", "Tabelle"))
def test_darstellung_bei_zwei_zielen(form):
    at = _fresh_app()
    _regler(at, "m_slider").set_value(2)
    _regler(at, "form_select").set_value(form)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (form, [str(e) for e in at.exception])


@pytest.mark.parametrize("rule", C.RULES)
def test_jede_regel_auch_ueber_der_live_grenze_von_beliebig(rule):
    at = _fresh_app()
    _regler(at, "rule_select").set_value(rule)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (rule, [str(e) for e in at.exception])
    if rule == "beliebig":           # n = 18 > 14: die Tabelle wird live nicht gerechnet, die eingefrorene Statistik wird genannt
        assert any("rechnet live nur bis n = 14" in w.value for w in at.warning)
    _regler(at, "n_slider").set_value(C.BELIEBIG_N_MAX)
    at.run(timeout=TIMEOUT)
    assert not at.exception, (rule, [str(e) for e in at.exception])


def test_q_und_gewichtsvektoren_mit_zu_kleinem_q():
    at = _fresh_app()
    _regler(at, "m_slider").set_value(4)
    _regler(at, "q_slider").set_value(C.Q_MIN)           # q = 3 < m = 4: keine Gewichte
    at.run(timeout=TIMEOUT)
    assert not at.exception and any("keine Gewichte" in i.value for i in at.info)


def test_jeder_regler_an_seinen_grenzen_ohne_fehler():
    basis = _fresh_app()
    keys = [w.key for art in ("slider", "number_input", "select_slider") for w in list(getattr(basis.sidebar, art)) + list(getattr(basis.main, art)) if w.key]
    assert len(keys) >= 12
    for key in keys:
        for kante in ("min", "max"):
            at = _fresh_app()
            w = _regler(at, key)
            if w.proto.disabled:                                        # nur beim Verfahren „Raster“ bedienbar
                _regler(at, "method_select").set_value("Raster").run(timeout=TIMEOUT)
                w = _regler(at, key)
            if getattr(w, "options", None):                           # select_slider: erste und letzte Option
                w.set_value(w.options[0] if kante == "min" else w.options[-1])
            else:
                w.set_value(w.min if kante == "min" else w.max)
            at.run(timeout=TIMEOUT)
            assert not at.exception, (key, kante, [str(e) for e in at.exception])


def test_jeder_button_ohne_fehler():
    labels = [(b.key, b.label) for b in _fresh_app().button]
    assert labels and any(k == "e2_run" for k, _ in labels) and any(k == "e4_run" for k, _ in labels)
    for index, (key, label) in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_live_e4_auf_der_handinstanz_zeigt_26_aufrufe():
    at = _fresh_app()
    at.sidebar.button(key="preset_Handinstanz").click().run(timeout=TIMEOUT)
    at.main.button(key="e4_run").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    werte = {m.label: m.value for m in at.metric}
    assert werte["Löser-Aufrufe"] == "26" and werte["Frontpunkte gefunden"] == "10 von 10"
    assert any("26 Löser-Aufrufe ÷ 10 Frontpunkte = 2,60 je Frontpunkt" in i.value for i in at.info)


def test_live_e4_raster_und_k1_und_mehrere_instanzen():
    at = _fresh_app()
    _regler(at, "n_slider").set_value(10)
    _regler(at, "method_select").set_value("Raster").run(timeout=TIMEOUT)          # erst danach ist der Raster-Regler bedienbar
    _regler(at, "grid_slider").set_value(4)
    _regler(at, "e4_inst_slider").set_value(2)
    at.run(timeout=TIMEOUT)
    at.main.button(key="e4_run").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert {m.label: m.value for m in at.metric}["Skalarisierungen (unzulässig)"].split(" ")[0] != "0"
    _regler(at, "method_select").set_value("K1")
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_live_wachstumskurve_laeuft_und_zeigt_beide_abbildungen():
    at = _fresh_app()
    at.main.button(key="e2_run").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Live:" in c.value and "je 5 Instanzen" in c.value for c in at.caption)


def test_e5_alle_budgets_und_populationen_an_den_kanten():
    at = _fresh_app()
    _regler(at, "budget_slider").set_value(C.E5_BUDGET_MIN)
    _regler(at, "pop_slider").set_value(C.E5_POP_MAX)
    _regler(at, "seeds_slider").set_value(1)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any("findet NSGA-II" in i.value for i in at.info)


def test_app_text_hat_keine_verbotenen_woerter():
    t = _texte(_fresh_app()).lower()
    for wort in ("läuft lokal", "saatwert", "schwanz", "trägt"):
        assert wort not in t, wort
    assert "zufalls-seed" in t
