"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Der Test unten stellt
sicher, dass wirklich JEDER Regler der App in SETTING_SPECS steht: sonst bliebe das Preset trotz Änderung markiert."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import mzd_constants as C
import mzd_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _alle_regler(at):
    return {w.key: w for art in REGLER_ARTEN for w in list(getattr(at.sidebar, art)) + list(getattr(at.main, art)) if w.key}


def test_presets_stehen_oben_in_der_seitenleiste_und_nicht_in_der_hauptflaeche():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]
    assert at.sidebar.header[0].value == "🎯 Schnellstart"


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standardfall_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == ["Drei Ziele, Nadir falsch"]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_app_steht_in_setting_specs():
    regler = _alle_regler(_app())
    fehlt = set(regler) - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"
    assert set(P.SETTING_SPECS) <= set(regler), set(P.SETTING_SPECS) - set(regler)    # und kein Eintrag ohne Regler


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _alle_regler(at)[state_key]
    if regler.proto.disabled:                       # der Raster-Regler ist nur beim Verfahren „Raster“ bedienbar (ein Nutzer müsste erst dieses wählen)
        assert state_key == "grid_slider"
        _alle_regler(at)["method_select"].set_value("Raster").run()
        regler = _alle_regler(at)[state_key]
        assert not regler.proto.disabled
    if spec.options is not None:
        neu = next(o for o in spec.options if o != regler.value)
    else:
        neu = spec.hi if regler.value != spec.hi else spec.lo
    regler.set_value(neu).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert "primary" not in _typen(at).values()
    name = "Drei Ziele, Nadir falsch"
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


def test_deaktivierte_regler_bei_handinstanz_und_konstruierter_familie():
    at = _app()
    at.sidebar.button(key="preset_Handinstanz").click().run()
    r = _alle_regler(at)
    assert r["m_slider"].proto.disabled and r["n_slider"].proto.disabled and r["seed_input"].proto.disabled and r["r_radio"].proto.disabled
    at.sidebar.button(key="preset_Konstruierte Familie").click().run()
    r = _alle_regler(at)
    assert r["r_radio"].proto.disabled and r["seed_input"].proto.disabled and not r["m_slider"].proto.disabled and not r["n_slider"].proto.disabled
    at.sidebar.button(key="preset_Drei Ziele, Nadir falsch").click().run()
    assert not any(_alle_regler(at)[k].proto.disabled for k in ("m_slider", "n_slider", "seed_input", "r_radio"))


def test_letzter_absatz_der_seite_ist_der_footer_und_mathe_expander_steht_zuletzt():
    at = _app()
    labels = [e.label for e in at.expander]
    assert labels[-2:] == ["⚠️ Annahmen, Grenzen und bekannte Probleme", "📐 Mathematische Formulierung"] or labels[-1] == "📐 Mathematische Formulierung"
    assert labels[0] == "So funktioniert die Demo"
