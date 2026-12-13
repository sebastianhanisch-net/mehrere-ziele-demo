"""Presets: vollständig, gültige Werte, setzen JEDEN Regler; das erste Preset ohne Abweichung entspricht den Standardeinstellungen; Adresszeile (Permalink) begrenzt Werte."""

import pytest

import mzd_constants as C
import mzd_presets as P


def test_every_preset_has_help():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    assert all(C.PRESET_HELP[name] for name in C.PRESETS)


def test_preset_keys_are_known_settings():
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), (name, set(preset) - set(P.PRESET_KEYS))


def test_preset_values_are_inside_the_control_bounds():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)


def test_defaults_are_inside_the_control_bounds():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key


def test_setting_specs_and_preset_keys_cover_each_other():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert len({spec.url_param for spec in P.SETTING_SPECS.values()}) == len(P.SETTING_SPECS)


def test_the_standard_case_is_exactly_one_preset():
    """Die Voreinstellung entspricht genau einem Preset (Hervorhebung beim Start)."""
    gleich = [name for name in C.PRESETS if all(P.preset_value(name, k) == spec.default for k, spec in P.SETTING_SPECS.items())]
    assert gleich == ["Drei Ziele, Nadir falsch"]


def test_presets_differ_in_at_least_one_setting_pairwise():
    names = list(C.PRESETS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert any(P.preset_value(a, k) != P.preset_value(b, k) for k in P.SETTING_SPECS), (a, b)


def test_each_preset_shows_what_its_name_says():
    pr = C.PRESETS
    assert pr["Handinstanz"]["fam"] == C.FAMILY_HAND
    assert pr["Drei Ziele, Nadir falsch"]["m"] == 3
    assert pr["Zwei Ziele: die Tabelle stimmt"]["m"] == 2 and pr["Zwei Ziele: die Tabelle stimmt"].get("rule", "lex") != "beliebig"
    assert pr["Vier Ziele, große Front"]["m"] == 4 and pr["Vier Ziele, große Front"]["fam"] == C.FAMILY_NEG
    assert pr["Beliebige Wahl bei Gleichstand"]["rule"] == "beliebig" and pr["Beliebige Wahl bei Gleichstand"]["n"] <= C.BELIEBIG_N_MAX
    assert pr["Konstruierte Familie"]["fam"] == C.FAMILY_CONSTRUCTED


class _State(dict):
    """Ersatz für st.session_state in den Funktionstests."""


def test_apply_preset_sets_every_control(monkeypatch):
    state = _State({key: spec.default for key, spec in P.SETTING_SPECS.items()})
    state["method_select"] = "Raster"      # ein Regler, den kein Preset nennt, wird auf den Standardwert zurückgesetzt
    state["grid_slider"] = 17
    monkeypatch.setattr(P.st, "session_state", state)
    P.apply_preset("Beliebige Wahl bei Gleichstand")
    assert state["rule_select"] == "beliebig" and state["m_slider"] == 2 and state["n_slider"] == 12 and state["r_radio"] == 10
    assert state["method_select"] == P.SETTING_SPECS["method_select"].default and state["grid_slider"] == P.SETTING_SPECS["grid_slider"].default
    assert P.aktives_preset() == "Beliebige Wahl bei Gleichstand"


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_aktives_preset_is_stateless_and_exact(monkeypatch, name):
    state = _State({key: spec.default for key, spec in P.SETTING_SPECS.items()})
    monkeypatch.setattr(P.st, "session_state", state)
    P.apply_preset(name)
    assert P.aktives_preset() == name
    for key, spec in P.SETTING_SPECS.items():       # jede einzelne Änderung hebt das Preset auf
        saved = state[key]
        state[key] = (spec.options[0] if saved != spec.options[0] else spec.options[-1]) if spec.options is not None else (spec.hi if saved != spec.hi else spec.lo)
        assert P.aktives_preset() != name, (name, key)
        state[key] = saved


def test_clean_clamps_to_bounds_and_rejects_garbage():
    spec = P.SETTING_SPECS["n_slider"]
    assert P._clean(spec, "5") == C.N_MIN and P._clean(spec, "999") == C.N_MAX and P._clean(spec, "14") == 14
    assert P._clean(spec, "abc") is None and P._clean(spec, None) is None
    fam = P.SETTING_SPECS["fam_select"]
    assert P._clean(fam, "neg") == "neg" and P._clean(fam, "gibt-es-nicht") is None
    assert P._clean(P.SETTING_SPECS["r_radio"], "50") is None and P._clean(P.SETTING_SPECS["r_radio"], "10") == 10
