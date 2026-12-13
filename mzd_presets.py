"""Permalink (Begrenzen/Einrasten), Presets und Zufalls-Seed-Button.

Jeder Regler der App steht in SETTING_SPECS (Sitzungsschlüssel → Adressparameter, Standardwert, Grenzen oder erlaubte Werte). `apply_preset` setzt **jeden** Regler (was das
Preset nicht nennt, bekommt den Standardwert), und `aktives_preset` vergleicht jeden Regler mit dem Preset: die Hervorhebung passt dann immer zum angezeigten Fall.
"""

import random
from dataclasses import dataclass

import streamlit as st

import mzd_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None
    preset_key: str = ""


SETTING_SPECS = {
    "fam_select": SettingSpec("fam", str, C.DEFAULT_FAMILY, options=C.FAMILIES, preset_key="fam"),
    "m_slider": SettingSpec("m", int, C.DEFAULT_M, C.M_MIN, C.M_MAX, preset_key="m"),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX, preset_key="n"),
    "r_radio": SettingSpec("R", int, C.DEFAULT_R, options=C.R_CHOICES, preset_key="R"),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX, preset_key="seed"),
    "rule_select": SettingSpec("rule", str, C.DEFAULT_RULE, options=C.RULES, preset_key="rule"),
    "q_slider": SettingSpec("q", int, C.DEFAULT_Q, C.Q_MIN, C.Q_MAX, preset_key="q"),
    "e2_n_select": SettingSpec("e2n", int, 18, options=C.E2_N_FROZEN, preset_key="e2_n"),
    "form_select": SettingSpec("form", str, C.DEFAULT_FORM, options=C.FORMS, preset_key="form"),
    "t_slider": SettingSpec("T", int, C.DEFAULT_T, C.T_MIN, C.T_PLOT_MAX, preset_key="T"),
    "selection_select": SettingSpec("sel", str, C.DEFAULT_SELECTION, options=C.SELECTIONS, preset_key="sel"),
    "method_select": SettingSpec("meth", str, C.DEFAULT_METHOD, options=C.METHODS, preset_key="method"),
    "grid_slider": SettingSpec("g", int, C.DEFAULT_GRID, C.E4_GRID_MIN, C.E4_GRID_MAX, preset_key="g"),
    "e4_inst_slider": SettingSpec("e4i", int, 1, 1, C.E4_INST_MAX, preset_key="e4_inst"),
    "budget_slider": SettingSpec("bud", int, C.DEFAULT_BUDGET, C.E5_BUDGET_MIN, C.E5_BUDGET_MAX, preset_key="budget"),
    "pop_slider": SettingSpec("pop", int, C.DEFAULT_POP, C.E5_POP_MIN, C.E5_POP_MAX, preset_key="pop"),
    "seeds_slider": SettingSpec("sds", int, C.DEFAULT_SEEDS, 1, C.E5_SEEDS_MAX, preset_key="seeds"),
    "e5_inst_slider": SettingSpec("e5i", int, C.DEFAULT_E5_INST, 1, C.E5_INST_MAX, preset_key="e5_inst"),
}
PRESET_KEYS = {spec.preset_key: state_key for state_key, spec in SETTING_SPECS.items()}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def _clean(spec: SettingSpec, raw):
    """Wert aus der Adresszeile: auf Typ, Grenzen und erlaubte Werte bringen; None, wenn unbrauchbar."""
    try:
        value = spec.caster(raw)
    except (ValueError, TypeError):
        return None
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = _clean(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def preset_value(name: str, state_key: str):
    spec = SETTING_SPECS[state_key]
    return C.PRESETS[name].get(spec.preset_key, spec.default)


def apply_preset(name):
    """Setzt jeden Regler: was das Preset nicht nennt, bekommt den Standardwert."""
    for state_key in SETTING_SPECS:
        st.session_state[state_key] = preset_value(name, state_key)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos)."""
    for name in C.PRESETS:
        if all(st.session_state.get(state_key, spec.default) == preset_value(name, state_key) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
