"""Drei und mehr Ziele: Nadir-Falle, Frontwachstum, ε-Constraint und Evolution - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Mehrziel-0/1-Rucksack mit m = 2 bis 4 Zielen (erfundene Daten, alle Ziele maximiert); fünf Experimente: Auszahlungstabelle und Nadir (mit der Folge für Tschebyscheff),
Frontwachstum und Stützung, Darstellung, ε-Constraint-Kosten bei drei Zielen, NSGA-II bei m ≥ 3. Aufbau und Regeln: DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import time

import numpy as np
import streamlit as st

import mzd_algorithm as A
import mzd_constants as C
import mzd_evaluation as E
from mzd_layout import dunkles_design, kopf_css
from mzd_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from mzd_scenario import build, seed_rng
from mzd_visualization import (
    build_calls_chart,
    build_cells_chart,
    build_front_3d,
    build_front_matrix,
    build_found_chart,
    build_growth,
    build_nadir_bars,
    build_parallel,
    build_stair,
    build_support_chart,
)

st.set_page_config(page_title="Drei und mehr Ziele – Sebastian Hanisch", layout="wide")


# ------------------------------------------------------------------------------------------------------------------------------------------
# Gecachte Rechnungen (der Schlüssel enthält alle Eingaben einschließlich Zufalls-Seed)
# ------------------------------------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _front(fam, n, m, R, idx):
    return A.front_dp(build(fam, n, m, R, idx))[0]


@st.cache_data(show_spinner=False)
def _cell_records(n, m, fam, R, with_beliebig):
    """30 feste Instanzen einer Zufallsfamilie (Instanznummern 0 bis 29)."""
    return [E.instance_record(n, m, fam, R, i, with_beliebig=with_beliebig) for i in range(C.NINST)]


@st.cache_data(show_spinner=False)
def _single_record(fam, n, m, with_beliebig):
    """Handinstanz oder konstruierte Familie: eine Instanz (kein Zufall)."""
    return [E.record_of(build(fam, n, m, 100, 0), (n, m, E.FAM_ID[fam], 0, 0), with_beliebig=with_beliebig)]


@st.cache_data(show_spinner=False)
def _e5_runs(fam, n, m, R, start, n_inst, n_seeds, budget, pop):
    out = []
    for i in range(start, start + n_inst):
        inst = build(fam, n, m, R, i)
        F = A.front_dp(inst)[0]
        runs = [E.run_e5_one(inst, F, pop, (budget,), (14, n, m, E.FAM_ID[fam], i, s)) for s in range(n_seeds)]
        out.append({"P": len(F), "runs": runs})
    return out


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


def _vec(v) -> str:
    return "(" + ", ".join(str(int(x)) for x in v) + ")"


# ------------------------------------------------------------------------------------------------------------------------------------------
# Kopf, Einleitung, Presets
# ------------------------------------------------------------------------------------------------------------------------------------------
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Drei und mehr Ziele: Nadir-Falle, Frontwachstum, ε-Constraint und Evolution")
st.markdown(
    """
Sendungen sollen auf einen Lkw geladen werden, und gleich mehrere Ziele zählen: **Erlös**, **Pünktlichkeitsgewinn**, **Auslastungsgewinn** (bei vier Zielen noch ein vierter Gewinn). Das ist ein
**Mehrziel-Rucksack** mit erfundenen Daten; alle Ziele sollen möglichst groß werden. Die **Front** (alle nichtdominierten Zielvektoren) rechnet die Demo exakt aus. Mit zwei Zielen
liefern einfache Hilfsmittel das Richtige; hier sehen Sie, was ab **drei Zielen** anders wird: die **Auszahlungstabelle** (payoff table) verfehlt das **Nadir** in den gemessenen Zufallsfamilien in vielen Instanzen, die Front wächst stark,
das ε-Constraint-Verfahren braucht bei drei Zielen mehr Löser-Aufrufe je Frontpunkt als die Kette bei zwei, und die Evolution (NSGA-II) findet mit begrenztem Budget nicht in jedem Lauf die ganze Front. Das gilt jeweils für die
gemessenen Zellen (Zahlen in der README und in den Experimenten), nicht darüber hinaus. Fünf Experimente mit Verdikt folgen unten, das erste ist die Falle selbst.
Die Demo gibt keine Beratung; sie zeigt Rechenverhalten an erfundenen Beispielen.
"""
)

load_permalink_settings()
init_session_state_defaults()
st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

with st.expander("So funktioniert die Demo", expanded=True):
    st.markdown(
        """
1. **Instanz.** n Sendungen mit Ladevolumen 1 bis 20, Kapazität = die Hälfte der Gesamtmenge (abgerundet), m Ziele mit ganzzahligen Werten von 1 bis R je Sendung. **Familien:** unkorreliert (Werte unabhängig),
   negativ korreliert (Werte je Sendung mit bis auf Rauschen konstanter Summe: wer in einem Ziel viel bringt, bringt in den anderen wenig), positiv korreliert (nur als Gegenprobe), konstruiert und eine Handinstanz mit fünf Sendungen.
2. **Front.** Exakt per dynamischer Programmierung über der Kapazität mit m-dimensionaler Dominanz (Aufzählung aller Teilmengen bestätigt sie in den Tests). Gleiche Zielvektoren zählen einmal.
3. **Auszahlungstabelle.** Zeile k = eine Lösung, die Ziel k maximiert; das **Nadir** aus der Tabelle ist das Spaltenminimum dieser Zeilen. Das **wahre Nadir** ist das Spaltenminimum der **Front**.
4. **Tschebyscheff-Skalarisierung.** Ein Punkt der Front wird gewählt, indem der größte gewichtete, auf [Nadir, Ideal] normierte Abstand zum utopischen Punkt minimiert wird; ein falsches Nadir verschiebt die Normierung.
5. **Unterstützt.** Ein Frontpunkt heißt unterstützt, wenn er für ein Gewicht λ > 0 die Gewichtssumme λ·f über die Front maximiert (Gleichstand erlaubt); sonst nicht unterstützt.
6. **ε-Constraint, Rechteckzerlegung.** Maximiere Ziel 1 unter Schranken für die anderen Ziele; bei drei Zielen zerlegt ein gefundener Punkt den Suchraum in zwei Rechtecke (K2 zweistufig, K1 einstufig); das Raster probiert feste Schranken.
7. **NSGA-II.** Evolutionsverfahren mit nichtdominierter Sortierung und Crowding; hier mit m Zielen, Population 100, nicht abgestimmt.
        """
    )

# ------------------------------------------------------------------------------------------------------------------------------------------
# Regler der Seitenleiste
# ------------------------------------------------------------------------------------------------------------------------------------------
with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz**")
    fam = st.selectbox("Familie", C.FAMILIES, key="fam_select", format_func=lambda f: C.FAMILY_LABELS[f], help="Wie die Werte der Ziele zusammenhängen. Handinstanz und konstruierte Familie sind keine Zufallsinstanzen.")
    hand, constructed = fam == C.FAMILY_HAND, fam == C.FAMILY_CONSTRUCTED
    m = st.slider("Zahl der Ziele m", *bounds("m_slider"), key="m_slider", disabled=hand, help="Bei der Handinstanz fest 3 Ziele (hier ohne Wirkung).")
    n = st.slider("Sendungen n", *bounds("n_slider"), key="n_slider", disabled=hand, help="Bei der Handinstanz fest 5 Sendungen (hier ohne Wirkung).")
    R = st.radio("Wertebereich R", C.R_CHOICES, key="r_radio", horizontal=True, disabled=hand or constructed, help="Werte der Ziele je Sendung in 1 bis R; bei Handinstanz und konstruierter Familie ohne Wirkung.")
    seed = st.number_input("Zufalls-Seed der Beispielinstanz", *bounds("seed_input"), key="seed_input", step=1, disabled=hand or constructed,
                           help="Wählt die gezeigte Beispielinstanz; die Statistik der Experimente rechnet über die festen Instanzen 0 bis 29 derselben Zelle.")
    st.button("🎲 Neue Beispielinstanz", width="stretch", on_click=randomize_seed, disabled=hand or constructed)
    if hand:
        st.caption("Handinstanz: m = 3, n = 5, Gewicht je 1, Kapazität 2.")

m_eff = C.HAND_M if hand else int(m)
n_eff = C.HAND_N if hand else int(n)
R = int(R)
seed = int(seed)
rule = st.session_state.get("rule_select", C.DEFAULT_RULE)
rule_ok = rule != "beliebig" or n_eff <= C.BELIEBIG_N_MAX
stat_random = fam in C.RANDOM_FAMILIES

# ------------------------------------------------------------------------------------------------------------------------------------------
# Beispielinstanz, Front, Tabelle
# ------------------------------------------------------------------------------------------------------------------------------------------
inst = build(fam, n_eff, m_eff, R, seed)
with st.spinner("Rechnet die exakte Front (dynamische Programmierung) …"):
    F = _front(fam, n_eff, m_eff, R, seed)
ideal, true_nadir = A.ideal_of(F), A.nadir_true(F)
rows_ex = tab_nadir = None
if rule_ok:
    rng_ex = seed_rng(5, n_eff, m_eff, E.FAM_ID[fam], R, seed, E.RULE_ID[rule])
    V_all = A.all_vectors(inst) if rule == "beliebig" else None
    rows_ex = A.payoff_rows(F, rule, rng_ex, V_all)
    tab_nadir = A.table_nadir(rows_ex)

# Statistik der Zelle: Zufallsfamilien über 30 feste Instanzen, sonst die eine Instanz
agg, agg_source = None, None
if rule_ok:
    with st.spinner("Rechnet 30 feste Instanzen (Front, Tabelle, Tschebyscheff), bei n = 22 etwa 10 s …" if stat_random else "Rechnet die Instanz …"):
        recs = _cell_records(n_eff, m_eff, fam, R, rule == "beliebig") if stat_random else _single_record(fam, n_eff, m_eff, rule == "beliebig")
    agg, agg_source = E.aggregate(recs, ("lex", "rand", "beliebig")), "live"
else:
    agg = E.frozen_cell(n_eff, m_eff, fam, R) if stat_random else None
    if agg is not None and "beliebig" in agg["rules"]:
        agg_source = "eingefroren"
    else:
        agg = None

# ------------------------------------------------------------------------------------------------------------------------------------------
# Ergebnis
# ------------------------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ergebnis: die Beispielinstanz")
st.caption(f"{C.FAMILY_LABELS[fam]}, m = {m_eff} Ziele, n = {n_eff} Sendungen" + ("" if hand or constructed else f", Werte bis {R}, Zufalls-Seed {seed}") + ". Alle Daten sind erfunden.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Punkte der Front |F|", f"{len(F)}")
m2.metric("Ideal (je Ziel das Maximum)", _vec(ideal))
m3.metric("wahres Nadir (Front)", _vec(true_nadir))
if tab_nadir is not None:
    m4.metric("Nadir aus der Tabelle", _vec(tab_nadir), delta="stimmt" if (tab_nadir == true_nadir).all() else "weicht ab", delta_color="off")
else:
    m4.metric("Nadir aus der Tabelle", "–", delta="Regel nur bis n = 14 live", delta_color="off")
if rows_ex is not None:
    fkeys = {tuple(int(x) for x in r) for r in F}
    table = [{"Zeile": f"max Ziel {k + 1}", **{f"Ziel {j + 1}": int(rows_ex[k][j]) for j in range(m_eff)}, "auf der Front?": "ja" if tuple(int(x) for x in rows_ex[k]) in fkeys else "nein (schwach dominiert)"}
             for k in range(m_eff)]
    cl, cr = st.columns([1, 1])
    with cl:
        st.markdown(f"**Auszahlungstabelle** (Regel: {C.RULE_LABELS[rule]})")
        st.dataframe(table, hide_index=True, width="stretch")
    with cr:
        st.plotly_chart(build_nadir_bars(ideal, true_nadir, tab_nadir), width="stretch", key="nadir_bars")
else:
    st.warning(f"Die Regel „beliebig“ rechnet live nur bis n = {C.BELIEBIG_N_MAX} (sie braucht alle 2^n zulässigen Vektoren); bei n = {n_eff} zeigt die App eingefrorene Zellen, falls es sie gibt.")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Kernfrage
# ------------------------------------------------------------------------------------------------------------------------------------------
st.markdown("## ❓ Kernfrage: Trifft die Auszahlungstabelle das Nadir?")
if agg is not None and rule in agg["rules"]:
    r = agg["rules"][rule]
    kind, text = E.verdict_nadir(m_eff, r["wrong"], agg["N"], r["dev_mean"], rule)
    getattr(st, kind)(text + (f" Quelle: {'eingefrorene Messung' if agg_source == 'eingefroren' else ('30 feste Instanzen, live gerechnet' if stat_random else 'diese eine Instanz')}."))
else:
    st.info("Für diese Einstellung gibt es keine Statistik (Regel „beliebig“ ist nur für n = 12 und 18 und die Familien unkorreliert und negativ korreliert eingefroren).")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 1
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Die Falle – die Auszahlungstabelle")
st.markdown(
    """
**Die Tabelle:** Je Ziel wird eine Lösung gesucht, die dieses Ziel maximiert; das Nadir ist das Spaltenminimum dieser Zeilen. Bei **zwei Zielen** genügen zwei Frontpunkt-Zeilen. Bei **drei und mehr Zielen** liegt der
schlechteste Wert eines Ziels auf der Front oft bei einer Lösung, die in keiner Zeile steht. Die Regeln der Zeilenwahl: **lex** (unter den Maximierern der mit der größten Summe der übrigen Ziele, immer ein
Frontpunkt), **rand** (zufälliger Frontpunkt unter den Maximierern), **beliebig** (zufälliger Optimierer, auch einer, der schwach dominiert ist).
"""
)
st.selectbox("Regel für die Zeilen der Tabelle", C.RULES, key="rule_select", format_func=lambda r: C.RULE_LABELS[r],
             help="beliebig rechnet live nur bis n = 14 (alle zulässigen Vektoren); dort können die Zeilen schwach dominierte Lösungen sein.")
t1, t2, t3 = st.tabs(["Tabelle und Nadir", "Folge: Tschebyscheff", "Eingefroren: n bis 30"])
with t1:
    if agg is not None and rule in agg["rules"]:
        r = agg["rules"][rule]
        a, b = st.columns(2)
        a.metric("Tabelle falsch in … Instanzen", f"{r['wrong']} von {agg['N']}")
        b.metric("Spanne Ideal − Nadir im Mittel", f"{_pct(abs(r['dev_mean']))} " + ("zu klein" if r["dev_mean"] >= 0 else "zu groß"), help="(Tabelle − wahr) ÷ (Ideal − wahr), Mittel über Instanzen und Ziele")
        st.caption(f"Mittel der Frontgröße {agg['size_mean']:.1f} Punkte (Median {agg['size_median']:.0f}, Maximum {agg['size_max']}). " + ("Die Abweichung ist bei Frontpunkt-Zeilen nie negativ: die Tabelle ist nie schlechter als das wahre Nadir, nur zu gut." if rule != "beliebig" else
                   "Bei Zeilen, die keine Frontpunkte sein müssen, kann das Tabellen-Nadir auch schlechter als das wahre sein (negative Abweichung)."))
    else:
        st.info("Keine Statistik für diese Einstellung.")
with t2:
    st.markdown(
        """
**Folge für Tschebyscheff:** Die Tschebyscheff-Skalarisierung teilt jeden Abstand durch die Spanne D = (Ideal + 1) − Nadir. Ist das Nadir zu gut, ist D zu klein, und die Normierung verschiebt sich: ein anderer Frontpunkt
kann gewinnen. Gemessen wird nur, **ob** der gewählte Punkt ein anderer ist, nicht, ob er schlechter ist.
"""
    )
    q = st.slider("Auflösung q der Gewichtsvektoren a/q (a_k ≥ 1)", *bounds("q_slider"), key="q_slider", help="Es gibt N(q) = C(q−1, m−1) Gewichtsvektoren.")
    if rule_ok and tab_nadir is not None:
        nw = A.weight_count(int(q), m_eff)
        if nw == 0:
            st.info(f"Mit q = {q} gibt es bei m = {m_eff} keine Gewichte a/q mit allen a_k ≥ 1 (q ≥ m nötig).")
        else:
            diffs, found_true, found_tab = [], set(), set()
            for a_vec in A.compositions(int(q), m_eff):
                pt = int(A.cheb_pick(F, a_vec, ideal, true_nadir))
                pb = int(A.cheb_pick(F, a_vec, ideal, tab_nadir))
                found_true.add(pt)
                found_tab.add(pb)
                if pt != pb:
                    diffs.append((a_vec, F[pt], F[pb]))
            c1, c2, c3 = st.columns(3)
            c1.metric("Gewichtsvektoren N(q)", f"{nw}")
            c2.metric("andere Wahl mit Tabellen-Nadir", f"{len(diffs)} von {nw}")
            c3.metric("Frontpunkte gefunden (wahr / Tabelle)", f"{len(found_true)} / {len(found_tab)} von {len(F)}")
            if diffs:
                st.markdown("**Beispiele für abweichende Wahlen** (Gewicht a/q, Punkt mit wahrem Nadir, Punkt mit Tabellen-Nadir):")
                st.dataframe([{"a": _vec(d[0]), "wahres Nadir": _vec(d[1]), "Tabellen-Nadir": _vec(d[2])} for d in diffs[:10]], hide_index=True, width="stretch")
            else:
                st.success("In diesem Beispiel wählt Tschebyscheff mit beiden Nadirs bei allen Gewichten denselben Punkt.")
    if agg is not None and rule in agg["rules"]:
        r = agg["rules"][rule]
        kind, text = E.verdict_cheb(r["cheb_diff"], r["cheb_pairs"])
        getattr(st, kind)(text + f" ({agg['N']} Instanzen mit je {C.N_WEIGHTS} Gewichten: gleiche Gewichte und {C.N_WEIGHTS - 1} zufällige.)")
with t3:
    if not stat_random:
        st.info("Eingefroren sind nur die Zufallsfamilien (unkorreliert, negativ korreliert; positiv korreliert nur bei n = 18).")
    else:
        rows_f, show = [], []
        ns = (18,) if fam == C.FAMILY_POS else C.E2_N_FROZEN
        for nn in ns:
            for mm in (2, 3, 4):
                cell = E.frozen_cell(nn, mm, fam, R)
                if cell is None:
                    continue
                rl = cell["rules"]["lex"]
                rows_f.append({"n": nn, "m": mm, "Tabelle falsch (lex)": f"{rl['wrong']} von {cell['N']}", "Spanne zu klein im Mittel": _pct(rl["dev_mean"]),
                               "anderer Tschebyscheff-Punkt": f"{rl['cheb_diff']} von {rl['cheb_pairs']}",
                               **({"falsch (beliebig)": f"{cell['rules']['beliebig']['wrong']} von {cell['N']}"} if "beliebig" in cell["rules"] else {})})
                show.append({"n": nn, "m": mm, "value": rl["wrong"]})
        if rows_f:
            st.dataframe(rows_f, hide_index=True, width="stretch")
            st.plotly_chart(build_cells_chart(show), width="stretch", key="cells_chart")
            st.caption("Eingefroren: 30 feste Instanzen je Zelle, Regel lex in Spalte 3 bis 5, Tschebyscheff mit 25 Gewichten je Instanz (750 Paare je Zelle). Erzeuger: tools/mzd_make_tables.py.")
        else:
            st.info("Die eingefrorene Datei enthält diese Zelle nicht.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 2
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Die Front wächst, der nicht unterstützte Anteil nicht überall")
st.markdown(
    """
Die Front wächst mit der Zahl der Ziele schnell. Ein Frontpunkt heißt **unterstützt**, wenn es Gewichte λ > 0 gibt, bei denen er die Gewichtssumme λ·f über die Front maximiert (Gleichstand erlaubt); die anderen
heißen **nicht unterstützt**: ein Gewichtssummen-Verfahren mit positiven Gewichten findet sie nie. Ab m = 3 ist „unterstützt“ (λ > 0) etwas anderes als „schwach unterstützt“ (λ ≥ 0); bei m = 2 sind beide gleich.
"""
)
e2n = st.select_slider("Sendungen n für das Verdikt (eingefrorene Zellen)", C.E2_N_FROZEN, key="e2_n_select")
if stat_random:
    cells = {mm: E.frozen_cell(int(e2n), mm, fam, R) for mm in (2, 3, 4)}
    if all(c is not None for c in cells.values()):
        has_sup = all("unsup_mean" in c for c in cells.values())
        tab_rows = []
        for mm, c in cells.items():
            row = {"m": mm, "Frontgröße Mittel": f"{c['size_mean']:.1f}".replace(".", ","), "Median": f"{c['size_median']:.0f}", "Maximum": c["size_max"]}
            if has_sup:
                row["Anteil nicht unterstützt (Mittel je Instanz ± SE)"] = f"{c['unsup_mean']:.3f} ± {c['unsup_sd'] / np.sqrt(c['N']):.3f}".replace(".", ",")
                row["Instanzen ohne nicht unterstützten Punkt"] = f"{c['unsup_none']} von {c['N']}"
            tab_rows.append(row)
        st.dataframe(tab_rows, hide_index=True, width="stretch")
        if has_sup:
            z1 = E.step_z(cells[2]["unsup_mean"], cells[2]["unsup_sd"], cells[3]["unsup_mean"], cells[3]["unsup_sd"], cells[2]["N"])
            z2 = E.step_z(cells[3]["unsup_mean"], cells[3]["unsup_sd"], cells[4]["unsup_mean"], cells[4]["unsup_sd"], cells[3]["N"])
            kind, text = E.verdict_growth(f"{C.FAMILY_LABELS[fam]}, Werte bis {R}, n = {e2n}, 30 Instanzen", cells[3]["unsup_mean"] - cells[2]["unsup_mean"], z1, cells[4]["unsup_mean"] - cells[3]["unsup_mean"], z2)
            getattr(st, kind)(text)
            st.caption("Maß: Anteil je Instanz gemittelt. Gepoolt (alle Punkte aller Instanzen zusammen, große Fronten wiegen mehr) kann das Bild anders aussehen. Stützung mit Toleranz 1e-9 (LP), nicht exakt.")
        else:
            st.info("Bei n = 30 ist die Stützung nicht gemessen (ein LP je Frontpunkt, bei m = 4 über tausend Punkte je Instanz); eingefroren ist die Frontgröße.")
    else:
        st.info("Für diese Zelle liegt keine eingefrorene Messung vor (positiv korreliert nur bei n = 18).")
else:
    st.info("Eingefroren sind unkorreliert und negativ korreliert (positiv korreliert nur bei n = 18 als Gegenprobe).")

if constructed:
    st.markdown("**Konstruierte Familie** (Konstruktion, kein Messbefund): n Sendungen, Gewicht 1, Kapazität ⌊n/2⌋, Sendung j vom Typ j mod m mit Wert 5 im Ziel ihres Typs und 1 sonst. Frontpunkte = Zerlegungen von n/2 in m Teile k_j ≤ (Zahl der Sendungen vom Typ j).")
    cons_rows = []
    for nn in (8, 12, 16, 20, 22):
        row = {"n": nn}
        for mm in (2, 3, 4):
            Fc = A.front_dp(build(C.FAMILY_CONSTRUCTED, nn, mm, R, 0))[0]
            row[f"m = {mm}: Formel / DP"] = f"{A.constructed_front_size(nn, mm)} / {len(Fc)}"
        cons_rows.append(row)
    st.dataframe(cons_rows, hide_index=True, width="stretch")
    st.caption("Formel = Koeffizient im Produkt der Polynome 1 + x + … + x^c_j; DP = die exakte Front. Alle Frontpunkte haben dieselbe Summe der Ziele.")

if "e2_live" not in st.session_state:
    st.session_state["e2_live"] = None
live_fam = fam if fam in (C.FAMILY_UNC, C.FAMILY_NEG, C.FAMILY_POS) else C.FAMILY_UNC
if st.button("Wachstumskurve live rechnen (etwa 10 bis 20 s)", key="e2_run", help=f"Frontgröße gegen n für m = 2, 3, 4 an je {C.E2_GROWTH_INST} Instanzen; Familie und R aus der Seitenleiste (konstruiert und Handinstanz: unkorreliert)."):
    with st.spinner("Rechnet 75 exakte Fronten (n = 8 bis 24) …"):
        st.session_state["e2_live"] = ((live_fam, R), E.growth_live(live_fam, R, time.perf_counter() + 120))
if st.session_state["e2_live"] is not None and st.session_state["e2_live"][0] == (live_fam, R):
    rows_g = st.session_state["e2_live"][1]
    ca, cb = st.columns(2)
    ca.plotly_chart(build_growth(rows_g), width="stretch", key="growth_chart")
    cb.plotly_chart(build_support_chart(rows_g), width="stretch", key="support_chart")
    n_skipped = sum(1 for r in rows_g if r["unsup_mean"] is None or r["unsup_n"] < C.E2_GROWTH_INST)
    st.caption(f"Live: {C.FAMILY_LABELS[live_fam]}, Werte bis {R}, je {C.E2_GROWTH_INST} Instanzen (Nummern 0 bis 4), Mittel. Die Stützung (LP je Punkt) läuft nur für Fronten bis {C.SUPPORT_MAX_POINTS} Punkte; "
               f"in {n_skipped} von {len(rows_g)} Stützen fehlt sie ganz oder für einzelne Instanzen. Mit nur 5 Instanzen sind die Mittel grob.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 3
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Darstellung großer Fronten")
st.markdown(
    """
Eine Front mit drei oder vier Zielen lässt sich nicht mehr als eine Kurve zeichnen. Die **nichtdominierte Linie einer Projektion auf zwei Ziele** (die „Treppe“) zeigt nur einen Teil der Punkte: Die übrigen sind in
dieser Projektion von einem anderen Frontpunkt dominiert, gleiche Projektionen fallen auf einen Punkt zusammen. Wählen Sie die Form und eine Obergrenze T; die Werte 200 (Tabelle) und 2000 (Grafik) sind Entwurfsgrößen, keine Messung der Lesbarkeit.
"""
)
cf, ct, cs = st.columns(3)
form = cf.selectbox("Form", C.FORMS, key="form_select")
T = ct.slider("Obergrenze T (Punkte)", *bounds("t_slider"), key="t_slider", help="Tabelle zeigt höchstens 200 Zeilen, Grafiken höchstens T Punkte.")
selection = cs.selectbox("Auswahl über T", C.SELECTIONS, key="selection_select", help="Rang- und Bogenlängenregeln gibt es nur bei zwei Zielen; hier nur Stichprobe oder Sortierung nach Ziel 1.")
T_eff = min(int(T), C.T_TABLE_MAX) if form == "Tabelle" else int(T)
shown = E.select_points(F, T_eff, selection, seed)
ps = E.projection_summary(F)
x1, x2, x3 = st.columns(3)
x1.metric("gezeigt / vorhanden", f"{len(shown)} / {len(F)}")
x2.metric("im Mittel über Zielpaare in der Projektion dominiert", _pct(float(np.mean([p["dominated_share"] for p in ps["pairs"]]))) if m_eff >= 3 else "0 % (m = 2)")
x3.metric("Treppe zeigt höchstens", _pct(ps["stair_max"]) if m_eff >= 3 else "100 %")
if len(F) > len(shown):
    st.caption(f"Es werden {len(shown)} von {len(F)} Punkten gezeigt ({selection}).")
if form == "Tabelle":
    st.dataframe([{f"Ziel {k + 1}": int(r[k]) for k in range(m_eff)} for r in shown], hide_index=True, width="stretch", height=300)
elif form == "Streudiagramm-Matrix":
    st.plotly_chart(build_front_matrix(shown), width="stretch", key="front_splom")
elif form == "Parallelkoordinaten":
    st.plotly_chart(build_parallel(shown), width="stretch", key="front_parcoords")
elif m_eff >= 3:
    st.plotly_chart(build_front_3d(shown), width="stretch", key="front_3d")
else:
    st.info("Die 3D-Ansicht braucht mindestens drei Ziele; bei m = 2 genügt die Streudiagramm-Matrix.")
kind, text = E.verdict_stair(ps["stair_max"], len(F), m_eff)
getattr(st, kind)(text)
if m_eff >= 3:
    pair_tabs = st.tabs([f"Ziel {p['pair'][0] + 1} / {p['pair'][1] + 1}" for p in ps["pairs"]])
    for tab_p, p in zip(pair_tabs, ps["pairs"]):
        with tab_p:
            i, j = p["pair"]
            und = ~A._dominated_by(F[:, [i, j]], np.unique(F[:, [i, j]], axis=0), strict=True)
            st.plotly_chart(build_stair(F, i, j, und), width="stretch", key=f"stair_{i}_{j}")
            st.caption(f"Nichtdominierte Projektionen: {p['undominated']} von {len(F)} Frontpunkten, davon {p['distinct']} verschiedene Punkte auf der Treppe; in der Projektion dominiert: {_pct(p['dominated_share'])}.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 4
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Kosten des ε-Constraint-Verfahrens bei drei Zielen")
st.markdown(
    """
Beim **ε-Constraint-Verfahren** wird ein Ziel maximiert, die anderen werden durch Schranken begrenzt; jede Skalarisierung ist eine ganzzahlige lineare Optimierung (hier `scipy.optimize.milp`, HiGHS, Lücke 0).
Bei **zwei Zielen** bleibt von der Rechteckzerlegung eine Kette (Schranke y₂ + 1): (2P + 1) Löser-Aufrufe für P Frontpunkte. Bei **drei Zielen** zerlegt jeder gefundene Punkt das Suchrechteck in zwei Rechtecke; es entstehen
unzulässige Teilprobleme und Rückgaben, die selbst nicht auf der Front liegen. **K2**: zweiseitig, disjunkt, zweistufig (erst Ziel 1, dann die Summe der anderen bei festem Ziel 1); **K1**: dieselbe Zerlegung einstufig;
**Raster**: g × g feste Schranken. **Zähleinheiten:** Löser-Aufrufe (jede MIP-Lösung einzeln) und Skalarisierungen (Teilprobleme) stehen getrennt.
"""
)
fr = E.load_frozen()["e4"]
if fr:
    e4_rows = []
    series = []
    for key, cell in fr.items():
        label = f"{C.FAMILY_LABELS[cell['fam']]}, Werte bis {cell['R']}"
        for meth in ("K2", "K1") + tuple(k for k in cell if k.startswith("G")):
            lst = cell.get(meth, [])
            if not lst:
                continue
            calls, pts = sum(r["calls"] for r in lst), sum(r["P"] for r in lst)
            per = [r["calls"] / r["P"] for r in lst]
            e4_rows.append({"Verfahren": {"K2": "K2 (zweiseitig, zweistufig)", "K1": "K1 (einstufig)"}.get(meth, f"Raster {meth[1:]} × {meth[1:]} (zweistufig)"), "Zelle": f"{label}, n = {cell['n']}, {len(lst)} Instanzen",
                            "Löser-Aufrufe (Σ)": calls, "Frontpunkte (Σ)": pts, "Aufrufe je Frontpunkt": f"{calls / pts:.2f}".replace(".", ","), "je Instanz": f"{min(per):.1f} bis {max(per):.1f}".replace(".", ","),
                            "gefundene Rückgaben außerhalb der Front (Σ)": sum(r["outside_front"] for r in lst), "Front vollständig": f"{sum(1 for r in lst if r['front_complete'])} von {len(lst)}"})
        ch = cell.get("chain", [])
        if ch:
            e4_rows.append({"Verfahren": "Kette bei m = 2 (erste zwei Ziele derselben Sendungen)", "Zelle": f"{label}, n = {cell['n']}, {len(ch)} Instanzen", "Löser-Aufrufe (Σ)": sum(r["calls"] for r in ch),
                            "Frontpunkte (Σ)": sum(r["P"] for r in ch), "Aufrufe je Frontpunkt": f"{sum(r['calls'] for r in ch) / sum(r['P'] for r in ch):.2f}".replace(".", ","),
                            "je Instanz": "(2P + 1) ÷ P", "gefundene Rückgaben außerhalb der Front (Σ)": 0, "Front vollständig": f"{sum(1 for r in ch if r['complete'])} von {len(ch)}"})
        series.append({"name": f"K2, {label}", "values": [r["calls"] / r["P"] for r in cell["K2"]]})
    st.markdown("**Eingefroren: Löser-Aufrufe je Frontpunkt, nach Verfahren getrennt** (n = 18, m = 3; Zähler Σ Aufrufe, Nenner Σ Frontpunkte der genannten Instanzen). Nie Verfahren in einer Zeile „je Punkt“ vergleichen: Stichprobe und Verfahren unterscheiden sich je Zeile.")
    st.dataframe(e4_rows, hide_index=True, width="stretch")
    st.plotly_chart(build_calls_chart(series), width="stretch", key="calls_chart")
else:
    st.info("Die eingefrorene Tabelle fehlt (tools/mzd_make_tables.py e4).")

e4_fam = fam if fam != C.FAMILY_POS else C.FAMILY_UNC
e4_n = C.HAND_N if hand else min(n_eff, C.E4_N_MAX)
st.markdown(f"**Live** (immer m = 3, " + ("" if hand or constructed else "Werte bis 10, ") + f"n = {e4_n}, Familie {C.FAMILY_LABELS[e4_fam]}" + ("" if hand or constructed else f"; Instanzen ab Zufalls-Seed {seed}")
            + "). R = 100 braucht je Instanz Sekunden bis Minuten (gemessen 0,3 bis 564 s auf dem Rechner der Messung) und ist nur eingefroren.")
ca, cb, cc = st.columns(3)
method = ca.selectbox("Verfahren", C.METHODS, key="method_select", format_func=lambda k: C.METHOD_LABELS[k])
g_sel = cb.slider("Raster g (wirkt nur beim Raster)", *bounds("grid_slider"), key="grid_slider", help="Zahl der Schranken je Ziel beim Raster g × g; bei K1 und K2 ohne Wirkung.")
e4_inst = cc.slider("Instanzen", *bounds("e4_inst_slider"), key="e4_inst_slider")
e4_params = (e4_fam, e4_n, seed, method, int(g_sel) if method == "Raster" else 0, int(e4_inst))
if "e4_live" not in st.session_state:
    st.session_state["e4_live"] = None
if st.button(f"Live rechnen (Abbruch nach {int(C.E4_DEADLINE_S)} s)", key="e4_run"):
    deadline = time.perf_counter() + C.E4_DEADLINE_S
    out = []
    with st.spinner(f"Löst die Teilprobleme mit HiGHS (höchstens {int(C.E4_DEADLINE_S)} s) …"):
        for i in range(int(e4_inst)):
            inst4 = build(e4_fam, e4_n, 3, 10, seed + i)
            F4 = A.front_dp(inst4)[0]
            res4 = E.run_e4(inst4, F4, method, int(g_sel), deadline)
            res4["chain"] = E.run_chain_m2(inst4, deadline)
            out.append(res4)
            if res4["aborted"]:
                break
    st.session_state["e4_live"] = (e4_params, out)
if st.session_state["e4_live"] is not None and st.session_state["e4_live"][0] == e4_params:
    out = st.session_state["e4_live"][1]
    calls, pts = sum(r["calls"] for r in out), sum(r["P"] for r in out)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Löser-Aufrufe", f"{calls}")
    c2.metric("Skalarisierungen (unzulässig)", f"{sum(r['scal'] for r in out)} ({sum(r['infeasible'] for r in out)})")
    c3.metric("Rückgaben außerhalb der Front", f"{sum(r['outside_front'] for r in out)}")
    c4.metric("Frontpunkte gefunden", f"{sum(r['front_found'] for r in out)} von {pts}")
    aborted = any(r["aborted"] for r in out)
    if aborted:
        st.warning("Abgebrochen: Die Zähler gelten bis zum Abbruch, die Front ist unvollständig.")
    elif method == "Raster" and not all(r["front_complete"] for r in out):
        st.info("Das Raster hat nicht die ganze Front gefunden (feste Schranken verfehlen Punkte).")
    elif not all(r["front_complete"] for r in out):
        st.error("Die gefundene Front weicht von der exakten (DP) ab.")
    per = [r["calls"] / r["P"] for r in out]
    kind, text = E.verdict_cost(method, calls, pts, (min(per), max(per)) if len(per) > 1 else None, f"{method} bei m = 3, n = {e4_n}, {C.FAMILY_LABELS[e4_fam]}" + ("" if hand or constructed else ", Werte bis 10") + f", {len(out)} Instanz(en)")
    getattr(st, kind)(text)
    ch_calls, ch_pts = sum(r["chain"]["calls"] for r in out), sum(r["chain"]["P"] for r in out)
    st.caption(f"Vergleichszeile bei m = 2 (erste zwei Ziele derselben Sendungen): Kette mit {ch_calls} Löser-Aufrufen ÷ {ch_pts} Frontpunkte = {ch_calls / ch_pts:.2f}".replace(".", ",") + " je Frontpunkt, nach der Formel (2P + 1) ÷ P. "
               f"Sekunden (nur Anhaltspunkt, hängt vom Rechner ab): {sum(r['seconds'] for r in out):.1f}".replace(".", ",") + ".")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Experiment 5
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Evolution bei drei und vier Zielen (NSGA-II)")
st.markdown(
    """
**NSGA-II** sortiert Lösungen nach Dominanz-Rängen und Crowding. Hier läuft es mit m = 3 oder 4 Zielen gegen die exakte Front aus der DP: Wie viele Frontpunkte findet es mit einem Auswertungsbudget? Das **Hypervolumen-Verhältnis**
(Hypervolumen des Archivs ÷ der Front, Referenz = wahres Nadir − 1) steht daneben, weil es die Lücke verdecken kann. Population und Operatoren sind nicht abgestimmt; gemessen ist nur n ≤ 22.
"""
)
m5 = max(m_eff, 3)
n5 = n_eff
if m_eff < 3:
    st.caption("Dieser Abschnitt braucht mindestens drei Ziele: er rechnet mit m = 3.")
fam5 = fam
cola, colb, colc, cold = st.columns(4)
budget = cola.slider("Auswertungen", *bounds("budget_slider"), key="budget_slider", step=5000)
pop = colb.slider("Population", *bounds("pop_slider"), key="pop_slider", step=10)
n_seeds = colc.slider("Zufalls-Seeds", *bounds("seeds_slider"), key="seeds_slider")
n_inst5 = cold.slider("Instanzen", *bounds("e5_inst_slider"), key="e5_inst_slider")
with st.spinner("Läuft NSGA-II (je Lauf etwa 0,1 bis 1 s) …"):
    res5 = _e5_runs(fam5, n5, m5, R, seed, int(n_inst5), int(n_seeds), int(budget), int(pop))
fr_runs = [float(r["budgets"][str(budget)]["found"] / r["budgets"][str(budget)]["P"]) for inst_r in res5 for r in inst_r["runs"]]
hvs = [float(r["budgets"][str(budget)]["hv"]) for inst_r in res5 for r in inst_r["runs"]]
P5 = int(round(np.mean([x["P"] for x in res5])))
gsum = {k: [0, 0] for k in ("extreme", "mitte", "rand")}
for inst_r in res5:
    for r in inst_r["runs"]:
        for k, (f_, t_) in r["budgets"][str(budget)]["groups"].items():
            gsum[k][0] += f_
            gsum[k][1] += t_
x1, x2, x3 = st.columns(3)
x1.metric("Frontpunkte gefunden (Mittel der Läufe)", f"{_pct(float(np.mean(fr_runs)))} von {P5} Punkten")
x2.metric("Hypervolumen-Verhältnis", f"{np.mean(hvs):.4f}".replace(".", ","))
x3.metric("Läufe mit ganzer Front", f"{sum(1 for inst_r in res5 for r in inst_r['runs'] if r['budgets'][str(budget)]['full'])} von {len(fr_runs)}")
st.dataframe([{"Gruppe": {"extreme": "Extrempunkte (ein Ziel am Ideal)", "mitte": "Mitte (unteres Drittel der Unwucht)", "rand": "Rand (oberes Drittel der Unwucht)"}[k],
               "gefunden": f"{f_} von {t_} ({_pct(f_ / t_ if t_ else 0.0)})"} for k, (f_, t_) in gsum.items()], hide_index=True, width="stretch")
kind, text = E.verdict_evolution(m5, n5, int(budget), float(np.mean(fr_runs)), P5, float(np.mean(hvs)))
getattr(st, kind)(text + f" ({len(res5)} Instanz(en) × {n_seeds} Zufalls-Seeds, Population {pop}, Familie {C.FAMILY_LABELS[fam5]}" + ("" if hand or constructed else f", Werte bis {R}") + ".)")
fr5 = E.load_frozen()["e5"]
if fr5:
    f_rows, ch_rows = [], []
    for key, runs in fr5.items():
        n_, m_, f_ = key.split("|")
        lo = float(np.mean([r["budgets"]["20000"]["found"] / r["budgets"]["20000"]["P"] for r in runs]))
        hi = float(np.mean([r["budgets"]["200000"]["found"] / r["budgets"]["200000"]["P"] for r in runs]))
        f_rows.append({"Zelle": f"n = {n_}, m = {m_}, {C.FAMILY_LABELS[f_]}, Werte bis 100", "|F| Mittel": f"{np.mean([r['budgets']['20000']['P'] for r in runs]):.1f}".replace(".", ","),
                       "gefunden bei 20 000": f"{lo:.3f}".replace(".", ","), "gefunden bei 200 000": f"{hi:.3f}".replace(".", ","),
                       "Hypervolumen-Verhältnis bei 20 000": f"{np.mean([r['budgets']['20000']['hv'] for r in runs]):.4f}".replace(".", ","),
                       "Läufe mit ganzer Front (20 000 / 200 000)": f"{sum(1 for r in runs if r['budgets']['20000']['full'])} / {sum(1 for r in runs if r['budgets']['200000']['full'])} von {len(runs)}"})
        ch_rows.append({"label": f"n={n_}, m={m_}, {f_}", "low": lo, "high": hi})
    st.markdown("**Eingefroren** (10 Instanzen × 5 Zufalls-Seeds je Zelle, Population 100, nicht abgestimmt; Erzeuger tools/mzd_make_tables.py e5):")
    st.dataframe(f_rows, hide_index=True, width="stretch")
    st.plotly_chart(build_found_chart(ch_rows), width="stretch", key="found_chart")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Grenzen
# ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wo steht es |
|---|---|---|
| **Nur erfundene Daten, Rucksack mit Gewichten 1 bis 20 und halber Kapazität.** | Andere Instanzfamilien, andere Kapazitäten oder andere Aufgaben können andere Zahlen geben; die Familie ist ein Regler, die Zellen sind gemessen, nichts darüber hinaus. | Experimente 1 bis 5 |
| **Frontpunkt-Zeilen in der Tabelle.** | Mit einem beliebigen Optimierer als Zeile ist die Tabelle schon bei zwei Zielen manchmal falsch, dann **schlechter** als das wahre Nadir. | Experiment 1, Preset „Beliebige Wahl bei Gleichstand“ |
| **Nadir aus der Front.** | Das wahre Nadir braucht die ganze Front; sie ist nur bis n = 30 gerechnet. Nadir-Fehler und Tschebyscheff-Wahl sind getrennt gemessen: „anderer Punkt“ heißt nicht „schlechterer Punkt“. | Experiment 1 |
| **Stützung mit Toleranz.** | „Unterstützt“ wird per LP mit Toleranz 1e-9 entschieden, nicht exakt; die Handinstanz und kleine Fronten sind mit einem zweiten und dritten Weg gegengeprüft. | Experiment 2 |
| **Löser-Aufrufe je Frontpunkt gelten für die gemessene Zerlegung.** | K2 ist die gemessene Fassung, eine einfache Zerlegung; für drei Ziele gibt es eine Zerlegung, die mit dem ε-Constraint-Verfahren und passender Reihenfolge höchstens zweimal so viele Teilprobleme wie Frontpunkte (minus 1) braucht (Dächert und Klamroth, 2014). Sie, einseitige Schranken und adaptive Verfahren sind nicht gemessen; die Aufrufzahl hängt stark an der Instanz und ist keine Zeitangabe. | Experiment 4 |
| **NSGA-II nicht abgestimmt, n ≤ 22.** | Mit größerer Population, Abstimmung oder größeren n können die Anteile anders liegen; über „ab drei Zielen scheitert die Evolution“ sagt die Demo nichts. | Experiment 5 |
| **Zwei Ziele sind in den Nachbar-Demos gezeigt.** | Mit zwei Zielen stimmt die Tabelle (mit Frontpunkt-Zeilen), und die Zerlegung ist eine Kette; Verfahren bei zwei Zielen stehen in den Demos zu Pareto-Front, ε-Constraint und Tschebyscheff der Linie „Mehrziel exakt“. | alle |
"""
)
with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.** Alle Daten sind erfunden. Gewichte 1 bis 20, Kapazität = halbe Gewichtssumme, alle Ziele maximiert, Werte ganzzahlig. Die Front zählt verschiedene Zielvektoren (gleiche Vektoren einmal).

**Grenzen.** Die Statistik rechnet über 30 feste Instanzen je Zelle; Aussagen gelten für die gezeigte Zelle, nicht für andere Familien oder Größen. „Nicht gemessen“ heißt nicht „kein Fall“. Die Rechenzeiten auf Streamlit Cloud sind nicht gemessen;
Live-Rechnungen sind daher klein gehalten (n bis 22, Experiment 4 nur R = 10). Das Hypervolumen bei vier Zielen ist ein Monte-Carlo-Schätzwert mit festen Stichprobenpunkten.

**Bekannte Probleme und Unsicherheiten.** Die Stützungs-LP arbeitet mit Toleranz. `scipy.optimize.milp` meldet „Status 0“ auch bei einem falschen Optimum nicht immer verlässlich; die App prüft jede gefundene Front gegen die exakte DP-Front
und nennt die Abweichung. Ein Wiederholungsversuch nach HiGHS-Status 4 zählt nicht als eigener Löser-Aufruf. Die Anzeige wurde nur mit dem automatisierten App-Test (AppTest) geprüft, nicht mit echten Mausklicks im Browser.
        """
    )

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------------------------------
# Mathematische Formulierung
# ------------------------------------------------------------------------------------------------------------------------------------------
with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind n Sendungen mit Gewicht $w_i$ und m Werten $p_{ik}$; gesucht ist die Menge aller nichtdominierten Zielvektoren (Front) und, daraus abgeleitet, Ideal, Nadir und Skalarisierungen.

| Symbol | Bedeutung |
|---|---|
| $x_i \in \{0,1\}$ | Sendung i wird geladen |
| $w_i$, $c$ | Gewicht (Ladevolumen) und Kapazität, $c = \lfloor \sum_i w_i / 2 \rfloor$ |
| $f_k(x)$ | Wert von Ziel k, alle Ziele werden maximiert |
| $Y_N$ | Front: Menge der verschiedenen nichtdominierten Zielvektoren |
| $z^*$, $z^{nad}$ | Ideal und (wahres) Nadir |
| $\lambda$, $D$ | Gewichtsvektor, Normierungsspanne |

**Problem.**
$$\max_{x \in \{0,1\}^n} \; f(x) = (f_1(x), \dots, f_m(x)), \qquad f_k(x) = \sum_{i=1}^{n} p_{ik}\, x_i, \qquad \text{unter } \sum_{i=1}^{n} w_i\, x_i \le c .$$

**Dominanz und Front.** Ein Vektor $y$ dominiert $y'$, wenn $y_k \ge y'_k$ für alle k und $y \ne y'$ gilt. Die Front $Y_N$ besteht aus den zulässigen Zielvektoren, die kein anderer zulässiger Vektor dominiert.

**Ideal und Nadir.**
$$z^*_k = \max_{y \in Y_N} y_k, \qquad z^{nad}_k = \min_{y \in Y_N} y_k .$$
Die Auszahlungstabelle wählt zu jedem Ziel k eine Lösung $x^k$ mit $f_k(x^k) = z^*_k$ und setzt
$$\hat z^{nad}_j = \min_{k} f_j(x^k) .$$
Bei zwei Zielen gilt $\hat z^{nad} = z^{nad}$, wenn jede Zeile ein Frontpunkt ist; bei drei und mehr Zielen im Allgemeinen nicht: $\hat z^{nad} \ge z^{nad}$ (die Tabelle ist nie schlechter als das wahre Nadir, wenn die Zeilen Frontpunkte sind).

**Tschebyscheff.** Mit $z = z^* + 1$ und $D_k = \max(z_k - z^{nad}_k, 1)$ (bzw. mit dem Tabellen-Nadir) wird der Frontpunkt gewählt, der
$$\min_{y \in Y_N} \; \max_{k} \; \lambda_k \, \frac{z_k - y_k}{D_k}$$
minimiert; bei gleichem Wert gewinnt die kleinste Summe der Abstände $g_k = (z_k - y_k)/D_k$, dann der lexikographisch kleinste Vektor. Mit Gewichten $a/q$, $a_k \ge 1$, $\sum_k a_k = q$, gibt es
$$N(q) = \binom{q-1}{m-1}$$
Gewichtsvektoren.

**Unterstützt.** Ein Frontpunkt $\bar y \in Y_N$ heißt unterstützt, wenn es $\lambda_k > 0$ gibt mit
$$\lambda^\top \bar y \;\ge\; \lambda^\top y \quad \text{für alle } y \in Y_N .$$
Er heißt schwach unterstützt, wenn dies mit $\lambda \ge 0$ gilt; bei m = 2 sind beide Begriffe gleich, ab m = 3 nicht (Beispiel $\{(5,3,0), (5,0,3), (5,1,1)\}$: der Punkt $(5,1,1)$ ist für $\lambda = (1,0,0)$ Maximierer, für kein $\lambda > 0$).

**ε-Constraint und Rechteckzerlegung (m = 3).** Eine Skalarisierung für das Rechteck $[l_2, u_2] \times [l_3, u_3]$ löst
$$\max f_1(x) \quad \text{unter } l_j \le f_j(x) \le u_j \;(j = 2, 3), \quad \sum_i w_i x_i \le c ,$$
und zweistufig danach
$$\max f_2(x) + f_3(x) \quad \text{unter } f_1(x) \ge v_1 \text{ und denselben Schranken} .$$
Ein gefundener Vektor $y$ zerlegt das Rechteck in $[l_2, y_2] \times [y_3 + 1, u_3]$ und $[y_2 + 1, u_2] \times [l_3, u_3]$. Bei m = 2 bleibt die Kette $l_2 \leftarrow y_2 + 1$ mit $2P + 1$ Löser-Aufrufen für P Frontpunkte.

**Konstruierte Familie.** Mit Gewicht 1 und Kapazität $\lfloor n/2 \rfloor$ ist die Front die Menge der $k \in \mathbb{N}^m$ mit $\sum_j k_j = \lfloor n/2 \rfloor$ und $k_j \le c_j$; ihre Größe ist der Koeffizient von $x^{\lfloor n/2 \rfloor}$ in $\prod_j (1 + x + \dots + x^{c_j})$.

**Literatur** (aus der Literatur, Zusammenfassung gelesen; vor einer Veröffentlichung am Original zu prüfen): Ehrgott und Tenfelde-Podehl (2003), Berechnung von Ideal- und Nadirwerten, EJOR 151, 119–139 (Nadir schwerer als Ideal); Kirlik und Sayın (2014), EJOR 232, 479–488 (Rechteckverfahren
für diskrete Mehrziel-Aufgaben); Laumanns, Thiele und Zitzler (2005), adaptives ε-Constraint-Verfahren, Dagstuhl Seminar Proceedings 04461 (O(k^(m−1)) Aufrufe bei k gefundenen Punkten); Deb, Pratap, Agarwal und Meyarivan (2002), NSGA-II, IEEE TEC 6(2), 182–197; Dächert und Klamroth (2014), arXiv 1305.5266 (höchstens 2·|Y_N| − 1 Teilprobleme bei drei Zielen mit dem ε-Constraint-Verfahren und passender Reihenfolge der Suchboxen).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

sync_query_params({k: st.session_state[k] for k in SETTING_SPECS})
