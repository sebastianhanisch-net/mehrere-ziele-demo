"""Auswertung: Zellen aus 30 festen Instanzen, Kennzahlen je Experiment und Verdikte als reine Funktionen (DEMO-PLAYBOOK §12).

Zähleinheiten (nie vermischen): Punkte (|F|); Instanzen (30 je Zelle); (Instanz, Gewicht)-Paare (25 je Instanz: gleiche Gewichte + 24 zufällige);
Gewichtsvektoren N(q) = C(q-1, m-1); Löser-Aufrufe (jede einzelne MIP-Lösung) getrennt von Skalarisierungen (Teilprobleme); Auswertungen (NSGA-II); Sekunden nur als eigene Spalte.
"""

import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import mzd_algorithm as A
import mzd_constants as C
from mzd_scenario import FAM_ID, build, generate, seed_rng

RULE_ID = {"lex": 0, "rand": 1, "beliebig": 2}


@dataclass(frozen=True)
class Cell:
    n: int
    m: int
    fam: str
    R: int


def cell_key(n: int, m: int, fam: str, R: int) -> str:
    return f"{n}|{m}|{fam}|{R}"


# ------------------------------------------------------------------------------------------------------------------------------------------
# Eine Instanz
# ------------------------------------------------------------------------------------------------------------------------------------------
def instance_record(n: int, m: int, fam: str, R: int, idx: int, rules=("lex", "rand"), with_beliebig: bool = False, with_support: bool = False) -> dict:
    """Kennzahlen einer festen Instanz (Nummer idx der Zelle): Frontgröße, Tabellen-Nadir je Regel (falsch? Abweichung, anderer Tschebyscheff-Punkt in wie vielen der 25
    Gewichte), optional Anteil nicht unterstützter Punkte, Projektionen auf zwei Ziele."""
    return record_of(generate(n, m, fam, R, idx), (n, m, FAM_ID[fam], R, idx), rules, with_beliebig, with_support)


def record_of(inst, seed_parts: tuple, rules=("lex", "rand"), with_beliebig: bool = False, with_support: bool = False) -> dict:
    """Wie instance_record für eine beliebige Instanz (Handinstanz, konstruierte Familie); die Zufallsströme von Gewichten und Regeln hängen an seed_parts."""
    F, _ = A.front_dp(inst)
    m = inst.m
    ideal, true = A.ideal_of(F), A.nadir_true(F)
    weights = A.weight_vectors(seed_rng(77, *seed_parts), m, C.N_WEIGHTS, C.WEIGHT_RES)
    picks_true = [A.cheb_pick(F, a, ideal, true) for a in weights]
    rec = {"size": int(len(F)), "wrong": {}, "dev": {}, "cheb_diff": {}}
    use = tuple(rules) + (("beliebig",) if with_beliebig else ())
    V = A.all_vectors(inst) if with_beliebig else None
    for rule in use:
        rng = seed_rng(5, *seed_parts, RULE_ID[rule])
        tab = A.table_nadir(A.payoff_rows(F, rule, rng, V))
        rec["wrong"][rule] = int(bool((tab != true).any()))
        rec["dev"][rule] = [round(x, 6) for x in A.nadir_deviation(tab, true, ideal)]
        rec["cheb_diff"][rule] = int(sum(A.cheb_pick(F, a, ideal, tab) != p for a, p in zip(weights, picks_true)))
    if with_support:
        sup, _ = A.supported_flags(F)
        rec["unsup_share"] = round(1.0 - float(sup.mean()), 6)
    prs = A.pairs(m)
    rec["proj_dominated"] = round(float(np.mean([A.projection_dominated_share(F, i, j) for i, j in prs])), 6)
    stairs = [A.stair(F, i, j)[1] / len(F) for i, j in prs]
    rec["stair_share_mean"] = round(float(np.mean(stairs)), 6)
    rec["stair_share_max"] = round(float(np.max(stairs)), 6)
    return rec


def aggregate(records: list, rules=("lex", "rand")) -> dict:
    """Zelle aus den Instanz-Datensätzen. dev_mean: Mittel über alle Instanzen und Komponenten (Tabelle - wahr)/(Ideal - wahr)."""
    N = len(records)
    sizes = [r["size"] for r in records]
    out = {"N": N, "size_mean": float(np.mean(sizes)), "size_median": float(np.median(sizes)), "size_max": int(max(sizes)), "size_min": int(min(sizes)),
           "rules": {}, "proj_dominated_mean": float(np.mean([r["proj_dominated"] for r in records])),
           "stair_share_mean": float(np.mean([r["stair_share_mean"] for r in records])), "stair_share_max": float(max(r["stair_share_max"] for r in records))}
    for rule in rules:
        if rule not in records[0]["wrong"]:
            continue
        devs = [d for r in records for d in r["dev"][rule]]
        out["rules"][rule] = {"wrong": int(sum(r["wrong"][rule] for r in records)), "dev_mean": float(np.mean(devs)) if devs else 0.0, "dev_max": float(max(devs)) if devs else 0.0,
                              "cheb_diff": int(sum(r["cheb_diff"][rule] for r in records)), "cheb_pairs": N * C.N_WEIGHTS}
    if "unsup_share" in records[0]:
        sh = [r["unsup_share"] for r in records]
        out["unsup_mean"] = float(np.mean(sh))
        out["unsup_sd"] = float(np.std(sh, ddof=1)) if N > 1 else 0.0
        out["unsup_none"] = int(sum(1 for s in sh if s == 0.0))
    return out


def step_z(mean_a: float, sd_a: float, mean_b: float, sd_b: float, N: int) -> float:
    """z-Wert des Schritts b - a (ungepaart): Differenz ÷ √(SE_a² + SE_b²), SE = SD ÷ √N (SD mit N - 1)."""
    se2 = (sd_a ** 2 + sd_b ** 2) / N
    return (mean_b - mean_a) / math.sqrt(se2) if se2 > 0 else (math.inf if mean_b > mean_a else -math.inf if mean_b < mean_a else 0.0)


# ------------------------------------------------------------------------------------------------------------------------------------------
# Verdikte (reine Funktionen: (Art, Text))
# ------------------------------------------------------------------------------------------------------------------------------------------
def _de(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def verdict_nadir(m: int, k: int, N: int, dev_mean: float, rule: str) -> tuple:
    """E1: Bei m Zielen ist die Tabelle in k von N Instanzen falsch, die Spanne im Mittel x % zu klein (oder zu groß)."""
    einzel = N == 1
    if k == 0:
        if einzel:
            return "success", f"In dieser Instanz trifft die Tabelle das Nadir (m = {m}, Regel {rule}); eine einzelne Instanz sagt nichts über andere."
        extra = " Bei zwei Zielen mit Frontpunkt-Zeilen ist das zu erwarten." if m == 2 and rule != "beliebig" else ""
        return "success", f"Die Tabelle trifft das Nadir in allen {N} Instanzen dieser Zelle (m = {m}, Regel {rule}).{extra}"
    if dev_mean >= 0:
        richtung = f"die Spanne zwischen Ideal und Nadir im Mittel {_de(dev_mean * 100)} % zu klein"
    else:
        richtung = f"das Nadir im Mittel um {_de(-dev_mean * 100)} % der Spanne schlechter als das wahre"
    wo = "In dieser Instanz ist die Tabelle falsch" if einzel else f"Bei m = {m} ist die Tabelle in {k} von {N} Instanzen falsch"
    return "warning", f"{wo}, {richtung} (Regel {rule})."


def verdict_cheb(diff: int, pairs: int, with_wrong_nadir: bool = True) -> tuple:
    """E1, Reiter: anderer Punkt mit dem Tabellen-Nadir, nie „schlechter“."""
    if diff == 0:
        return "success", f"Mit dem Tabellen-Nadir wählt Tschebyscheff in allen {pairs} (Instanz, Gewicht)-Paaren denselben Punkt wie mit dem wahren Nadir."
    return "warning", (f"Mit dem Tabellen-Nadir wählt Tschebyscheff in {diff} von {pairs} (Instanz, Gewicht)-Paaren einen anderen Punkt ({_de(100 * diff / pairs)} %); "
                       "ob einen schlechteren, ist nicht gemessen.")


def verdict_growth(label_a: str, d1: float, z1: float, d2: float, z2: float) -> tuple:
    """E2: Anteil nicht unterstützter Punkte von m = 2 auf 3 und von 3 auf 4, Schritte mit |z| < 2 gelten als nicht unterscheidbar."""
    def lage(d, z):
        if abs(z) < 2:
            return f"um {_de(d, 3)} (z = {_de(z)}, nicht unterscheidbar)"
        return f"um {_de(d, 3)} (z = {_de(z)}, {'steigt' if d > 0 else 'fällt'} klar)"

    return "info", f"{label_a}: Der Anteil ändert sich von m = 2 auf 3 {lage(d1, z1)} und von 3 auf 4 {lage(d2, z2)}; Schritte mit |z| < 2 gelten als nicht unterscheidbar."


def verdict_stair(x_max: float, P: int, m: int) -> tuple:
    """E3: Die Treppe zeigt höchstens x % der P Punkte; kein Satz über Lesbarkeit."""
    if m == 2:
        return "info", f"Bei zwei Zielen ist die Treppe die Front selbst: alle {P} Punkte stehen darauf."
    return "info", f"Die nichtdominierte Linie der Projektion auf zwei Ziele (Treppe) zeigt höchstens {_de(x_max * 100)} % der {P} Frontpunkte (größter Wert über die Zielpaare)."


def verdict_cost(method: str, calls: int, found: int, spread: tuple | None, label: str) -> tuple:
    """E4: Löser-Aufrufe je Frontpunkt mit Verfahren, Zähler und Nenner."""
    if found == 0:
        return "warning", "Kein Frontpunkt gefunden (Abbruch oder unzulässig)."
    text = f"{label}: {calls} Löser-Aufrufe ÷ {found} Frontpunkte = {_de(calls / found, 2)} je Frontpunkt"
    if spread is not None:
        text += f" (je Instanz {_de(spread[0], 1)} bis {_de(spread[1], 1)})"
    return "info", text + ". Status 0 ist kein Beweis: die gefundene Front wird gegen die exakte Front (DP) verglichen."


def verdict_evolution(m: int, n: int, budget: int, a: float, P: int, h: float) -> tuple:
    """E5: NSGA-II findet a (Anteil) der P Frontpunkte."""
    return "info", (f"Bei {m} Zielen, n = {n}, {budget} Auswertungen findet NSGA-II {_de(a * P, 1)} der {P} Frontpunkte ({_de(a * 100)} %); das Hypervolumen-Verhältnis ist {_de(h, 4)}. "
                    "Nicht abgestimmt, nur n ≤ 22; eine Aussage über „ab drei Zielen scheitert die Evolution“ wird nicht gemacht.")


# ------------------------------------------------------------------------------------------------------------------------------------------
# E2: Wachstum live
# ------------------------------------------------------------------------------------------------------------------------------------------
def growth_live(fam: str, R: int, deadline: float | None = None) -> list:
    """Frontgröße gegen n für m = 2, 3, 4 an je 5 Instanzen (Instanznummern 0 bis 4); Anteil nicht unterstützter Punkte nur bis SUPPORT_MAX_POINTS Punkte."""
    rows = []
    for m in (2, 3, 4):
        for n in C.E2_GROWTH_N:
            sizes, shares = [], []
            for idx in range(C.E2_GROWTH_INST):
                F, _ = A.front_dp(generate(n, m, fam, R, idx), deadline)
                sizes.append(len(F))
                if len(F) <= C.SUPPORT_MAX_POINTS:
                    sup, _ = A.supported_flags(F)
                    shares.append(1.0 - float(sup.mean()))
            rows.append({"m": m, "n": n, "size_mean": float(np.mean(sizes)), "size_max": int(max(sizes)), "unsup_mean": float(np.mean(shares)) if shares else None, "unsup_n": len(shares)})
    return rows


# ------------------------------------------------------------------------------------------------------------------------------------------
# E3: Darstellung
# ------------------------------------------------------------------------------------------------------------------------------------------
def select_points(F: np.ndarray, T: int, mode: str, seed: int) -> np.ndarray:
    """Auswahl über der Obergrenze T: Stichprobe (zufällig, fester Zufalls-Seed) oder die ersten T nach Ziel 1 absteigend sortiert. Rang- und Bogenlängenregeln gibt es nur bei m = 2."""
    if len(F) <= T:
        return F
    if mode == C.SELECTIONS[1]:
        order = np.argsort(-F[:, 0], kind="stable")
        return F[order[:T]]
    rng = seed_rng(33, seed, len(F))
    keys = np.array([rng.random() for _ in range(len(F))])
    return F[np.sort(np.argsort(keys, kind="stable")[:T])]


def projection_summary(F: np.ndarray) -> dict:
    """Je Zielpaar: nichtdominierte Projektionspunkte (Frontpunkte), verschiedene Punkte der Treppe, Anteil in der Projektion dominiert."""
    out = []
    for i, j in A.pairs(F.shape[1]):
        n_front, n_dist = A.stair(F, i, j)
        out.append({"pair": (i, j), "undominated": n_front, "distinct": n_dist, "dominated_share": 1.0 - n_front / len(F), "stair_share": n_dist / len(F)})
    return {"pairs": out, "stair_max": max(p["stair_share"] for p in out)}


# ------------------------------------------------------------------------------------------------------------------------------------------
# E4: ε-Constraint bei m = 3
# ------------------------------------------------------------------------------------------------------------------------------------------
def run_e4(inst, F: np.ndarray, method: str, g: int, deadline: float | None = None) -> dict:
    """Ein Verfahren auf einer Instanz mit m = 3: Löser-Aufrufe (jede MIP-Lösung), Skalarisierungen, unzulässige, gefundene Vektoren, davon außerhalb der Front, Front vollständig?,
    Zeit. Danach die Front aus den gefundenen Vektoren (nd_filter) gegen die DP-Front geprüft."""
    ideal = A.ideal_of(F)
    solver = A.EpsSolver(inst, C.MILP_TIME_LIMIT_S)
    t0 = time.perf_counter()
    if method == "Raster":
        res = A.grid_scan(solver, g, ideal, deadline)
    else:
        res = A.rectangles(solver, (0, int(ideal[1])), (0, int(ideal[2])), method == "K2", deadline)
    secs = time.perf_counter() - t0
    fs = {tuple(int(x) for x in r) for r in F}
    found_set = set(res.found)
    nd = A.nd_filter(np.array(res.found)) if res.found else np.zeros((0, 3), dtype=np.int64)
    nd_set = {tuple(int(x) for x in r) for r in nd}
    return {"P": len(F), "calls": solver.calls, "scal": res.scalarizations, "infeasible": res.infeasible, "returned": len(res.found), "returned_distinct": len(found_set),
            "outside_front": len(found_set - fs), "front_found": len(found_set & fs), "front_complete": nd_set == fs, "aborted": res.aborted, "seconds": secs, "retries": solver.retries}


def run_chain_m2(inst, deadline: float | None = None) -> dict:
    """Dieselbe Zerlegung bei m = 2 (erste zwei Ziele derselben Gegenstände): Kette ε₂ = z₂ + 1, (2P + 1) Löser-Aufrufe."""
    from mzd_scenario import Instance

    two = Instance(inst.w, tuple(p[:2] for p in inst.P), inst.cap)
    F2, _ = A.front_dp(two)
    solver = A.EpsSolver(two, C.MILP_TIME_LIMIT_S)
    found, aborted = A.chain_m2(solver, deadline)
    return {"P": len(F2), "calls": solver.calls, "found": len(found), "complete": sorted(found) == sorted(tuple(int(x) for x in r) for r in F2), "aborted": aborted}


# ------------------------------------------------------------------------------------------------------------------------------------------
# E5: NSGA-II bei m >= 3
# ------------------------------------------------------------------------------------------------------------------------------------------
def front_groups(F: np.ndarray) -> dict:
    """Gruppen der Front: Extrempunkte (f_k = Ideal_k für ein k) und Unwucht-Drittel (Unwucht = max_k u_k - min_k u_k, u auf [Nadir, Ideal] normiert; Mitte = unteres, Rand = oberes Drittel)."""
    ide, nad = A.ideal_of(F), A.nadir_true(F)
    u = (F - nad) / np.maximum(ide - nad, 1)
    imb = u.max(axis=1) - u.min(axis=1)
    order = np.argsort(imb, kind="stable")
    P = len(F)
    mid = np.zeros(P, bool)
    edge = np.zeros(P, bool)
    mid[order[:P // 3]] = True
    edge[order[P // 3 * 2:]] = True
    ext = np.zeros(P, bool)
    for k in range(F.shape[1]):
        ext |= F[:, k] == ide[k]
    return {"extreme": ext, "mitte": mid, "rand": edge}


def run_e5_one(inst, F: np.ndarray, N: int, budgets, seed_parts: tuple) -> dict:
    """Ein NSGA-II-Lauf mit Haltepunkten: je Budget der Anteil gefundener Frontpunkte, Hypervolumen-Verhältnis (Referenz = wahres Nadir - 1) und die Anteile je Gruppe."""
    stream = A.StreamNP(seed_rng(*seed_parts))
    t0 = time.perf_counter()
    arch, snaps, evals = A.nsga2_m(inst, N, max(budgets), stream, C.E5_MUT, C.E5_PC, checkpoints=tuple(budgets))
    secs = time.perf_counter() - t0
    ref = A.nadir_true(F) - 1
    groups = front_groups(F)
    fkeys = {tuple(int(x) for x in r): i for i, r in enumerate(F)}
    out = {"seconds": secs, "evals": evals, "budgets": {}}
    for b in budgets:
        a = snaps[b]
        found = np.zeros(len(F), bool)
        for r in a:
            j = fkeys.get(tuple(int(x) for x in r))
            if j is not None:
                found[j] = True
        out["budgets"][str(b)] = {"found": int(found.sum()), "P": len(F), "hv": float(A.hv_ratio(a, F, ref)), "archive": int(len(a)),
                                  "groups": {k: [int(found[mask].sum()), int(mask.sum())] for k, mask in groups.items()}, "full": bool(found.all())}
    return out


def build_instance(fam: str, n: int, m: int, R: int, idx: int):
    return build(fam, n, m, R, idx)


# ------------------------------------------------------------------------------------------------------------------------------------------
# Eingefrorene Messtabellen (mzd_frozen.json, Erzeuger tools/mzd_make_tables.py)
# ------------------------------------------------------------------------------------------------------------------------------------------
_FROZEN_PATH = Path(__file__).resolve().parent / "mzd_frozen.json"


@lru_cache(maxsize=1)
def load_frozen() -> dict:
    """Die eingefrorenen Tabellen; leer, wenn die Datei fehlt."""
    if not _FROZEN_PATH.exists():
        return {"meta": {}, "grid": {}, "e4": {}, "e5": {}}
    return json.loads(_FROZEN_PATH.read_text(encoding="utf-8"))


def frozen_cell(n: int, m: int, fam: str, R: int) -> dict | None:
    """Aggregierte Zelle aus der Datei (oder None)."""
    recs = load_frozen()["grid"].get(cell_key(n, m, fam, R))
    return aggregate(recs, ("lex", "rand", "beliebig")) if recs else None


def frozen_summary() -> dict:
    """Alle Zahlen, die README und App aus den eingefrorenen Rastern nennen (Bereiche über Zellen); die Tests rechnen die README-Sätze gegen diese Funktion."""
    g = load_frozen()["grid"]
    cells = {}
    for key, recs in g.items():
        n, m, fam, R = key.split("|")
        cells[(int(n), int(m), fam, int(R))] = aggregate(recs, ("lex", "rand", "beliebig"))
    rnd = [k for k in cells if k[2] in ("unc", "neg")]

    def rng(vals):
        vals = list(vals)
        return (min(vals), max(vals)) if vals else None

    s = {"cells": len(cells)}
    s["m2_lex_wrong_max"] = max((cells[k]["rules"]["lex"]["wrong"] for k in rnd if k[1] == 2), default=None)
    s["m2_rand_wrong_max"] = max((cells[k]["rules"]["rand"]["wrong"] for k in rnd if k[1] == 2), default=None)
    s["m2_cheb_diff_max"] = max((cells[k]["rules"]["lex"]["cheb_diff"] for k in rnd if k[1] == 2), default=None)
    big = [k for k in rnd if k[1] >= 3 and k[0] >= 18]
    small = [k for k in rnd if k[1] >= 3 and k[0] == 12]
    s["n_cells_big"] = len(big)
    s["m34_n18_wrong"] = rng(cells[k]["rules"]["lex"]["wrong"] for k in big)
    s["m34_n12_wrong"] = rng(cells[k]["rules"]["lex"]["wrong"] for k in small)
    s["m34_n18_dev_mean"] = rng(cells[k]["rules"]["lex"]["dev_mean"] for k in big)
    s["m34_n18_dev_max"] = max((cells[k]["rules"]["lex"]["dev_max"] for k in big), default=None)
    s["m34_n12_dev_max"] = max((cells[k]["rules"]["lex"]["dev_max"] for k in small), default=None)
    s["m34_n18_cheb"] = rng(cells[k]["rules"]["lex"]["cheb_diff"] / cells[k]["rules"]["lex"]["cheb_pairs"] for k in big)
    s["m34_n12_cheb"] = rng(cells[k]["rules"]["lex"]["cheb_diff"] / cells[k]["rules"]["lex"]["cheb_pairs"] for k in small)
    s["beliebig_m2"] = {f"{k[0]}|{k[2]}|{k[3]}": cells[k]["rules"]["beliebig"]["wrong"] for k in rnd if k[1] == 2 and "beliebig" in cells[k]["rules"]}
    for m in (3, 4):
        s[f"front_ratio_n30_m{m}"] = rng(cells[(30, m, f, R)]["size_mean"] / cells[(30, 2, f, R)]["size_mean"] for (f, R) in (("unc", 10), ("unc", 100), ("neg", 10), ("neg", 100)) if (30, m, f, R) in cells)
        s[f"front_ratio_n12_m{m}"] = rng(cells[(12, m, f, R)]["size_mean"] / cells[(12, 2, f, R)]["size_mean"] for (f, R) in (("unc", 10), ("unc", 100), ("neg", 10), ("neg", 100)) if (12, m, f, R) in cells)
    # Anteil nicht unterstützter Punkte: Schritte m = 2 -> 3 -> 4 je (n, Familie, R)
    steps = {"total": 0, "up_clear": 0, "unclear": 0, "down_clear": 0, "cells": 0, "both_clear": 0, "strict_up": 0, "m23_clear": 0, "m34_clear": 0}
    step_table = {}
    for n in sorted({k[0] for k in rnd}):
        for (f, R) in (("unc", 10), ("unc", 100), ("neg", 10), ("neg", 100)):
            if not all((n, m, f, R) in cells and "unsup_mean" in cells[(n, m, f, R)] for m in (2, 3, 4)):
                continue
            c2, c3, c4 = (cells[(n, m, f, R)] for m in (2, 3, 4))
            z1 = step_z(c2["unsup_mean"], c2["unsup_sd"], c3["unsup_mean"], c3["unsup_sd"], c2["N"])
            z2 = step_z(c3["unsup_mean"], c3["unsup_sd"], c4["unsup_mean"], c4["unsup_sd"], c3["N"])
            step_table[f"{n}|{f}|{R}"] = {"means": [c2["unsup_mean"], c3["unsup_mean"], c4["unsup_mean"]], "z": [z1, z2]}
            steps["cells"] += 1
            for z in (z1, z2):
                steps["total"] += 1
                steps["up_clear"] += z >= 2
                steps["down_clear"] += z <= -2
                steps["unclear"] += abs(z) < 2
            steps["m23_clear"] += z1 >= 2
            steps["m34_clear"] += z2 >= 2
            steps["both_clear"] += z1 >= 2 and z2 >= 2
            steps["strict_up"] += c2["unsup_mean"] < c3["unsup_mean"] < c4["unsup_mean"]
    s["steps"] = steps
    s["step_table"] = step_table
    none = {m: 0 for m in (2, 3, 4)}
    tot = {m: 0 for m in (2, 3, 4)}
    for k in rnd:
        if k[0] >= 18 and "unsup_none" in cells[k]:
            none[k[1]] += cells[k]["unsup_none"]
            tot[k[1]] += cells[k]["N"]
    s["no_unsup_n18"] = {"m2": [none[2], tot[2]], "m3": [none[3], tot[3]], "m4": [none[4], tot[4]]}
    # Treppe der Projektion
    for m in (3, 4):
        cs = [k for k in rnd if k[1] == m and k[0] >= 18]
        s[f"stair_m{m}"] = rng(cells[k]["stair_share_mean"] for k in cs)
        s[f"proj_dom_m{m}"] = rng(cells[k]["proj_dominated_mean"] for k in cs)
    # Frontgrößen über Schwellen (m >= 3)
    for label, lo_n, hi_n in (("n_le_22", 0, 22), ("n30", 30, 30)):
        sizes = [r["size"] for key, recs in g.items() for r in recs
                 if int(key.split("|")[1]) >= 3 and key.split("|")[2] in ("unc", "neg") and lo_n <= int(key.split("|")[0]) <= hi_n]
        s[f"sizes_{label}"] = {"N": len(sizes), "gt100": sum(x > 100 for x in sizes), "gt500": sum(x > 500 for x in sizes), "gt2000": sum(x > 2000 for x in sizes), "gt5000": sum(x > 5000 for x in sizes)}
    return s


# ------------------------------------------------------------------------------------------------------------------------------------------
# Tabellen für die README (der Test prüft, dass sie wörtlich dort stehen; Ausgabe: python tools/mzd_make_tables.py readme)
# ------------------------------------------------------------------------------------------------------------------------------------------
FAM_R_ORDER = (("unc", 10), ("unc", 100), ("neg", 10), ("neg", 100))
_FAM_SHORT = {"unc": "unkorreliert", "neg": "negativ korreliert", "pos": "positiv korreliert"}


def _fr(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def readme_nadir_table() -> str:
    """Je Zelle (n, Familie, R) und m: „Tabelle falsch (Regel lex) / anderer Tschebyscheff-Punkt“ als k von 30 / j von 750."""
    lines = ["| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 |", "|---|---|---|---|---|"]
    for n in C.E2_N_FROZEN:
        for fam, R in FAM_R_ORDER:
            cells = [frozen_cell(n, m, fam, R) for m in (2, 3, 4)]
            if any(c is None for c in cells):
                continue
            parts = [f"{c['rules']['lex']['wrong']} / {c['rules']['lex']['cheb_diff']}" for c in cells]
            lines.append(f"| {n} | {_FAM_SHORT[fam]}, {R} | " + " | ".join(parts) + " |")
    return "\n".join(lines)


def readme_size_table() -> str:
    """Frontgröße je Zelle: Mittel (Maximum) über die 30 Instanzen."""
    lines = ["| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 |", "|---|---|---|---|---|"]
    for n in C.E2_N_FROZEN:
        for fam, R in FAM_R_ORDER:
            cells = [frozen_cell(n, m, fam, R) for m in (2, 3, 4)]
            if any(c is None for c in cells):
                continue
            lines.append(f"| {n} | {_FAM_SHORT[fam]}, {R} | " + " | ".join(f"{_fr(c['size_mean'])} ({c['size_max']})" for c in cells) + " |")
    return "\n".join(lines)


def readme_support_table() -> str:
    """Anteil nicht unterstützter Punkte (Mittel je Instanz) je Zelle und die z-Werte der Schritte 2 → 3 und 3 → 4 (n ≤ 22)."""
    lines = ["| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 | z (2 → 3) | z (3 → 4) |", "|---|---|---|---|---|---|---|"]
    st = frozen_summary()["step_table"]
    for n in (12, 18, 22):
        for fam, R in FAM_R_ORDER:
            e = st.get(f"{n}|{fam}|{R}")
            if e is None:
                continue
            lines.append(f"| {n} | {_FAM_SHORT[fam]}, {R} | " + " | ".join(_fr(v, 3) for v in e["means"]) + f" | {_fr(e['z'][0])} | {_fr(e['z'][1])} |")
    return "\n".join(lines)


def e4_rows() -> list:
    """Zeilen der E4-Tabelle: (Zelle, Verfahren, Instanzen, Aufrufe, Frontpunkte, Aufrufe je Frontpunkt, Spanne je Instanz, Skalarisierungen, Rückgaben außerhalb der Front, vollständig)."""
    out = []
    for key, cell in load_frozen()["e4"].items():
        label = f"{_FAM_SHORT[cell['fam']]}, {cell['R']}"
        for meth in ("K2", "K1", "G5", "G10", "G20", "chain"):
            lst = cell.get(meth)
            if not lst:
                continue
            calls, pts = sum(r["calls"] for r in lst), sum(r["P"] for r in lst)
            per = [r["calls"] / r["P"] for r in lst]
            row = {"cell": label, "method": meth, "N": len(lst), "calls": calls, "P": pts, "per": calls / pts, "lo": min(per), "hi": max(per)}
            if meth == "chain":
                row.update({"scal": None, "outside": None, "complete": sum(1 for r in lst if r["complete"])})
            else:
                row.update({"scal": sum(r["scal"] for r in lst), "outside": sum(r["outside_front"] for r in lst), "complete": sum(1 for r in lst if r["front_complete"]),
                            "found": sum(r["front_found"] for r in lst)})
            out.append(row)
    return out


_METH_NAME = {"K2": "K2", "K1": "K1", "G5": "Raster 5 × 5", "G10": "Raster 10 × 10", "G20": "Raster 20 × 20", "chain": "Kette bei m = 2"}


def readme_e4_table() -> str:
    lines = ["| Zelle (n = 18, m = 3) | Verfahren | Instanzen | Löser-Aufrufe ÷ Frontpunkte | je Instanz | Skalarisierungen | Rückgaben außerhalb der Front | Front vollständig |", "|---|---|---|---|---|---|---|---|"]
    for r in e4_rows():
        if r["method"] == "chain":
            comp, scal, out = f"{r['complete']} von {r['N']}", "–", "–"
        else:
            comp, scal, out = f"{r['complete']} von {r['N']}", str(r["scal"]), str(r["outside"])
        lines.append(f"| {r['cell']} | {_METH_NAME[r['method']]} | {r['N']} | {r['calls']} ÷ {r['P']} = {_fr(r['per'], 2)} | {_fr(r['lo'])} bis {_fr(r['hi'])} | {scal} | {out} | {comp} |")
    return "\n".join(lines)


def e5_rows() -> list:
    out = []
    for key, runs in load_frozen()["e5"].items():
        n, m, fam = key.split("|")
        row = {"n": int(n), "m": int(m), "fam": fam, "runs": len(runs), "P": float(np.mean([r["budgets"]["20000"]["P"] for r in runs]))}
        for b in ("20000", "200000"):
            row[b] = {"found": float(np.mean([r["budgets"][b]["found"] / r["budgets"][b]["P"] for r in runs])), "min": float(min(r["budgets"][b]["found"] / r["budgets"][b]["P"] for r in runs)),
                      "hv": float(np.mean([r["budgets"][b]["hv"] for r in runs])), "hvmin": float(min(r["budgets"][b]["hv"] for r in runs)),
                      "full": int(sum(r["budgets"][b]["full"] for r in runs)),
                      "groups": {g: [int(sum(r["budgets"][b]["groups"][g][0] for r in runs)), int(sum(r["budgets"][b]["groups"][g][1] for r in runs))] for g in ("extreme", "mitte", "rand")}}
        out.append(row)
    return out


def readme_e5_table() -> str:
    lines = ["| n | m | Familie (Werte bis 100) | Front (Mittel) | gefunden bei 20 000 (Mittel, Minimum) | ganze Front bei 20 000 | gefunden bei 200 000 (Mittel, Minimum) | ganze Front bei 200 000 | Hypervolumen-Verhältnis bei 20 000 (Mittel, Minimum) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in e5_rows():
        a, b = r["20000"], r["200000"]
        lines.append(f"| {r['n']} | {r['m']} | {_FAM_SHORT[r['fam']]} | {_fr(r['P'])} | {_fr(a['found'], 3)} ({_fr(a['min'], 3)}) | {a['full']} von {r['runs']} | {_fr(b['found'], 3)} ({_fr(b['min'], 3)}) | {b['full']} von {r['runs']} | "
                     f"{_fr(a['hv'], 4)} ({_fr(a['hvmin'], 4)}) |")
    return "\n".join(lines)


def readme_e5_groups_table() -> str:
    """Anteil gefundener Punkte je Gruppe bei 20 000 Auswertungen (Summe über alle Läufe der Zelle)."""
    lines = ["| n | m | Familie | Extrempunkte | Mitte (unteres Drittel der Unwucht) | Rand (oberes Drittel der Unwucht) |", "|---|---|---|---|---|---|"]
    for r in e5_rows():
        g = r["20000"]["groups"]
        lines.append(f"| {r['n']} | {r['m']} | {_FAM_SHORT[r['fam']]} | " + " | ".join(f"{_fr(100 * g[k][0] / g[k][1])} % ({g[k][0]} von {g[k][1]})" for k in ("extreme", "mitte", "rand")) + " |")
    return "\n".join(lines)
