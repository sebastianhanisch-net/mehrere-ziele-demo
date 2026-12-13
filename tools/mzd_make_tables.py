"""Erzeugt die eingefrorenen Messtabellen `mzd_frozen.json` (teure Raster, die die App nicht live rechnet) und prüft sie (`--check`).

Aufruf (Demo-Ordner als Arbeitsverzeichnis, OMP_NUM_THREADS=1):
    python tools/mzd_make_tables.py grid [--ns 12,18,22,30]    Nadir-Falle, Frontgrößen, Stützung, Projektion: 30 feste Instanzen je Zelle (E1, E2, E3)
    python tools/mzd_make_tables.py e4                          ε-Constraint bei m = 3: Löser-Aufrufe je Verfahren und Instanz (E4)
    python tools/mzd_make_tables.py e5                          NSGA-II bei m = 3, 4: 10 Instanzen × 5 Zufalls-Seeds, 20 000 und 200 000 Auswertungen (E5)
    python tools/mzd_make_tables.py readme                      gibt die README-Tabellen aus der Datei aus (der Test prüft, dass sie wörtlich in der README stehen)
    python tools/mzd_make_tables.py --check [--full]         rechnet Stichproben neu und vergleicht (Anzahlen exakt, Löser- und Evolutionswerte als Band)

ENTSCHEIDUNGSKRITERIEN (vor dem Lauf festgelegt, DEMO-PLAYBOOK §11a und Auftrag):
  * Wahrheit ist die exakte Front (DP über der Kapazität mit m-dimensionaler Dominanz; die Aufzählung bestätigt sie in den Tests für n <= 16).
  * „Tabelle falsch“ = das Spaltenminimum der Tabellenzeilen weicht in mindestens einer Komponente vom Spaltenminimum der Front ab. Regeln lex, rand (Frontpunkt-Zeilen)
    und beliebig (alle zulässigen Optimierer, nur n <= 18).
  * Tschebyscheff „anderer Punkt“ = der gewählte Frontpunkt mit Tabellen-Nadir ist ein anderer als mit wahrem Nadir; 25 Gewichte je Instanz (gleiche + 24 zufällige).
    Gemessen wird nur, dass der Punkt ein anderer ist, nicht, dass er schlechter wäre.
  * Anteil nicht unterstützter Punkte je Instanz = 1 - (Zahl der Punkte mit t* > 1e-9) ÷ |F| (LP mit Toleranz); Schritte m = 2 → 3 → 4 mit z = Differenz ÷ √(SE² + SE²)
    (SE = SD ÷ √30); |z| < 2 gilt als nicht unterscheidbar.
  * E4: Löser-Aufrufe = Summe aller MIP-Lösungen (Stufe 1 und Stufe 2 einzeln) ÷ Σ|F| der Instanzen, nach Verfahren getrennt; jede Antwort gegen die DP-Front geprüft
    (die gefundenen Vektoren müssen nach dem Filtern genau die Front sein; Statusauffälligkeiten brechen den Lauf ab).
  * E5: Anteil gefundener Frontpunkte = |Archiv ∩ F| ÷ |F|; Hypervolumen-Verhältnis Archiv ÷ Front mit Referenz = wahres Nadir - 1 (m = 3 exakt, m = 4 Monte-Carlo, 20 000 feste Punkte).
Plattformabhängiges (Löser-Läufe, Evolution) wird in den Tests nur als Band geprüft, nie auf Laufzeit oder Bitgleichheit.
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import mzd_algorithm as A  # noqa: E402
import mzd_constants as C  # noqa: E402
import mzd_evaluation as E  # noqa: E402
from mzd_scenario import generate  # noqa: E402

PATH = ROOT / "mzd_frozen.json"
GRID_NS = (12, 18, 22, 30)
GRID_FAM_R = (("unc", 10), ("unc", 100), ("neg", 10), ("neg", 100))
POS_CELLS = (("pos", 10), ("pos", 100))
E5_CELLS = [(n, m, fam) for n in (18, 22) for fam in ("unc", "neg") for m in (3, 4)]
E5_BUDGETS = (20000, 200000)
E5_INSTANCES, E5_SEEDS = 10, 5
E4_SPECS = (("unc", 10, 6, 6, 6), ("neg", 10, 6, 6, 6), ("unc", 100, 9, 3, 3), ("neg", 100, 9, 3, 3))   # (Familie, R, Instanzen K2, Instanzen K1, Instanzen Raster)
E4_GRIDS = {10: (5, 10, 20), 100: (5, 10)}


def load() -> dict:
    if PATH.exists():
        return json.loads(PATH.read_text(encoding="utf-8"))
    return {"meta": {"ninst": C.NINST, "n_weights": C.N_WEIGHTS, "weight_res": C.WEIGHT_RES, "seed_base": C.SEED_BASE, "erzeuger": "tools/mzd_make_tables.py"}, "grid": {}, "e4": {}, "e5": {}}


def save(data: dict) -> None:
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(PATH)


def grid_cell_spec(n: int, m: int, fam: str):
    """Je Zelle: mit `beliebig` nur bis n = 18 (nicht bei pos, die Gegenprobe braucht es nicht); Stützung (ein LP je Frontpunkt) nur bis n = 22: bei n = 30 und m = 4 hat die Front im Mittel
    über 1000 Punkte (Maximum über 9000), die Stützung würde je Zelle etwa eine Viertelstunde brauchen und ist nicht gemessen."""
    return {"with_beliebig": n <= 18 and fam != "pos", "with_support": n <= 22}


def run_grid(ns, only_missing: bool = True) -> None:
    data = load()
    t_all = time.time()
    cells = [(n, m, fam, R) for n in ns for (fam, R) in GRID_FAM_R for m in (2, 3, 4)]
    cells += [(18, m, fam, R) for (fam, R) in POS_CELLS for m in (2, 3, 4) if 18 in ns]
    for (n, m, fam, R) in cells:
        key = E.cell_key(n, m, fam, R)
        if only_missing and key in data["grid"]:
            continue
        spec = grid_cell_spec(n, m, fam)
        t0 = time.time()
        recs = [E.instance_record(n, m, fam, R, i, **spec) for i in range(C.NINST)]
        data["grid"][key] = recs
        save(data)
        agg = E.aggregate(recs)
        print(f"{key}: |F| Mittel {agg['size_mean']:.1f} (Max {agg['size_max']}), lex falsch {agg['rules']['lex']['wrong']}/30, "
              f"Tschebyscheff anders {agg['rules']['lex']['cheb_diff']}/{agg['rules']['lex']['cheb_pairs']}, nicht unterstützt {agg.get('unsup_mean', float('nan')):.3f}, "
              f"{time.time() - t0:.0f} s ({time.time() - t_all:.0f} s gesamt)", flush=True)
    print("grid fertig", flush=True)


def run_e4() -> None:
    data = load()
    for (fam, R, n2, n1, ng) in E4_SPECS:
        key = f"{fam}|{R}"
        if key in data["e4"]:
            continue
        t0 = time.time()
        out = {"n": 18, "m": 3, "fam": fam, "R": R, "K2": [], "K1": [], "chain": []}
        for g in E4_GRIDS[R]:
            out[f"G{g}"] = []
        for i in range(n2):
            inst = generate(18, 3, fam, R, i)
            F, _ = A.front_dp(inst)
            assert len(F) == len(A.front_enum(inst)), "DP und Aufzählung weichen ab"
            r2 = E.run_e4(inst, F, "K2", 0)
            assert r2["front_complete"] and not r2["aborted"], f"K2 unvollständig {fam} {R} {i}"
            out["K2"].append(r2)
            out["chain"].append(E.run_chain_m2(inst))
            if i < n1:
                r1 = E.run_e4(inst, F, "K1", 0)
                assert r1["front_complete"], f"K1 unvollständig {fam} {R} {i}"
                out["K1"].append(r1)
            if i < ng:
                for g in E4_GRIDS[R]:
                    out[f"G{g}"].append(E.run_e4(inst, F, "Raster", g))
            print(f"e4 {key} Instanz {i}: |F| {len(F)}, K2 {r2['calls']} Aufrufe ({r2['calls'] / len(F):.2f} je Punkt), außerhalb der Front {r2['outside_front']}, {r2['seconds']:.0f} s", flush=True)
        data = load()
        data["e4"][key] = out
        save(data)
        print(f"e4 {key} fertig in {time.time() - t0:.0f} s", flush=True)


def run_e5() -> None:
    data = load()
    for (n, m, fam) in E5_CELLS:
        key = f"{n}|{m}|{fam}"
        if key in data["e5"]:
            continue
        t0 = time.time()
        runs = []
        for i in range(E5_INSTANCES):
            inst = generate(n, m, fam, 100, i)
            F, _ = A.front_dp(inst)
            for s in range(E5_SEEDS):
                rec = E.run_e5_one(inst, F, C.DEFAULT_POP, E5_BUDGETS, (14, n, m, E.FAM_ID[fam], i, s))
                rec.update({"i": i, "s": s})
                runs.append(rec)
            print(f"e5 {key} Instanz {i}: |F| {len(F)}, Anteil bei 20 000: "
                  f"{np.mean([r['budgets']['20000']['found'] / r['budgets']['20000']['P'] for r in runs if r['i'] == i]):.3f}, ({time.time() - t0:.0f} s)", flush=True)
        data = load()
        data["e5"][key] = runs
        save(data)
    print("e5 fertig", flush=True)


# ------------------------------------------------------------------------------------------------------------------------------------------
def check(full: bool = False) -> list:
    """Rechnet Stichproben neu und vergleicht mit der Datei. Rückgabe: Liste der Abweichungen (leer = in Ordnung)."""
    data = load()
    bad = []
    n_idx = C.NINST if full else 2
    for key, recs in data["grid"].items():
        n, m, fam, R = key.split("|")
        n, m, R = int(n), int(m), int(R)
        if not full and n > 18:
            continue
        for i in range(n_idx):
            new = E.instance_record(n, m, fam, R, i, **grid_cell_spec(n, m, fam))
            old = recs[i]
            for field in ("size", "wrong", "dev", "cheb_diff", "proj_dominated", "stair_share_mean", "stair_share_max"):
                if new[field] != old[field]:
                    bad.append((key, i, field, old[field], new[field]))
            if abs(new.get("unsup_share", 0) - old.get("unsup_share", 0)) > 1e-6:
                bad.append((key, i, "unsup_share", old.get("unsup_share"), new.get("unsup_share")))
    for key, cell in data["e4"].items():
        if cell["R"] != 10 and not full:
            continue
        inst = generate(18, 3, cell["fam"], cell["R"], 0)
        F, _ = A.front_dp(inst)
        r2 = E.run_e4(inst, F, "K2", 0)
        old = cell["K2"][0]
        if r2["P"] != old["P"] or not r2["front_complete"] or abs(r2["calls"] - old["calls"]) > 0.15 * old["calls"]:
            bad.append((f"e4 {key}", 0, "K2", old["calls"], r2["calls"]))
    for key, runs in data["e5"].items():
        n, m, fam = key.split("|")
        if not full and (key != "18|3|unc"):
            continue
        inst = generate(int(n), int(m), fam, 100, 0)
        F, _ = A.front_dp(inst)
        new = E.run_e5_one(inst, F, C.DEFAULT_POP, E5_BUDGETS, (14, int(n), int(m), E.FAM_ID[fam], 0, 0))
        old = runs[0]
        for b in E5_BUDGETS:
            fo, fn = old["budgets"][str(b)]["found"], new["budgets"][str(b)]["found"]
            if abs(fo - fn) > max(3, 0.1 * old["budgets"][str(b)]["P"]):
                bad.append((f"e5 {key}", 0, f"found@{b}", fo, fn))
    return bad


def main(argv) -> int:
    if "--check" in argv:
        bad = check("--full" in argv)
        for b in bad:
            print("ABWEICHUNG:", b)
        print("GESAMT: %d Abweichungen" % len(bad))
        return 1 if bad else 0
    if not argv:
        print(__doc__)
        return 2
    what = argv[0]
    if what == "grid":
        ns = GRID_NS
        if "--ns" in argv:
            ns = tuple(int(x) for x in argv[argv.index("--ns") + 1].split(","))
        run_grid(ns)
    elif what == "readme":
        for name in ("nadir", "size", "support", "e4", "e5", "e5_groups"):
            print(f"### {name}\n")
            print(getattr(E, f"readme_{name}_table")())
            print()
    elif what == "e4":
        run_e4()
    elif what == "e5":
        run_e5()
    else:
        print("unbekannter Abschnitt", what)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
