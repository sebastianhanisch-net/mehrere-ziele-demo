"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Aufgabe: Mehrziel-0/1-Rucksack mit m Zielen, alle Ziele maximiert (erfundene Daten): Gegenstände = Sendungen, Gewicht = Ladevolumen U{1..20},
Kapazität = die Hälfte der Gewichtssumme (abgerundet), Ziele = Erlös, Pünktlichkeitsgewinn, Auslastungsgewinn (und ein viertes).
"""

# --- Instanz ---------------------------------------------------------------------------------------------------------------------------------
M_MIN, M_MAX, DEFAULT_M = 2, 4, 3
N_MIN, N_MAX, DEFAULT_N = 8, 22, 18            # Komplexität am Maximum: DP O(n · C · |F|²) mit |F| bis einige hundert (m = 4), Aufzählung 2^n (nur Tests)
R_CHOICES = (10, 100)
DEFAULT_R = 100
W_MAX = 20                                      # Gewichte U{1..20}
CAP_FRACTION_NUM, CAP_FRACTION_DEN = 1, 2       # Kapazität = ⌊Σw / 2⌋
SEED_MAX, DEFAULT_SEED = 999999, 0
NINST = 30                                      # feste Instanzen je Zelle (Instanznummern 0 bis 29); das Zufalls-Seed-Feld wählt die gezeigte Beispielinstanz
SEED_BASE = 20261212

FAMILY_UNC, FAMILY_NEG, FAMILY_POS, FAMILY_CONSTRUCTED, FAMILY_HAND = "unc", "neg", "pos", "konstruiert", "hand"
FAMILY_LABELS = {
    FAMILY_UNC: "unkorreliert",
    FAMILY_NEG: "negativ korreliert",
    FAMILY_POS: "positiv korreliert (nur Gegenprobe)",
    FAMILY_CONSTRUCTED: "konstruiert (Typ je Ziel)",
    FAMILY_HAND: "Handinstanz (5 Gegenstände)",
}
FAMILIES = tuple(FAMILY_LABELS)
DEFAULT_FAMILY = FAMILY_UNC
RANDOM_FAMILIES = (FAMILY_UNC, FAMILY_NEG, FAMILY_POS)
HAND_N, HAND_M = 5, 3                           # die Handinstanz hat fest 5 Gegenstände und 3 Ziele

# --- Auszahlungstabelle, Tschebyscheff -----------------------------------------------------------------------------------------------------
RULES = ("lex", "rand", "beliebig")
RULE_LABELS = {
    "lex": "lexikographisch (Frontpunkt, größte Summe der übrigen Ziele)",
    "rand": "zufälliger Frontpunkt unter den Maximierern",
    "beliebig": "beliebiger Optimierer (kann schwach dominiert sein)",
}
DEFAULT_RULE = "lex"
BELIEBIG_N_MAX = 14                             # 'beliebig' braucht alle zulässigen Vektoren (2^n): live nur bis n = 14
Q_MIN, Q_MAX, DEFAULT_Q = 3, 12, 6              # Auflösung der Gewichtsvektoren a/q im Reiter 'Folge: Tschebyscheff'
N_WEIGHTS = 25                                  # je Instanz: gleiche Gewichte + 24 zufällige (ganzzahlig, Auflösung WEIGHT_RES)
WEIGHT_RES = 60
SUPPORT_MAX_POINTS = 300                        # Stützungs-LP je Punkt nur bis zu dieser Frontgröße (live)

# --- E2: Frontwachstum -----------------------------------------------------------------------------------------------------------------------
E2_N_FROZEN = (12, 18, 22, 30)
E2_GROWTH_N = (8, 12, 16, 20, 24)               # live: Stützen der Wachstumskurve
E2_GROWTH_INST = 5

# --- E3: Darstellung -------------------------------------------------------------------------------------------------------------------------
FORMS = ("Tabelle", "Streudiagramm-Matrix", "Parallelkoordinaten", "3D")
DEFAULT_FORM = "Streudiagramm-Matrix"
T_TABLE_MAX, T_PLOT_MAX = 200, 2000             # Entwurfsgrößen der Obergrenze T (Tabelle: Zeilen, Grafik: Punkte), kein Befund über Lesbarkeit
T_MIN, DEFAULT_T = 20, 200
SELECTIONS = ("Stichprobe (zufällig, fester Zufalls-Seed)", "die ersten T, nach Ziel 1 sortiert")
DEFAULT_SELECTION = SELECTIONS[0]

# --- E4: ε-Constraint bei m = 3 ----------------------------------------------------------------------------------------------------------------
METHODS = ("K2", "K1", "Raster")
METHOD_LABELS = {
    "K2": "K2: Rechteckzerlegung, zweiseitig, disjunkt, zweistufig",
    "K1": "K1: dieselbe Zerlegung, einstufig",
    "Raster": "Raster g × g, zweistufig",
}
DEFAULT_METHOD = "K2"
E4_N_MAX = 18                                   # live nur bis n = 18, R = 10
E4_INST_MAX = 3
E4_GRID_MIN, E4_GRID_MAX, DEFAULT_GRID = 3, 20, 5
E4_DEADLINE_S = 25.0                            # Abbruch der Live-Rechnung (Zähler bis Abbruch)
MILP_TIME_LIMIT_S = 10.0                        # je Löser-Aufruf; Status 1 gilt nicht als Ergebnis

# --- E5: NSGA-II bei m ≥ 3 ---------------------------------------------------------------------------------------------------------------------
E5_BUDGET_MIN, E5_BUDGET_MAX, DEFAULT_BUDGET = 5000, 100000, 20000
E5_POP_MIN, E5_POP_MAX, DEFAULT_POP = 20, 200, 100
E5_SEEDS_MAX, DEFAULT_SEEDS = 5, 3
E5_INST_MAX, DEFAULT_E5_INST = 3, 1
E5_MUT = 1.0                                    # Mutationsrate = E5_MUT / n
E5_PC = 0.9

# --- Farben ----------------------------------------------------------------------------------------------------------------------------------
COLOR_CHOSEN = "#2F6B65"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"
COLOR_BAD = "#c0504d"
COLOR_TRUE = "#2F6B65"

# --- Presets (setzen jeden Regler; was nicht dasteht, bekommt den Standardwert aus SETTING_SPECS) ------------------------------------------------------
GOAL_NAMES = ("Erlös", "Pünktlichkeitsgewinn", "Auslastungsgewinn", "Servicegewinn")
PRESETS = {
    "Handinstanz": {"fam": FAMILY_HAND, "m": 3, "n": N_MIN},
    "Drei Ziele, Nadir falsch": {"fam": FAMILY_UNC, "m": 3, "n": 18, "R": 100},
    "Zwei Ziele: die Tabelle stimmt": {"fam": FAMILY_UNC, "m": 2, "n": 18, "R": 100},
    "Vier Ziele, große Front": {"fam": FAMILY_NEG, "m": 4, "n": 22, "R": 100, "e2_n": 22},
    "Beliebige Wahl bei Gleichstand": {"fam": FAMILY_UNC, "m": 2, "n": 12, "R": 10, "rule": "beliebig", "e2_n": 12},
    "Konstruierte Familie": {"fam": FAMILY_CONSTRUCTED, "m": 3, "n": 18},
}
PRESET_HELP = {
    "Handinstanz": "Fünf erfundene Sendungen, Gewicht je 1, Kapazität 2, drei Ziele: zehn Frontpunkte, das wahre Nadir ist (2, 2, 2), die Tabelle liefert (4, 4, 2). Regler für m, n, R und Zufalls-Seed haben hier keine Wirkung.",
    "Drei Ziele, Nadir falsch": "Zufallsinstanzen mit drei unkorrelierten Zielen (Werte bis 100, 18 Sendungen): die Auszahlungstabelle verfehlt das Nadir in fast allen der 30 Instanzen.",
    "Zwei Ziele: die Tabelle stimmt": "Dieselbe Familie mit zwei Zielen: Mit Frontpunkt-Zeilen trifft die Tabelle das Nadir in allen 30 Instanzen. Fall ohne Effekt.",
    "Vier Ziele, große Front": "Negativ korrelierte Ziele, vier Ziele, 22 Sendungen: die Front hat im Mittel 479,3 Punkte (30 Instanzen; die Beispielinstanz weicht ab), die Projektion auf zwei Ziele zeigt nur einen Teil davon.",
    "Beliebige Wahl bei Gleichstand": "Zwei Ziele, Werte bis 10, 12 Sendungen, Zeilen der Tabelle als beliebiger Optimierer gewählt (nicht als Frontpunkt): Gleichstände machen die Tabelle auch bei zwei Zielen falsch.",
    "Konstruierte Familie": "Konstruierte Instanz (Gegenstand je Ziel, Gewicht 1, Kapazität ⌊n/2⌋): Die Frontgröße ist der Koeffizient eines Polynomprodukts. R und Zufalls-Seed haben hier keine Wirkung.",
}
