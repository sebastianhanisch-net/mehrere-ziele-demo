# Drei und mehr Ziele: Nadir-Falle, Frontwachstum, ε-Constraint und Evolution – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-mehrere-ziele-demo.streamlit.app/)**

Stück 5 der Linie „Mehrziel exakt“ in der „Konzepte“-Reihe von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning. Die Linie fragt, was sich ändert, wenn aus zwei Zielen drei oder vier werden und die
Front eines diskreten Problems nicht mehr eine Kurve ist. Bereits veröffentlichte Demos mit zwei Zielen: [multicriteria-demo](https://sebastianhanisch-multicriteria-demo.streamlit.app/), [nsga2-demo](https://sebastianhanisch-nsga2-demo.streamlit.app/) und
[moead-demo](https://sebastianhanisch-moead-demo.streamlit.app/). Die übrigen Stücke der Linie (zwei-kriterien-demo, Pareto-Front, ε-Constraint, Tschebyscheff bei zwei Zielen) sind hier nur dem Namen nach genannt, ohne Verweis.
Das Vehikel ist ein **Mehrziel-Rucksack** mit erfundenen Daten: n Sendungen mit Ladevolumen 1 bis 20, die Hälfte der Gesamtmenge als Kapazität, m = 2 bis 4 Ziele (Erlös, Pünktlichkeitsgewinn, Auslastungsgewinn, Servicegewinn), alle maximiert.
Die App gibt keine Beratung; sie zeigt Rechenverhalten an erfundenen Beispielen.

Repository: `github.com/sebastianhanisch-net/mehrere-ziele-demo`, App-Adresse `sebastianhanisch-mehrere-ziele-demo`.

## Warum dieses Problem

**Kernfrage:** Was geht verloren, wenn man Werkzeuge für zwei Ziele auf drei und vier Ziele überträgt? Fünf Experimente messen es an Zufallsinstanzen mit bekannter exakter Front (dynamische Programmierung, n ≤ 30) und an einer Handinstanz mit fünf Sendungen:

1. **Auszahlungstabelle und Nadir:** Bei zwei Zielen trifft die Tabelle das Nadir (bei Frontpunkt-Zeilen), bei drei und mehr Zielen in den gemessenen Zufallsfamilien (unkorreliert, negativ korreliert) in den meisten Instanzen nicht; Folge für die Tschebyscheff-Wahl.
2. **Frontwachstum und Stützung:** wie schnell die Front wächst und welcher Anteil der Punkte für eine reine Gewichtssumme unsichtbar ist.
3. **Darstellung:** wie wenig eine Projektion auf zwei Ziele von der Front zeigt.
4. **ε-Constraint bei drei Zielen:** Löser-Aufrufe je Frontpunkt für zwei Zerlegungen und ein festes Raster.
5. **NSGA-II bei drei und vier Zielen:** welchen Anteil der Front die Evolution mit einem Budget findet und welche Punkte fehlen.

## Befunde und Korrekturen gegenüber dem Plan

Alle Zahlen des Plans stammen aus einer Vormessung mit anderem Zufallsstrom (numpy); sie sind hier **neu gemessen** (SplitMix64, 30 feste Instanzen je Zelle) und weichen teilweise ab:

* **`negativ korreliert` bei m = 2 ist nicht die Familie der Zwei-Ziele-Demos.** Hier haben alle Ziele einer Sendung eine bis auf Rauschen (±⌊R/10⌋ je Ziel) konstante Summe; in den Nachbar-Demos ist nur das zweite Ziel verrauscht. Zahlen der Nachbar-Demos gelten für diese Familie nicht.
* **Anteil nicht unterstützter Punkte, negativ korreliert, Werte bis 100:** Die Vormessung nannte die Anteile bei n ≤ 22 flach (0,725 / 0,722 / 0,725 bei n = 18). Gemessen hier: 0,708 / 0,789 / 0,744 bei n = 18; der Schritt von zwei auf drei Ziele steigt klar (z = 3,7), der von drei auf vier nicht unterscheidbar. Ob der Unterschied am Zufallsstrom oder an der Familiendefinition liegt, ist nicht geklärt.
* **K1 braucht in der Summe über dieselben Instanzen weniger Löser-Aufrufe je Frontpunkt als K2** (siehe Experiment 4); der Plan hatte K2 als Referenz gesetzt.
* **HiGHS meldete bei Werten bis 100 auf einzelnen Teilproblemen „Status 4 (Solve error)“.** Solche Aufrufe werden einmal ohne Presolve wiederholt, der Zähler `retries` hält das fest; die Wiederholung zählt nicht als eigener Löser-Aufruf (2 Wiederholungen in der Zelle unkorreliert, Werte bis 100; in den Zellen mit Werten bis 10, die ohne diese Wiederholung liefen, trat kein Status 4 auf); jede Antwort wird gegen die Nebenbedingungen und die exakte Front geprüft, ein anderer Status als 0 bleibt ein Fehler, nie ein „unzulässig“.
* **Stützung nur bis n = 22** (ein LP je Frontpunkt). Bei n = 30 sind Frontgröße, Tabelle, Tschebyscheff und Projektion gemessen, die Stützung nicht.
* **Mitte oder Rand?** Eine vermutete „Mitte fehlt am häufigsten“ gilt nicht: In keiner der acht gemessenen Zellen hat die Mitte den kleinsten Anteil gefundener Punkte; in sechs Zellen sind es die Extrempunkte, in zwei (m = 3, unkorreliert) der Rand (Experiment 5). Die Anteile stammen aus nur 10 Instanzen je Zelle (je fünf Läufe gepoolt); ob Extrempunkte oder Rand den kleinsten Anteil haben, ist bei den unkorrelierten Zellen mit n = 18, m = 3 und n = 22, m = 3 und 4 nicht gesichert.

Jeder Wert der Plan-Vormessung gegen die neue Messung steht in `tests/test_claims.py` (Abschnitt „Vergleich mit dem Plan“).

## Modell

n Sendungen i mit Gewicht (Ladevolumen) $w_i \in \{1,\dots,20\}$, Kapazität $c = \lfloor \sum_i w_i / 2 \rfloor$, m Ziele mit ganzzahligen Werten $p_{ik} \in \{1,\dots,R\}$, R = 10 oder 100; alle Ziele werden maximiert.
**Front** = Menge der verschiedenen nichtdominierten Zielvektoren (gleiche Vektoren zählen einmal). **Ideal** = Zeilenmaxima der Front, **wahres Nadir** = ihr Spaltenminimum. Die **Auszahlungstabelle** hat je Ziel eine Zeile (eine Lösung, die dieses Ziel maximiert); ihr Nadir ist das Spaltenminimum der Zeilen.
Regeln für die Zeilen: `lex` (unter den Maximierern der mit der größten Summe der übrigen Ziele; bei Gleichstand der lexikographisch größte Vektor), `rand` (zufälliger Frontpunkt unter den Maximierern), `beliebig` (zufälliger verschiedener Vektor unter allen zulässigen Maximierern; kann schwach dominiert sein).
**Tschebyscheff:** $z = \text{Ideal} + 1$, $D = z - \text{Nadir}$ (mindestens 1), gewählt wird der Frontpunkt mit $\min \max_k a_k (z_k - f_k)/D_k$; bei Gleichstand die kleinste Summe der $g_k$, dann der lexikographisch kleinste Vektor (exakte Ganzzahlrechnung auf gemeinsamem Nenner).
**Unterstützt:** es gibt $\lambda_k > 0$, für die der Punkt die Gewichtssumme $\lambda \cdot f$ über die Front maximiert (Gleichstand erlaubt); ab m = 3 ist das etwas anderes als „schwach unterstützt“ ($\lambda \ge 0$). Die vollständigen Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

Familien: `unkorreliert` (Werte unabhängig), `negativ korreliert` (Summe der Ziele je Sendung bis auf Rauschen konstant; Aufteilung zufällig auf dem Simplex, wobei Aufteilungen mit einem Wert über R verworfen werden, also nur abgeschnitten gleichverteilt; dazu Rauschen ±⌊R/10⌋ je Ziel), `positiv korreliert` (nur Gegenprobe), `konstruiert` (Sendung j vom Typ j mod m: Wert 5 im eigenen Ziel, 1 sonst; Gewicht 1; Kapazität ⌊n/2⌋; die Frontgröße ist der Koeffizient eines Polynomprodukts) und die **Handinstanz** (fünf Sendungen, drei Ziele, zehn Frontpunkte, von Hand gerechnet).

## Methodik

* **Front:** dynamische Programmierung über der Kapazität mit m-dimensionaler Dominanz; in den Tests gleich der Aufzählung aller Teilmengen und einer reinen Python-Definition.
* **Zählen:** je Zelle (n, Familie, R, m) 30 feste Instanzen (Nummern 0 bis 29); der Zufalls-Seed-Regler der App wählt nur die gezeigte Beispielinstanz. Jede Tabelle nennt Zähler, Nenner und Verfahren; Einheiten werden nicht gemischt.
* **Tschebyscheff:** je Instanz 25 Gewichte (gleiche Gewichte und 24 zufällige ganzzahlige, Auflösung 60), also 750 (Instanz, Gewicht)-Paare je Zelle. Gemessen wird nur, ob die Wahl mit dem Tabellen-Nadir ein **anderer** Punkt ist, nicht, ob ein schlechterer.
* **Stützung:** ein LP je Frontpunkt mit Schnittebenen (Toleranz 1e-9, nicht exakt); in den Tests gegengeprüft mit der konvexen Hülle und einem Gewichtsraster. Anteil je Instanz, dann gemittelt über die Instanzen; z-Wert eines Schritts = Differenz ÷ √(SE² + SE²), SE = SD ÷ √30; |z| < 2 gilt als nicht unterscheidbar (vor dem Lauf festgelegt).
* **ε-Constraint, m = 3:** `scipy.optimize.milp` (HiGHS, Lücke 0, jede Antwort geprüft; Status 0 gilt nicht als Beweis, die Front wird gegen die DP-Front verglichen). K2 = Rechteckzerlegung, zweiseitig, disjunkt, zweistufig; K1 = dieselbe Zerlegung einstufig; Raster g × g, zweistufig. **Zähleinheit Löser-Aufrufe:** jede MIP-Lösung einzeln (Stufe 1 und 2 getrennt, ein unzulässiges Teilproblem = 1 Aufruf); getrennt davon Skalarisierungen (Teilprobleme) und Rückgaben außerhalb der Front.
* **NSGA-II, m ≥ 3:** Population 100, binäre Turnierselektion, uniformer Crossover (0,9), Bit-Flip 1/n, Reparatur mit zufällig gewichtetem Verhältnis, Duplikate im Zielraum entfernt, unbegrenztes Archiv; Zähleinheit Auswertungen; nicht abgestimmt; n ≤ 22. Hypervolumen-Verhältnis (Archiv ÷ Front) mit Referenz wahres Nadir − 1: m = 3 exakt, m = 4 Monte-Carlo mit 20 000 festen Punkten.
* **Eingefroren** (`mzd_frozen.json`, Erzeuger `tools/mzd_make_tables.py`, Prüfung mit `--check`): die Raster der Experimente 1 bis 3 (n = 12, 18, 22, 30), Experiment 4 (n = 18, m = 3) und Experiment 5 (10 Instanzen × 5 Zufalls-Seeds). In der App läuft live, was in wenigen Sekunden fertig ist; teure Teile stehen hinter Knöpfen mit Zeitangabe.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `mzd_frozen.json` und werden in `tests/test_claims.py` aus dieser Datei neu gerechnet; die Tabellen unten sind wörtlich dieselben, die der Test aus der Datei erzeugt. Jede Aussage gilt nur für die genannten Zellen (Familie, R, n, m), nicht darüber hinaus.

### Experiment 1: Die Auszahlungstabelle (Regel `lex`)

* **Bei zwei Zielen stimmt die Tabelle:** in allen 16 Zellen mit m = 2 (n = 12, 18, 22, 30; unkorreliert und negativ korreliert; Werte bis 10 und 100) ist das Tabellen-Nadir in 0 von 30 Instanzen falsch (Regeln `lex` und `rand`), und Tschebyscheff wählt in 0 von 750 Paaren einen anderen Punkt. Voraussetzung: Zeilen sind Frontpunkte.
* **Bei drei und vier Zielen ist die Tabelle in vielen Instanzen falsch:** in den 24 Zellen mit m ≥ 3 und n ≥ 18 in 23 bis 30 von 30 Instanzen, in den 8 Zellen mit n = 12 in 18 bis 30 von 30. Die Spanne zwischen Ideal und Nadir ist im Mittel 7,0 % bis 14,9 % zu klein (Mittel je Zelle, n ≥ 18, m ≥ 3); der größte Einzelwert (Instanz, Ziel) ist 59,1 % bei n ≥ 18 (74,1 % bei n = 12). Das Tabellen-Nadir ist bei Frontpunkt-Zeilen nie schlechter als das wahre.
* **Tschebyscheff wählt mit dem Tabellen-Nadir einen anderen Punkt** in 23,9 % bis 54,8 % der 750 Paare (m ≥ 3, n ≥ 18) und in 10,8 % bis 31,6 % (m ≥ 3, n = 12). „Anderer Punkt“ heißt nicht „schlechterer Punkt“; das ist nicht gemessen.
* **Gegenfall 1 (Zeilen nicht als Frontpunkt gewählt):** mit der Regel `beliebig` ist die Tabelle auch bei **zwei** Zielen falsch: von 30 Instanzen bei n = 12 in 10 / 2 / 11 / 2 und bei n = 18 in 11 / 4 / 16 / 1 (Reihenfolge unkorreliert 10, unkorreliert 100, negativ 10, negativ 100), und dann nie besser als das wahre Nadir.
* **Gegenfall 2 (positiv korreliert, n = 18, nur Gegenprobe):** Die Fronten sind winzig (Mittel 1,3 bis 2,8 Punkte), die Tabelle ist bei m = 2 in 0 von 30 falsch, bei m = 3 in 0 und 1, bei m = 4 in 2 und 10 (Werte bis 10 und 100).

Je Zelle „Tabelle falsch (von 30) / anderer Tschebyscheff-Punkt (von 750)“:

| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 |
|---|---|---|---|---|
| 12 | unkorreliert, 10 | 0 / 0 | 18 / 81 | 28 / 169 |
| 12 | unkorreliert, 100 | 0 / 0 | 24 / 127 | 28 / 178 |
| 12 | negativ korreliert, 10 | 0 / 0 | 26 / 183 | 29 / 190 |
| 12 | negativ korreliert, 100 | 0 / 0 | 28 / 217 | 30 / 237 |
| 18 | unkorreliert, 10 | 0 / 0 | 23 / 200 | 26 / 186 |
| 18 | unkorreliert, 100 | 0 / 0 | 28 / 179 | 29 / 236 |
| 18 | negativ korreliert, 10 | 0 / 0 | 27 / 233 | 30 / 263 |
| 18 | negativ korreliert, 100 | 0 / 0 | 29 / 333 | 30 / 329 |
| 22 | unkorreliert, 10 | 0 / 0 | 26 / 200 | 28 / 299 |
| 22 | unkorreliert, 100 | 0 / 0 | 29 / 244 | 30 / 311 |
| 22 | negativ korreliert, 10 | 0 / 0 | 29 / 268 | 30 / 288 |
| 22 | negativ korreliert, 100 | 0 / 0 | 30 / 319 | 30 / 318 |
| 30 | unkorreliert, 10 | 0 / 0 | 27 / 226 | 30 / 306 |
| 30 | unkorreliert, 100 | 0 / 0 | 29 / 289 | 30 / 334 |
| 30 | negativ korreliert, 10 | 0 / 0 | 27 / 256 | 29 / 339 |
| 30 | negativ korreliert, 100 | 0 / 0 | 29 / 381 | 30 / 411 |

### Experiment 2: Frontgröße und Stützung

* **Die Front wächst mit m und n:** bei n = 30 ist sie bei drei Zielen im Mittel das 4,4- bis 7,0-Fache (Verhältnis der Zellenmittel, vier Zellen) und bei vier Zielen das 19,3- bis 30,4-Fache der Front bei zwei Zielen; bei n = 12 das 2,1- bis 2,9-Fache und 3,7- bis 4,5-Fache. Größte gemessene Front: 5591 Punkte (negativ korreliert, Werte bis 100, n = 30, m = 4).
* **Bei n = 30, m ≥ 3 (240 Instanzen)** haben 180 mehr als 100, 56 mehr als 500, 10 mehr als 2000 und 2 mehr als 5000 Punkte; bei n ≤ 22 (720 Instanzen) 166, 15, 1 und 0.
* **Gegenfall (positiv korreliert, n = 18, Gegenprobe):** die Front bleibt bei 1,3 bis 2,8 Punkten im Mittel klein.
* **Anteil nicht unterstützter Punkte** (Mittel je Instanz): bei n ≤ 22 und m = 2 → 3 steigt er in 10 von 12 Zellen klar (z ≥ 2), von m = 3 → 4 in 3 von 12; insgesamt 13 von 24 Schritten steigen klar, 11 sind nicht unterscheidbar (|z| < 2), keiner fällt klar; beide Schritte steigen klar in 3 von 12 Zellen. Der Anteil steigt also nicht überall: Gegenfälle sind negativ korreliert mit Werten bis 100 bei n = 12 (0,502 / 0,511 / 0,525) und n = 18 (0,708 / 0,789 / 0,744; der Schritt 3 → 4 fällt, aber nicht unterscheidbar).
* Instanzen ohne einen einzigen nicht unterstützten Punkt (n ≥ 18, 8 Zellen mit je 30 Instanzen): 16 von 240 bei m = 2, 2 von 240 bei m = 3, 1 von 240 bei m = 4.

Frontgröße je Zelle, Mittel (Maximum) über 30 Instanzen:

| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 |
|---|---|---|---|---|
| 12 | unkorreliert, 10 | 4,1 (8) | 8,4 (24) | 15,0 (31) |
| 12 | unkorreliert, 100 | 5,1 (12) | 12,6 (33) | 23,3 (96) |
| 12 | negativ korreliert, 10 | 6,9 (13) | 20,1 (52) | 25,9 (59) |
| 12 | negativ korreliert, 100 | 10,8 (29) | 27,7 (94) | 46,3 (121) |
| 18 | unkorreliert, 10 | 5,6 (10) | 17,7 (34) | 39,6 (116) |
| 18 | unkorreliert, 100 | 9,2 (21) | 33,1 (65) | 85,7 (478) |
| 18 | negativ korreliert, 10 | 11,1 (20) | 43,0 (91) | 109,2 (290) |
| 18 | negativ korreliert, 100 | 24,7 (51) | 100,4 (256) | 201,2 (625) |
| 22 | unkorreliert, 10 | 7,2 (12) | 27,8 (65) | 101,9 (254) |
| 22 | unkorreliert, 100 | 13,0 (23) | 51,8 (169) | 132,7 (331) |
| 22 | negativ korreliert, 10 | 13,5 (20) | 77,8 (191) | 244,7 (1009) |
| 22 | negativ korreliert, 100 | 36,1 (63) | 167,3 (564) | 479,3 (3192) |
| 30 | unkorreliert, 10 | 10,5 (20) | 46,8 (87) | 228,5 (673) |
| 30 | unkorreliert, 100 | 19,5 (42) | 124,7 (426) | 376,1 (663) |
| 30 | negativ korreliert, 10 | 21,8 (35) | 126,5 (334) | 524,3 (1391) |
| 30 | negativ korreliert, 100 | 58,4 (114) | 409,6 (1452) | 1774,6 (5591) |

Anteil nicht unterstützter Punkte (Mittel je Instanz) und z-Werte der Schritte, n ≤ 22:

| n | Familie, Werte bis | m = 2 | m = 3 | m = 4 | z (2 → 3) | z (3 → 4) |
|---|---|---|---|---|---|---|
| 12 | unkorreliert, 10 | 0,169 | 0,235 | 0,322 | 1,6 | 1,9 |
| 12 | unkorreliert, 100 | 0,258 | 0,365 | 0,397 | 2,1 | 0,7 |
| 12 | negativ korreliert, 10 | 0,325 | 0,431 | 0,465 | 2,2 | 0,7 |
| 12 | negativ korreliert, 100 | 0,502 | 0,511 | 0,525 | 0,2 | 0,3 |
| 18 | unkorreliert, 10 | 0,265 | 0,375 | 0,404 | 2,6 | 0,7 |
| 18 | unkorreliert, 100 | 0,440 | 0,612 | 0,654 | 4,1 | 1,5 |
| 18 | negativ korreliert, 10 | 0,481 | 0,587 | 0,665 | 2,7 | 2,2 |
| 18 | negativ korreliert, 100 | 0,708 | 0,789 | 0,744 | 3,7 | -1,9 |
| 22 | unkorreliert, 10 | 0,274 | 0,492 | 0,614 | 4,9 | 3,7 |
| 22 | unkorreliert, 100 | 0,506 | 0,649 | 0,720 | 3,5 | 2,7 |
| 22 | negativ korreliert, 10 | 0,500 | 0,689 | 0,708 | 6,2 | 0,5 |
| 22 | negativ korreliert, 100 | 0,779 | 0,826 | 0,814 | 2,8 | -0,5 |

### Experiment 3: Darstellung

* **Eine Projektion auf zwei Ziele zeigt nur einen Teil der Front:** bei n ≥ 18 sind in der Projektion auf ein Zielpaar im Mittel 63,8 % bis 91,6 % der Frontpunkte dominiert (m = 3) und 79,0 % bis 97,7 % (m = 4); die Treppe aus nichtdominierten Projektionen zeigt im Mittel 8,4 % bis 36,2 % (m = 3) und 2,3 % bis 20,3 % (m = 4) der Punkte (Zellenmittel über Zielpaare und Instanzen; zusammenfallende Projektionen zählen einmal).
* Die Grenzen 200 Zeilen (Tabelle) und 2000 Punkte (Grafik) sind **Entwurfsgrößen**, kein Befund über Lesbarkeit.

### Experiment 4: ε-Constraint bei drei Zielen (n = 18)

| Zelle (n = 18, m = 3) | Verfahren | Instanzen | Löser-Aufrufe ÷ Frontpunkte | je Instanz | Skalarisierungen | Rückgaben außerhalb der Front | Front vollständig |
|---|---|---|---|---|---|---|---|
| unkorreliert, 10 | K2 | 6 | 804 ÷ 126 = 6,38 | 5,3 bis 10,5 | 458 | 220 | 6 von 6 |
| unkorreliert, 10 | K1 | 6 | 649 ÷ 126 = 5,15 | 4,0 bis 7,1 | 649 | 382 | 6 von 6 |
| unkorreliert, 10 | Raster 5 × 5 | 6 | 293 ÷ 126 = 2,33 | 1,4 bis 4,5 | 150 | 0 | 0 von 6 |
| unkorreliert, 10 | Raster 10 × 10 | 6 | 1179 ÷ 126 = 9,36 | 5,7 bis 18,0 | 600 | 0 | 0 von 6 |
| unkorreliert, 10 | Raster 20 × 20 | 6 | 4746 ÷ 126 = 37,67 | 23,1 bis 72,4 | 2400 | 0 | 0 von 6 |
| unkorreliert, 10 | Kette bei m = 2 | 6 | 74 ÷ 34 = 2,18 | 2,1 bis 2,3 | – | – | 6 von 6 |
| negativ korreliert, 10 | K2 | 6 | 953 ÷ 248 = 3,84 | 2,6 bis 6,2 | 534 | 171 | 6 von 6 |
| negativ korreliert, 10 | K1 | 6 | 630 ÷ 248 = 2,54 | 1,5 bis 4,7 | 630 | 257 | 6 von 6 |
| negativ korreliert, 10 | Raster 5 × 5 | 6 | 290 ÷ 248 = 1,17 | 0,5 bis 3,1 | 150 | 0 | 0 von 6 |
| negativ korreliert, 10 | Raster 10 × 10 | 6 | 1177 ÷ 248 = 4,75 | 2,2 bis 12,3 | 600 | 0 | 0 von 6 |
| negativ korreliert, 10 | Raster 20 × 20 | 6 | 4739 ÷ 248 = 19,11 | 8,9 bis 49,6 | 2400 | 0 | 0 von 6 |
| negativ korreliert, 10 | Kette bei m = 2 | 6 | 88 ÷ 41 = 2,15 | 2,1 bis 2,3 | – | – | 6 von 6 |
| unkorreliert, 100 | K2 | 9 | 5434 ÷ 278 = 19,55 | 4,8 bis 45,3 | 3215 | 1941 | 9 von 9 |
| unkorreliert, 100 | K1 | 3 | 570 ÷ 60 = 9,50 | 5,6 bis 11,1 | 570 | 262 | 3 von 3 |
| unkorreliert, 100 | Raster 5 × 5 | 3 | 145 ÷ 60 = 2,42 | 1,6 bis 3,4 | 75 | 0 | 0 von 3 |
| unkorreliert, 100 | Raster 10 × 10 | 3 | 588 ÷ 60 = 9,80 | 6,5 bis 14,0 | 300 | 0 | 0 von 3 |
| unkorreliert, 100 | Kette bei m = 2 | 9 | 195 ÷ 93 = 2,10 | 2,1 bis 2,3 | – | – | 9 von 9 |
| negativ korreliert, 100 | K2 | 9 | 21151 ÷ 913 = 23,17 | 6,9 bis 41,4 | 11620 | 8618 | 9 von 9 |
| negativ korreliert, 100 | K1 | 3 | 4384 ÷ 242 = 18,12 | 6,6 bis 22,4 | 4384 | 3432 | 3 von 3 |
| negativ korreliert, 100 | Raster 5 × 5 | 3 | 142 ÷ 242 = 0,59 | 0,4 bis 0,9 | 75 | 0 | 0 von 3 |
| negativ korreliert, 100 | Raster 10 × 10 | 3 | 583 ÷ 242 = 2,41 | 1,4 bis 3,8 | 300 | 0 | 0 von 3 |
| negativ korreliert, 100 | Kette bei m = 2 | 9 | 221 ÷ 106 = 2,08 | 2,1 bis 2,2 | – | – | 9 von 9 |

* Löser-Aufrufe ÷ Frontpunkte steigen vom Fall m = 2 (Kette, (2P + 1) Aufrufe je Instanz) zu m = 3 bei K2 deutlich und streuen stark von Instanz zu Instanz (Spalte „je Instanz“); die Zeilen mit verschiedenen Instanzzahlen sind nicht untereinander vergleichbar, Vergleiche nur bei gleichen Instanzen.
* **K1 braucht in der Summe über dieselben Instanzen weniger Löser-Aufrufe als K2** (in allen vier Zellen; je Instanz in 15 von 18 Fällen; K2 über dieselben ersten Instanzen gerechnet wie K1, im Test belegt), liefert dabei in drei der vier Zellen mehr Rückgaben außerhalb der Front (in der Zelle unkorreliert, Werte bis 100: gleich viele, 262); beide finden in allen Zellen die ganze Front. Die Rückgaben außerhalb der Front sind dominierte Vektoren der Teilrechtecke.
* **K2 ist eine einfache Zerlegung:** Sie teilt nur das Rechteck, in dem der Vektor gefunden wurde, und braucht in den vier Zellen 2,2 bis 12,7 Teilprobleme (Skalarisierungen) je Frontpunkt. Dächert und Klamroth geben für drei Ziele eine Zerlegung an, die mit dem ε-Constraint-Verfahren (bei bekannten Schranken und passender Reihenfolge der Suchboxen) höchstens 2 · |Y_N| − 1 Teilprobleme braucht (|Y_N|: Zahl der Frontpunkte); sie ist hier nicht umgesetzt und nicht gemessen.
* Das feste Raster findet in keiner der gemessenen Zellen die ganze Front: mit 5 × 5 bis 20 × 20 Schranken (bei Werten bis 100 nur 5 × 5 und 10 × 10) fehlen Punkte, auch wenn die Aufrufzahl je Frontpunkt steigt. Ein Raster über alle ganzzahligen Schranken ist nicht gemessen.
* **Nicht gemessen:** die einseitige Fassung der Schranken und die adaptiven Verfahren der Literatur; eine Aufrufzahl ist keine Zeitangabe.

### Experiment 5: NSGA-II bei drei und vier Zielen

Anteil gefundener Frontpunkte (Mittel über 10 Instanzen × 5 Zufalls-Seeds), n ≤ 22, Population 100, nicht abgestimmt:

| n | m | Familie (Werte bis 100) | Front (Mittel) | gefunden bei 20 000 (Mittel, Minimum) | ganze Front bei 20 000 | gefunden bei 200 000 (Mittel, Minimum) | ganze Front bei 200 000 | Hypervolumen-Verhältnis bei 20 000 (Mittel, Minimum) |
|---|---|---|---|---|---|---|---|---|
| 18 | 3 | unkorreliert | 30,7 | 0,994 (0,933) | 42 von 50 | 1,000 (1,000) | 50 von 50 | 1,0000 (0,9994) |
| 18 | 4 | unkorreliert | 76,5 | 0,982 (0,932) | 17 von 50 | 1,000 (1,000) | 50 von 50 | 0,9997 (0,9972) |
| 18 | 3 | negativ korreliert | 99,6 | 0,974 (0,842) | 23 von 50 | 1,000 (0,991) | 47 von 50 | 0,9996 (0,9964) |
| 18 | 4 | negativ korreliert | 169,5 | 0,965 (0,922) | 2 von 50 | 0,999 (0,993) | 44 von 50 | 0,9993 (0,9963) |
| 22 | 3 | unkorreliert | 52,5 | 0,953 (0,862) | 12 von 50 | 0,999 (0,977) | 48 von 50 | 0,9994 (0,9939) |
| 22 | 4 | unkorreliert | 146,7 | 0,900 (0,817) | 0 von 50 | 0,999 (0,991) | 41 von 50 | 0,9974 (0,9921) |
| 22 | 3 | negativ korreliert | 204,9 | 0,908 (0,648) | 0 von 50 | 0,997 (0,978) | 32 von 50 | 0,9985 (0,9925) |
| 22 | 4 | negativ korreliert | 312,4 | 0,875 (0,741) | 3 von 50 | 0,996 (0,979) | 21 von 50 | 0,9973 (0,9898) |

* Bei 20 000 Auswertungen findet NSGA-II im Mittel 0,908 bis 0,994 der Front bei m = 3 und 0,875 bis 0,982 bei m = 4 (n = 18 und 22), die ganze Front in 0 bis 42 von 50 Läufen je Zelle; bei 200 000 Auswertungen 0,996 bis 1,000.
* Das Hypervolumen-Verhältnis liegt bei 20 000 Auswertungen im Mittel bei mindestens 0,9973 und im Minimum bei mindestens 0,9898; es **verdeckt** damit, dass im Mittel bis zu rund ein Achtel der Frontpunkte fehlt (Minimum eines einzelnen Laufs: 0,648 der Front).
* Gegenfall: je kleiner n und m bei gleicher Familie, desto vollständiger (n = 18, m = 3, unkorreliert: 0,994, 42 von 50 Läufen mit ganzer Front).

Anteil gefundener Punkte nach Gruppe bei 20 000 Auswertungen (Summe über alle Läufe der Zelle; Extrempunkte = ein Ziel am Ideal; Mitte und Rand = unteres und oberes Drittel nach der Unwucht max u − min u mit u auf [Nadir, Ideal] normiert):

| n | m | Familie | Extrempunkte | Mitte (unteres Drittel der Unwucht) | Rand (oberes Drittel der Unwucht) |
|---|---|---|---|---|---|
| 18 | 3 | unkorreliert | 99,3 % (149 von 150) | 99,8 % (489 von 490) | 98,7 % (548 von 555) |
| 18 | 4 | unkorreliert | 90,5 % (190 von 210) | 99,8 % (1257 von 1260) | 95,8 % (1250 von 1305) |
| 18 | 3 | negativ korreliert | 89,4 % (143 von 160) | 97,2 % (1599 von 1645) | 93,5 % (1580 von 1690) |
| 18 | 4 | negativ korreliert | 87,0 % (174 von 200) | 98,0 % (2753 von 2810) | 92,8 % (2650 von 2855) |
| 22 | 3 | unkorreliert | 89,7 % (139 von 155) | 98,6 % (838 von 850) | 87,7 % (811 von 925) |
| 22 | 4 | unkorreliert | 79,1 % (170 von 215) | 96,9 % (2359 von 2435) | 79,8 % (1967 von 2465) |
| 22 | 3 | negativ korreliert | 80,7 % (121 von 150) | 87,0 % (2958 von 3400) | 89,4 % (3081 von 3445) |
| 22 | 4 | negativ korreliert | 66,8 % (137 von 205) | 84,6 % (4380 von 5180) | 82,8 % (4354 von 5260) |

Die Mitte hat in keiner der acht Zellen den kleinsten Anteil (bei nur 10 Instanzen je Zelle; bei n = 22, m = 3, negativ korreliert liegt sie unter dem Rand und könnte bei anderen Instanzen den kleinsten Anteil haben); der kleinste Anteil liegt in sechs Zellen bei den Extrempunkten und in zwei Zellen (m = 3, unkorreliert, n = 18 und 22) beim Rand. Bei n = 22, m = 4, unkorreliert liegen Extrempunkte (79,1 %) und Rand (79,8 %) nahe beieinander; bei n = 22, m = 3, negativ korreliert hat die Mitte (87,0 %) weniger als der Rand (89,4 %).

## Aus der Literatur (Zusammenfassung gelesen, nicht am Original geprüft)

* Ehrgott und Tenfelde-Podehl (2003): Nadirwerte sind bei mehr als zwei Zielen schwerer zu bestimmen als Idealwerte (Zusammenfassung gelesen). Dass die Auszahlungstabelle das Nadir überschätzen kann, stand nicht in der gelesenen Zusammenfassung; die Demo misst es in Experiment 1.
* Kirlik und Sayın (2014): Suche über Rechtecke mit zweistufiger Optimierung je Rechteck für diskrete Mehrziel-Aufgaben, verglichen in Löser-Aufrufen (Zusammenfassung gelesen).
* Laumanns, Thiele und Zitzler (2005): adaptives ε-Constraint-Verfahren mit O(k^(m−1)) Aufrufen bei k gefundenen Punkten; ein starres Raster kann dagegen exponentiell viele Teilprobleme lösen (Zusammenfassung gelesen).
* Dächert und Klamroth (2014, arXiv 1305.5266): höchstens 2 · |Y_N| − 1 Teilprobleme bei drei Zielen mit dem ε-Constraint-Verfahren und passender Reihenfolge der Suchboxen (Zusammenfassung, Einleitung und Abschnitt 4 gelesen).
* Deb, Pratap, Agarwal und Meyarivan (2002): NSGA-II (Zusammenfassung gelesen). Haimes u. a. (1971): ε-Constraint (nur sekundär gesehen).
Diese Werte aus der Literatur sind keine Messung dieser Demo; die Obergrenzen der Literatur sind keine Behauptung über die hier gemessenen Zellen.

## Ehrliche Grenzen

* Nur erfundene Daten, nur dieser Rucksack (Gewichte 1 bis 20, halbe Kapazität), nur gemessene Zellen. Die Zufallsfamilien sind eine Kontrolle; andere Familien, Kapazitäten oder Aufgaben können andere Zahlen geben.
* Das wahre Nadir braucht die ganze Front; sie ist bis n = 30 gerechnet. Stützung nur bis n = 22.
* Experiment 4 ist n = 18, m = 3; Experiment 5 ist n ≤ 22 und nicht abgestimmt. Die Rechenzeit auf Streamlit Cloud ist nicht gemessen.
* HiGHS-Status: siehe oben (der Wiederholungsversuch nach Status 4 zählt nicht als Löser-Aufruf); jede Lösung wird gegen die Nebenbedingungen geprüft und die gefundene Front gegen die DP-Front; der einzelne Aufruf gegen die Aufzählung nur in den Tests auf Mini-Instanzen (n ≤ 11).
* Die Anzeige wurde nur mit dem automatisierten App-Test (AppTest) geprüft, nicht mit Mausklicks im Browser.

## Verifikation

Testzahl: 197 (Stand `pytest --collect-only`).

- **Kern** (`tests/test_algorithm.py`, `tests/test_edge_cases.py`): jede Einheit an der Handinstanz von Hand gerechnet (Front, Nadir, Tabelle, Tschebyscheff mit Gleichstand, unterstützt gegen schwach unterstützt, ε-Constraint 26 Aufrufe, Kette 7 Aufrufe, Raster); Randfälle n = 1 und 2, lauter gleiche Werte, Grenze Gewicht = Kapazität, Spanne null; ein absichtlich falscher Dominanzprüfer wird gefunden.
- **Orakel** (`tests/test_oracle_mehrere_ziele.py`): DP = Aufzählung = Definition; `nd_filter` gegen paarweise Definition; Tabelle gegen die Definition (bei m = 2 mit `lex` 200 Instanzen fehlerfrei); Tschebyscheff in Bruchrechnung; Stützung auf drei Wegen; jeder HiGHS-Aufruf gegen die Aufzählung seines Rechtecks; Hypervolumen gegen Zellenzählung; Blockstrom gleich sequentiellem SplitMix64.
- **Aussagen** (`tests/test_claims.py`): jede Zahl dieser README aus `mzd_frozen.json` neu gerechnet; die Tabellen wörtlich; Gegenfälle neben den Befunden; Vergleich mit dem Plan; `tools/mzd_make_tables.py --check` rechnet Stichproben neu (Anzahlen exakt, Löser- und Evolutionswerte als Band).
- **Verdikte** (`tests/test_verdicts.py`): jede Schwelle und jede genannte Zahl an von Hand gesetzten Werten.
- **Oberfläche** (`tests/test_app.py`, `tests/test_app_smoke.py` (Standardvorlage), `tests/test_layout.py`, `tests/test_presets.py`, `tests/test_footer.py`): AppTest für Standard, jedes Preset, jede Familie, jede Darstellungsform, jeden Regler an den Grenzen und jeden Knopf; Schnellstart oben in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben.
- **Kopien** (`tests/test_copies.py`): `mzd_rng.py` unverändert mit gespeichertem Hash.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: fester Kopf, Schnellstart, fünf Experimente mit Verdikt, Grenzen, Mathe-Expander |
| `mzd_algorithm.py` | Kern: Front (DP, Aufzählung), Tabelle, Tschebyscheff, Stützung, ε-Constraint (HiGHS), NSGA-II, Hypervolumen |
| `mzd_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `mzd_evaluation.py` | Kennzahlen, Verdikte, eingefrorene Tabellen lesen, README-Tabellen |
| `mzd_frozen.json` | eingefrorene Messungen (Erzeuger `tools/mzd_make_tables.py`) |
| `mzd_layout.py` | Fester Kopf (Stylesheet) |
| `mzd_presets.py` | Permalink (Begrenzen), Presets (Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `mzd_rng.py` | SplitMix64 (unveränderte Kopie der Vorlage) |
| `mzd_scenario.py` | Instanzen: Zufallsfamilien, Handinstanz, konstruierte Familie |
| `mzd_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt; scipy für HiGHS) |
| `tools/mzd_make_tables.py` | Erzeuger und Prüfer der eingefrorenen Tabellen, Entscheidungskriterien im Kopf |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* Einseitige ε-Schranken und adaptive ε-Constraint-Verfahren (nicht gemessen; stehen nur als Literaturverweis).
* Stützung für n = 30 (Rechenzeit); Zufallsfamilien über die vier gemessenen hinaus; weitere Evolutionsverfahren und Abstimmung von NSGA-II.
* Live-Rechnung von ε-Constraint bei Werten bis 100 (je Instanz Sekunden bis Minuten); sie steht nur eingefroren.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
