"""Kern: Front, Auszahlungstabelle, Nadir, Tschebyscheff, Stützung, ε-Constraint-Zerlegungen, NSGA-II bei m Zielen.

Alle Ziele werden maximiert. Front = Menge der **verschiedenen** nichtdominierten Zielvektoren (gleiche Vektoren zählen einmal). Jede Einheit ist eine
Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK 1b); Zufall nur über einen übergebenen Strom (mzd_rng.SplitMix64 bzw. StreamNP).

„DP-Zustand“ heißt hier ein Frontvektor über der Kapazität (Summe der Mengengrößen über alle Kapazitäten), nicht der Zustand (Gewicht, Profite) der
Nemhauser-Ullmann-Fassung. „Unterstützt“: es gibt λ_k > 0, bei denen der Punkt die Gewichtssumme λ·f über die Front maximiert (Gleichstand erlaubt);
ab m = 3 verschieden von „schwach unterstützt“ (λ ≥ 0), bei m = 2 gleich.
"""

import bisect
import itertools
import math
import time
from dataclasses import dataclass

import numpy as np

from mzd_rng import MASK, SplitMix64

GAMMA = 0x9E3779B97F4A7C15


# ------------------------------------------------------------------------------------------------------------------------------------------
# Dominanz und Front
# ------------------------------------------------------------------------------------------------------------------------------------------
def dominates(a, b) -> bool:
    """a dominiert b (Maximierung): in allen Zielen mindestens so gut und nicht gleich."""
    return all(x >= y for x, y in zip(a, b)) and tuple(a) != tuple(b)


def _dominated_by(B: np.ndarray, K: np.ndarray, strict: bool, chunk: int = 4096) -> np.ndarray:
    """Maske über die Zeilen von B: gibt es eine Zeile k in K mit k >= b in allen Komponenten (strict: zusätzlich k != b)?"""
    res = np.zeros(len(B), dtype=bool)
    m = B.shape[1]
    for s in range(0, len(K), chunk):
        Kc = K[s:s + chunk]
        ge = Kc[None, :, 0] >= B[:, None, 0]
        for j in range(1, m):
            ge &= Kc[None, :, j] >= B[:, None, j]
        if strict:
            gt = Kc[None, :, 0] > B[:, None, 0]
            for j in range(1, m):
                gt |= Kc[None, :, j] > B[:, None, j]
            ge &= gt
        res |= ge.any(axis=1)
    return res


def nd_filter(P, block: int = 256) -> np.ndarray:
    """Verschiedene nichtdominierte Zeilen von P (Maximierung), lexikographisch aufsteigend sortiert."""
    P = np.asarray(P)
    if len(P) == 0:
        return P.reshape(0, P.shape[1] if P.ndim == 2 else 0).astype(np.int64)
    P = np.unique(P, axis=0).astype(np.int32)
    P = P[np.argsort(-P.sum(axis=1), kind="stable")]
    kept = np.empty((0, P.shape[1]), dtype=np.int32)
    for s in range(0, len(P), block):
        B = P[s:s + block]
        if len(kept):
            B = B[~_dominated_by(B, kept, strict=False)]
        if len(B) == 0:
            continue
        if len(B) > 1:
            B = B[~_dominated_by(B, B, strict=True)]
        kept = np.vstack([kept, B])
    kept = kept[np.lexsort(kept.T[::-1])]
    return kept.astype(np.int64)


def _arrays(inst):
    return np.asarray(inst.w, dtype=np.int64), np.asarray(inst.P, dtype=np.int64)


def all_vectors(inst) -> np.ndarray:
    """Alle zulässigen Zielvektoren (verschiedene Zeilen) durch Aufzählung aller 2^n Teilmengen; n <= 20."""
    if inst.n > 20:
        raise ValueError("Aufzählung nur bis n = 20")
    w, P = _arrays(inst)
    W = np.zeros(1, dtype=np.int64)
    V = np.zeros((1, inst.m), dtype=np.int64)
    for i in range(inst.n):
        W = np.concatenate([W, W + w[i]])
        V = np.concatenate([V, V + P[i]])
    return np.unique(V[W <= inst.cap], axis=0)


def front_enum(inst) -> np.ndarray:
    """Wahrheit 1: Front der Aufzählung. Nur nicht erweiterbare Teilmengen kommen in Frage, weil alle Profite >= 1 sind und jede erweiterbare Menge streng dominiert wird."""
    if inst.n > 20:
        raise ValueError("Aufzählung nur bis n = 20")
    w, P = _arrays(inst)
    BIG = 1 << 40
    W = np.zeros(1, dtype=np.int64)
    Mo = np.full(1, BIG, dtype=np.int64)  # kleinstes Gewicht eines nicht gewählten Gegenstands
    V = np.zeros((1, inst.m), dtype=np.int64)
    for i in range(inst.n):
        W = np.concatenate([W, W + w[i]])
        V = np.concatenate([V, V + P[i]])
        Mo = np.concatenate([np.minimum(Mo, w[i]), Mo])
    ok = (W <= inst.cap) & (W + Mo > inst.cap)
    return nd_filter(V[ok])


def _merge(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Nichtdominierte Vereinigung zweier nichtdominierter Mengen."""
    Bk = B[~_dominated_by(B, A, strict=False)]  # b gleich einem a oder von a dominiert: weg
    if len(Bk) == 0:
        return A
    Ak = A[~_dominated_by(A, Bk, strict=True)]
    return np.vstack([Ak, Bk])


def front_dp(inst, deadline: float | None = None):
    """Wahrheit 2: exakte DP über der Kapazität mit m-dimensionaler Dominanz. F[c] = Front der Teilmengen mit Gewicht <= c.
    Rückgabe (Front sortiert, Spitze der Summe der Mengengrößen über c [DP-Zustände])."""
    w, P = _arrays(inst)
    F = [np.zeros((1, inst.m), dtype=np.int32) for _ in range(inst.cap + 1)]
    peak = 1
    for i in range(inst.n):
        wi = int(w[i])
        pi = P[i].astype(np.int32)
        for c in range(inst.cap, wi - 1, -1):
            F[c] = _merge(F[c], F[c - wi] + pi)
        peak = max(peak, sum(len(x) for x in F))
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError("DP: Zeitbudget überschritten")
    Fc = F[inst.cap].astype(np.int64)
    return Fc[np.lexsort(Fc.T[::-1])], peak


# ------------------------------------------------------------------------------------------------------------------------------------------
# Ideal, Nadir, Auszahlungstabelle
# ------------------------------------------------------------------------------------------------------------------------------------------
def ideal_of(F: np.ndarray) -> np.ndarray:
    return F.max(axis=0)


def nadir_true(F: np.ndarray) -> np.ndarray:
    """Wahres Nadir = Spaltenminimum der **Front** (nicht aller zulässigen Vektoren)."""
    return F.min(axis=0)


def payoff_rows(F: np.ndarray, rule: str, rng: SplitMix64 | None = None, V: np.ndarray | None = None) -> np.ndarray:
    """Auszahlungstabelle: Zeile k = ein Maximierer von f_k.
    `lex`: unter den Maximierern der mit der größten Summe der übrigen Ziele (bei Gleichstand der lexikographisch größte Vektor): ein Frontpunkt.
    `rand`: zufälliger Frontpunkt unter den Maximierern.
    `beliebig`: zufälliger verschiedener Vektor unter ALLEN zulässigen Maximierern (V = alle zulässigen Vektoren); kann schwach dominiert sein."""
    m = F.shape[1]
    rows = []
    for k in range(m):
        if rule == "beliebig":
            if V is None or rng is None:
                raise ValueError("beliebig braucht alle zulässigen Vektoren und einen Zufallsstrom")
            cand = V[V[:, k] == V[:, k].max()]
            rows.append(cand[rng.below(len(cand))])
            continue
        cand = F[F[:, k] == F[:, k].max()]
        if rule == "lex":
            rows.append(max(cand, key=lambda v: (int(v.sum() - v[k]), tuple(int(x) for x in v))))
        elif rule == "rand":
            rows.append(cand[rng.below(len(cand))])
        else:
            raise ValueError(f"unbekannte Regel {rule!r}")
    return np.array(rows, dtype=np.int64)


def table_nadir(rows: np.ndarray) -> np.ndarray:
    """Nadir aus der Tabelle = Spaltenminimum der Zeilen."""
    return rows.min(axis=0)


def nadir_deviation(tab: np.ndarray, true: np.ndarray, ideal: np.ndarray) -> list:
    """(Tabelle - wahr) / (Ideal - wahr) je Komponente mit Ideal > wahr (positiv: Tabelle zu gut, Spanne zu klein; negativ: Tabelle schlechter als wahr)."""
    span = ideal - true
    return [float((t - w) / s) for t, w, s in zip(tab, true, span) if s > 0]


# ------------------------------------------------------------------------------------------------------------------------------------------
# Tschebyscheff (exakte Ganzzahlrechnung)
# ------------------------------------------------------------------------------------------------------------------------------------------
def cheb_pick(F: np.ndarray, a, ideal: np.ndarray, nadir: np.ndarray) -> int:
    """Index des Tschebyscheff-Punktes: min_f max_k a_k (z_k - f_k) / D_k mit z = Ideal + 1, D = z - Nadir (mindestens 1), ganzzahlige Gewichte a_k >= 1.
    Zweistufig: bei gleichem Maximum gewinnt die kleinste Summe der g_k = (z_k - f_k) / D_k, danach der lexikographisch kleinste Vektor.
    Gerechnet wird exakt in ganzen Zahlen auf dem gemeinsamen Nenner L = ΠD_k (kein Gleitkomma-Gleichstand)."""
    m = F.shape[1]
    z = ideal.astype(np.int64) + 1
    D = np.maximum(z - nadir.astype(np.int64), 1)
    L = 1
    for d in D:
        L *= int(d)
    Lk = [L // int(d) for d in D]
    diff = z[None, :] - F
    dmax = int(diff.max())
    if max(Lk[k] * int(a[k]) for k in range(m)) * dmax >= 1 << 62 or sum(Lk) * dmax >= 1 << 62:
        raise OverflowError("Ganzzahlrechnung würde überlaufen")
    val = np.max(diff * (np.asarray(a, dtype=np.int64) * np.asarray(Lk, dtype=np.int64))[None, :], axis=1)
    sumg = (diff * np.asarray(Lk, dtype=np.int64)[None, :]).sum(axis=1)
    cand = np.flatnonzero(val == val.min())
    cand = cand[sumg[cand] == sumg[cand].min()]
    return int(min(cand, key=lambda i: tuple(int(x) for x in F[i])))


def weight_vectors(rng: SplitMix64, m: int, count: int = 25, res: int = 60) -> list:
    """Gewichtsvektoren einer Instanz: gleiche Gewichte (1, ..., 1) und count - 1 zufällige ganzzahlige (a_k = 1 + ⌊res · e_k / Σe⌋, e_k exponentialverteilt)."""
    out = [tuple([1] * m)]
    for _ in range(count - 1):
        e = [rng.expovariate(1.0) for _ in range(m)]
        t = sum(e)
        out.append(tuple(1 + int(res * x / t) for x in e))
    return out


def compositions(total: int, parts: int):
    """Alle Zerlegungen von total in parts positive ganze Zahlen (Gewichtsvektoren a/total, a_k >= 1)."""
    if parts == 1:
        if total >= 1:
            yield (total,)
        return
    for a in range(1, total - parts + 2):
        for rest in compositions(total - a, parts - 1):
            yield (a,) + rest


def weight_count(q: int, m: int) -> int:
    """Zahl der Gewichtsvektoren a/q mit a_k >= 1: C(q-1, m-1)."""
    return math.comb(q - 1, m - 1) if q >= m else 0


# ------------------------------------------------------------------------------------------------------------------------------------------
# Unterstützt, nicht unterstützt (drei unabhängige Wege)
# ------------------------------------------------------------------------------------------------------------------------------------------
def supported_flags(F: np.ndarray, tol: float = 1e-9):
    """Methode 1 (LP je Punkt, Schnittebenen): q ist unterstützt <=> t* > tol, t* = max t mit λ·(f - q) <= 0 für alle f, λ_k >= t, Σλ = 1.
    Toleranzgesichert, nicht exakt. Rückgabe (Boolesche Maske, t*-Werte)."""
    from scipy.optimize import linprog

    F = np.asarray(F, dtype=np.float64)
    N, m = F.shape
    sup = np.zeros(N, dtype=bool)
    tvals = np.zeros(N)
    base = list({int(np.argmax(F[:, k])) for k in range(m)})
    c = np.zeros(m + 1)
    c[m] = -1.0
    Aeq = np.zeros((1, m + 1))
    Aeq[0, :m] = 1.0
    beq = np.array([1.0])
    bnds = [(0, 1)] * (m + 1)
    lam_rows = np.hstack([-np.eye(m), np.ones((m, 1))])  # t - λ_k <= 0
    for q in range(N):
        rows = set(base)
        rows.discard(q)
        t = 0.0
        while True:
            idx = np.array(sorted(rows), dtype=np.int64)
            if len(idx):
                A = np.vstack([np.hstack([F[idx] - F[q], np.zeros((len(idx), 1))]), lam_rows])
                b = np.zeros(len(idx) + m)
            else:
                A, b = lam_rows, np.zeros(m)
            res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs",
                          options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
            if res.status == 2:  # nicht einmal mit λ >= 0 stützbar
                t = 0.0
                break
            if res.status != 0:
                raise RuntimeError(f"LP-Status {res.status}: {res.message}")
            t = -res.fun
            if t <= tol:
                break  # schon mit einem Teil der Zeilen nicht stützend: erst recht nicht mit allen
            lam = res.x[:m]
            viol = F @ lam - F[q] @ lam
            bad = np.flatnonzero(viol > 1e-9)
            if len(bad) == 0:
                break
            rows.update(int(x) for x in bad[np.argsort(-viol[bad])[:20]])
        tvals[q] = max(t, 0.0)
        sup[q] = t > tol
    return sup, tvals


def supported_weak_lp(F: np.ndarray, q: np.ndarray) -> bool:
    """Schwach unterstützt: es gibt λ >= 0 (Σλ = 1) mit λ·(f - q) <= 0 für alle f (nur Zulässigkeit; kleine Fronten)."""
    from scipy.optimize import linprog

    F = np.asarray(F, dtype=np.float64)
    m = F.shape[1]
    res = linprog(np.zeros(m), A_ub=F - np.asarray(q, dtype=np.float64), b_ub=np.zeros(len(F)), A_eq=np.ones((1, m)), b_eq=[1.0], bounds=[(0, 1)] * m, method="highs")
    return res.status == 0


def supported_grid(F: np.ndarray, qmax: int) -> np.ndarray:
    """Methode 2 (Gewichtsraster λ = a/qmax, a_k >= 1): Maske der Punkte, die für mindestens ein Gewicht Maximierer sind (Gleichstand zählt, exakt ganzzahlig).
    Teilmenge der unterstützten Punkte (verfehlt solche mit engem Gewichtskegel)."""
    F = np.asarray(F, dtype=np.int64)
    found = np.zeros(len(F), dtype=bool)
    for a in compositions(qmax, F.shape[1]):
        v = F @ np.asarray(a, dtype=np.int64)
        found |= v == v.max()
    return found


def supported_hull(F: np.ndarray, q) -> bool:
    """Methode 3 (Geoffrion): q ist unterstützt <=> keine konvexe Kombination der Front dominiert q (>= in allen Zielen, in der Summe mehr). LP; kleine Fronten."""
    from scipy.optimize import linprog

    Fm = np.asarray(F, dtype=np.float64)
    N = len(Fm)
    res = linprog(-Fm.sum(axis=1), A_ub=-Fm.T, b_ub=-np.asarray(q, dtype=np.float64), A_eq=np.ones((1, N)), b_eq=[1.0], bounds=[(0, 1)] * N, method="highs")
    if res.status == 2:
        return True
    if res.status != 0:
        raise RuntimeError(f"LP-Status {res.status}")
    return (-res.fun - float(np.sum(q))) <= 1e-9


# ------------------------------------------------------------------------------------------------------------------------------------------
# Darstellung: Projektion auf zwei Ziele
# ------------------------------------------------------------------------------------------------------------------------------------------
def stair(F: np.ndarray, i: int, j: int):
    """(Zahl der Frontpunkte mit nichtdominierter Projektion auf die Ziele i, j, Zahl der verschiedenen Punkte dieser Treppe)."""
    pts = np.unique(F[:, [i, j]], axis=0)
    und = ~_dominated_by(pts, pts, strict=True)
    n_front = int(((~_dominated_by(F[:, [i, j]], pts, strict=True))).sum())
    return n_front, int(und.sum())


def projection_dominated_share(F: np.ndarray, i: int, j: int) -> float:
    """Anteil der Frontpunkte, deren Projektion auf die Ziele i, j von der Projektion eines anderen Frontpunktes dominiert wird (nicht auf der Treppe)."""
    n_front, _ = stair(F, i, j)
    return 1.0 - n_front / len(F)


def pairs(m: int):
    return list(itertools.combinations(range(m), 2))


# ------------------------------------------------------------------------------------------------------------------------------------------
# Konstruierte Familie: Frontgröße in geschlossener Form
# ------------------------------------------------------------------------------------------------------------------------------------------
def constructed_front_size(n: int, m: int) -> int:
    """Zahl der Zerlegungen k_1 + … + k_m = ⌊n/2⌋ mit 0 <= k_j <= c_j (c_j = Zahl der Gegenstände vom Typ j): Koeffizient im Produkt der Polynome 1 + x + … + x^c_j."""
    counts = [len(range(j, n, m)) for j in range(m)]
    poly = [1]
    for c in counts:
        new = [0] * (len(poly) + c)
        for a, coef in enumerate(poly):
            for b in range(c + 1):
                new[a + b] += coef
        poly = new
    t = n // 2
    return poly[t] if t < len(poly) else 0


# ------------------------------------------------------------------------------------------------------------------------------------------
# ε-Constraint: Löser, Rechteckzerlegung, Kette bei m = 2, Raster
# ------------------------------------------------------------------------------------------------------------------------------------------
class SolverStatusError(RuntimeError):
    """Der Löser meldete weder Optimum (Status 0) noch Unzulässigkeit (Status 2): kein Ergebnis, kein „unzulässig“."""


class EpsSolver:
    """ε-Constraint mit scipy.optimize.milp (HiGHS, mip_rel_gap = 0): maximiere f_1 unter l_j <= f_j <= u_j (j = 2 .. m); zweistufig danach max Σ_{j>=2} f_j bei f_1 >= Wert.
    `calls` zählt jede einzelne MIP-Lösung (Stufe 1 und Stufe 2 getrennt), `seconds` die Zeit darin. Status 0 -> Lösung, 2 -> None, sonst SolverStatusError."""

    def __init__(self, inst, time_limit: float = 10.0):
        self.w, self.P = _arrays(inst)
        self.n, self.m, self.cap = inst.n, inst.m, inst.cap
        self.calls = 0
        self.retries = 0
        self.seconds = 0.0
        self.time_limit = time_limit

    def _milp(self, c, rows, lo, hi):
        from scipy.optimize import Bounds, LinearConstraint, milp

        t0 = time.perf_counter()
        con = LinearConstraint(np.array(rows, dtype=float), np.array(lo, dtype=float), np.array(hi, dtype=float))
        res = milp(-np.asarray(c, dtype=float), constraints=con, integrality=np.ones(self.n), bounds=Bounds(np.zeros(self.n), np.ones(self.n)),
                   options={"mip_rel_gap": 0.0, "time_limit": self.time_limit})
        if res.status == 4:
            # HiGHS meldete „Solve error“ (beobachtet bei Werten bis 100 auf einzelnen Teilproblemen): einmal ohne Presolve wiederholen. Die Wiederholung zählt nicht als eigener
            # Aufruf, wird aber gezählt (`retries`); die Lösung wird danach wie jede andere gegen die Nebenbedingungen geprüft, und Status ≠ 0 bleibt ein Fehler.
            self.retries += 1
            res = milp(-np.asarray(c, dtype=float), constraints=con, integrality=np.ones(self.n), bounds=Bounds(np.zeros(self.n), np.ones(self.n)),
                       options={"mip_rel_gap": 0.0, "time_limit": self.time_limit, "presolve": False})
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        if res.status == 2:
            return None
        if res.status != 0 or res.x is None:
            raise SolverStatusError(f"Löser-Status {res.status}: {res.message}")
        return np.rint(res.x).astype(np.int64)

    def __call__(self, lims, two: bool):
        P = self.P
        rows = [self.w] + [P[:, j] for j in range(1, self.m)]
        lo = [-np.inf] + [lim[0] for lim in lims]
        hi = [float(self.cap)] + [lim[1] for lim in lims]
        x = self._milp(P[:, 0], rows, lo, hi)
        if x is None:
            return None
        v1 = int(P[:, 0] @ x)
        if two:
            x = self._milp(P[:, 1:].sum(axis=1), rows + [P[:, 0]], lo + [v1], hi + [np.inf])
            if x is None:
                raise SolverStatusError("Stufe 2 unzulässig, obwohl Stufe 1 eine Lösung hat")
        vec = tuple(int(a) for a in P.T @ x)
        if int(self.w @ x) > self.cap or any(not (lo[j] <= vec[j] <= hi[j]) for j in range(1, self.m)):
            raise SolverStatusError("Lösung verletzt eine Nebenbedingung")
        return vec


class EnumSolver:
    """Zweiter Weg (nur Orakel und Gegenprobe): derselbe ε-Constraint durch Aufzählung der Vektormenge V. Gleichstände: lexikographisch größter Vektor.
    `calls` zählt wie EpsSolver (Stufe 1 immer, Stufe 2 nur bei zulässiger Stufe 1)."""

    def __init__(self, V: np.ndarray):
        self.V = np.asarray(V, dtype=np.int64)
        self.calls = 0
        self.ties = 0

    def __call__(self, lims, two: bool):
        V = self.V
        mask = np.ones(len(V), dtype=bool)
        for j, (lo, hi) in enumerate(lims, start=1):
            mask &= (V[:, j] >= lo) & (V[:, j] <= hi)
        self.calls += 1
        box = V[mask]
        if len(box) == 0:
            return None
        box = box[box[:, 0] == box[:, 0].max()]
        if two:
            self.calls += 1
            s = box[:, 1:].sum(axis=1)
            box = box[s == s.max()]
        if len(box) > 1:
            self.ties += 1
        return tuple(int(x) for x in box[np.lexsort(box.T[::-1])[-1]])


@dataclass
class RectResult:
    found: list          # gefundene Vektoren in Reihenfolge (auch dominierte)
    scalarizations: int  # Zahl der Teilprobleme (Rechtecke), die gelöst wurden
    infeasible: int      # davon unzulässig
    aborted: bool        # Zeitbudget überschritten, Zähler bis Abbruch


def rectangles(solve, lim2, lim3, two: bool, deadline: float | None = None) -> RectResult:
    """Rechteckzerlegung bei m = 3 (zweiseitig, disjunkt): je Rechteck [l2,u2] × [l3,u3] ein Teilproblem; ein gefundener Vektor z zerlegt es in
    [l2,z2] × [z3+1,u3] und [z2+1,u2] × [l3,u3] (der Block [l2,z2] × [l3,z3] fällt weg)."""
    boxes = [(lim2[0], lim2[1], lim3[0], lim3[1])]
    found, scal, infeas, aborted = [], 0, 0, False
    while boxes:
        if deadline is not None and time.perf_counter() > deadline:
            aborted = True
            break
        l2, u2, l3, u3 = boxes.pop()
        z = solve(((l2, u2), (l3, u3)), two)
        scal += 1
        if z is None:
            infeas += 1
            continue
        found.append(z)
        if z[2] + 1 <= u3:
            boxes.append((l2, z[1], z[2] + 1, u3))
        if z[1] + 1 <= u2:
            boxes.append((z[1] + 1, u2, l3, u3))
    return RectResult(found, scal, infeas, aborted)


def chain_m2(solve, deadline: float | None = None):
    """Dieselbe Zerlegung bei m = 2: nur die Kette ε_2 = z_2 + 1 (lexikographischer ε-Constraint). Rückgabe (gefundene Vektoren, abgebrochen)."""
    found, lo = [], 0
    while True:
        if deadline is not None and time.perf_counter() > deadline:
            return found, True
        z = solve(((lo, math.inf),), True)
        if z is None:
            return found, False
        found.append(z)
        lo = z[1] + 1


def grid_scan(solve, g: int, ideal: np.ndarray, deadline: float | None = None) -> RectResult:
    """Raster g × g der (ε_2, ε_3)-Werte über [0, Ideal] (ganzzahlig aufgerundet, verschiedene Werte), je Gitterpunkt eine zweistufige Skalarisierung mit unteren Schranken."""
    e2 = sorted(set(int(math.ceil(v)) for v in np.linspace(0, ideal[1], g)))
    e3 = sorted(set(int(math.ceil(v)) for v in np.linspace(0, ideal[2], g)))
    found, scal, infeas, aborted = [], 0, 0, False
    for a in e2:
        for b in e3:
            if deadline is not None and time.perf_counter() > deadline:
                return RectResult(found, scal, infeas, True)
            z = solve(((a, math.inf), (b, math.inf)), True)
            scal += 1
            if z is None:
                infeas += 1
            else:
                found.append(z)
    return RectResult(found, scal, infeas, aborted)


# ------------------------------------------------------------------------------------------------------------------------------------------
# Hypervolumen
# ------------------------------------------------------------------------------------------------------------------------------------------
def hv3(F, ref) -> int:
    """Exaktes 3D-Hypervolumen (Maximierung) durch Scheiben nach dem dritten Ziel; ref schlechter als alle Punkte."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return 0
    S = F[np.argsort(-F[:, 2], kind="stable")]
    xs, ys = [], []
    area = 0
    total = 0
    for idx in range(len(S)):
        a, b, c = int(S[idx, 0]), int(S[idx, 1]), int(S[idx, 2])
        pos = bisect.bisect_left(xs, a)
        if not (pos < len(xs) and ys[pos] >= b):
            j = pos
            while j > 0 and ys[j - 1] <= b:
                j -= 1
            xs[j:pos] = [a]
            ys[j:pos] = [b]
            prev = ref[0]
            area = 0
            for x, y in zip(xs, ys):
                area += (x - prev) * (y - ref[1])
                prev = x
        nxt = int(S[idx + 1, 2]) if idx + 1 < len(S) else ref[2]
        total += area * (c - nxt)
    return total


def hv_ratio(archive: np.ndarray, front: np.ndarray, ref, samples: int = 20000) -> float:
    """Hypervolumen des Archivs ÷ Hypervolumen der exakten Front, Referenz ref (hier: wahres Nadir - 1). m = 3 exakt (Scheiben), sonst Monte-Carlo
    mit festen, für beide Mengen gleichen Stichprobenpunkten (gepaarte Schätzung)."""
    m = front.shape[1]
    if len(archive) == 0:
        return 0.0
    if m == 3:
        return hv3(np.maximum(np.asarray(archive, dtype=np.int64), np.asarray(ref, dtype=np.int64)), ref) / hv3(front, ref)
    stream = StreamNP(SplitMix64(5))
    ideal = front.max(axis=0)
    X = np.asarray(ref, dtype=float)[None, :] + stream.random((samples, m)) * (ideal - np.asarray(ref, dtype=float))[None, :]

    def covered(Fs):
        dom = np.zeros(samples, dtype=bool)
        Fs = np.asarray(Fs, dtype=np.float64)
        for s in range(0, len(Fs), 256):
            Fc = Fs[s:s + 256]
            ok = np.ones((samples, len(Fc)), dtype=bool)
            for k in range(m):
                ok &= Fc[None, :, k] >= X[:, None, k]
            dom |= ok.any(axis=1)
        return dom.sum()

    return float(covered(archive)) / float(covered(front))


# ------------------------------------------------------------------------------------------------------------------------------------------
# NSGA-II bei m Zielen (Rucksack, Reparatur), Zufall über einen Block-Strom aus SplitMix64
# ------------------------------------------------------------------------------------------------------------------------------------------
class StreamNP:
    """Blockweise SplitMix64: dieselbe Folge wie SplitMix64.next_u64(), aber als numpy-Feld (Zähler-Konstruktion state + k·γ). Plattformfest in den Ganzzahlen."""

    def __init__(self, rng: SplitMix64):
        self.state = rng.state

    def u64(self, count: int) -> np.ndarray:
        idx = np.arange(1, count + 1, dtype=np.uint64)
        z = np.uint64(self.state) + idx * np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        self.state = (self.state + count * GAMMA) & MASK
        return z

    def random(self, shape) -> np.ndarray:
        size = int(np.prod(shape))
        u = (self.u64(size) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        return u.reshape(shape)

    def integers(self, hi: int, size: int) -> np.ndarray:
        return np.minimum((self.random(size) * hi).astype(np.int64), hi - 1)

    def permutation(self, k: int) -> np.ndarray:
        return np.argsort(self.random(k), kind="stable")

    def simplex(self, size: int, m: int) -> np.ndarray:
        """Zufällige Gewichte (Dirichlet(1, …, 1)) über normierte Exponentialzahlen."""
        e = -np.log1p(-self.random((size, m)))
        return e / e.sum(axis=1, keepdims=True)


class Knapsack:
    def __init__(self, inst):
        self.w, self.P = _arrays(inst)
        self.n, self.m, self.cap = inst.n, inst.m, inst.cap
        self.Pn = self.P / self.P.mean(axis=0)
        self.wf = self.w.astype(float)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        return X.astype(np.int64) @ self.P

    def repair(self, X: np.ndarray, stream: StreamNP) -> np.ndarray:
        """Entfernt je überladener Lösung Gegenstände mit dem kleinsten (zufällig gewichteter normierter Profit) / Gewicht, bis die Kapazität reicht."""
        W = X.astype(np.int64) @ self.w
        over = np.flatnonzero(W > self.cap)
        if len(over) == 0:
            return X
        Xo = X[over]
        k = len(over)
        lam = stream.simplex(k, self.m)
        ratio = (lam @ self.Pn.T) / self.wf[None, :]
        order = np.argsort(ratio, axis=1, kind="stable")
        Xs = np.take_along_axis(Xo, order, axis=1)
        ws = np.take_along_axis(np.broadcast_to(self.w, (k, self.n)), order, axis=1) * Xs
        cum = np.cumsum(ws, axis=1)
        excess = (W[over] - self.cap)[:, None]
        Xs = Xs & ~(Xs & ((cum - ws) < excess))
        Xn = np.zeros_like(Xo)
        np.put_along_axis(Xn, order, Xs, axis=1)
        X = X.copy()
        X[over] = Xn
        return X


def archive_update(A: np.ndarray, Fc: np.ndarray) -> np.ndarray:
    """Nichtdominiertes Archiv aller je gesehenen Zielvektoren."""
    Fc = np.unique(Fc.astype(np.int32), axis=0)
    if len(A):
        Fc = Fc[~_dominated_by(Fc, A, strict=False)]
    if len(Fc) == 0:
        return A
    if len(Fc) > 1:
        Fc = Fc[~_dominated_by(Fc, Fc, strict=True)]
    if len(A):
        A = A[~_dominated_by(A, Fc, strict=True)]
        return np.vstack([A, Fc])
    return Fc


def ranks_m(G: np.ndarray, need: int) -> np.ndarray:
    """Nichtdominierte Ränge für Minimierung G (M, m), bis mindestens `need` Individuen eingeordnet sind (übrige -1)."""
    M, m = G.shape
    le = np.ones((M, M), dtype=bool)
    lt = np.zeros((M, M), dtype=bool)
    for k in range(m):
        a = G[:, k]
        le &= a[:, None] <= a[None, :]
        lt |= a[:, None] < a[None, :]
    D = le & lt  # D[i, j]: i dominiert j
    cnt = D.sum(axis=0)
    rank = np.full(M, -1)
    remaining = np.ones(M, bool)
    r = done = 0
    while done < need and remaining.any():
        cur = remaining & (cnt == 0)
        if not cur.any():
            break
        rank[cur] = r
        done += int(cur.sum())
        remaining &= ~cur
        cnt = cnt - D[cur].sum(axis=0)
        r += 1
    return rank


def crowding_m(G: np.ndarray) -> np.ndarray:
    k, m = G.shape
    d = np.zeros(k)
    if k <= 2:
        d[:] = np.inf
        return d
    for j in range(m):
        o = np.argsort(G[:, j], kind="stable")
        rg = G[o[-1], j] - G[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if rg > 0:
            d[o[1:-1]] += (G[o[2:], j] - G[o[:-2], j]) / rg
    return d


def _dedupe(X, F, stream):
    perm = stream.permutation(len(X))
    X, F = X[perm], F[perm]
    key = np.zeros(len(F), dtype=np.int64)
    for k in range(F.shape[1]):
        key = key * 8192 + F[:, k]
    _, idx = np.unique(key, return_index=True)
    idx = np.sort(idx)
    return X[idx], F[idx]


def _rank_crowd(F):
    G = -F.astype(float)
    rk = ranks_m(G, len(G))
    cr = np.zeros(len(G))
    for r in range(rk.max() + 1):
        idx = np.flatnonzero(rk == r)
        cr[idx] = crowding_m(G[idx])
    return rk, cr


def nsga2_m(inst, N: int, budget: int, stream: StreamNP, mut: float = 1.0, pc: float = 0.9, checkpoints=()):
    """NSGA-II für den m-Ziele-Rucksack: Binärcodierung, binäre Turnierselektion (Rang, dann Crowding, Gleichstand zufällig), uniformer Crossover (pc), Bit-Flip mit
    Rate mut/n, Reparatur, Duplikate im Zielraum vor der Auswahl entfernt. Zähleinheit: Auswertungen (jedes Kind nach Reparatur = 1, Anfangspopulation eingeschlossen).
    Archiv: alle je ausgewerteten nichtdominierten Zielvektoren (unbegrenzt). Rückgabe (Archiv, {Haltepunkt: Archiv}, Auswertungen)."""
    prob = Knapsack(inst)
    n, m = prob.n, prob.m
    X = stream.random((N, n)) < 0.5
    X = prob.repair(X, stream)
    F = prob.evaluate(X)
    evals = N
    arch = archive_update(np.zeros((0, m), dtype=np.int32), F)
    snaps, ck, ci = {}, sorted(checkpoints), 0
    while ci < len(ck) and evals >= ck[ci]:
        snaps[ck[ci]] = arch.copy()
        ci += 1
    X, F = _dedupe(X, F, stream)
    rank, crowd = _rank_crowd(F)
    while evals < budget:
        M = len(X)

        def tournament():
            a = stream.integers(M, N)
            b = stream.integers(M, N)
            coin = stream.random(N) < 0.5
            ra, rb, ca, cb = rank[a], rank[b], crowd[a], crowd[b]
            better = (ra < rb) | ((ra == rb) & (ca > cb)) | ((ra == rb) & (ca == cb) & coin)
            return np.where(better, a, b)

        p_idx, q_idx = tournament(), tournament()
        nchild = min(N, budget - evals)
        P1, P2 = X[p_idx[:nchild]], X[q_idx[:nchild]]
        mask = stream.random((nchild, n)) < 0.5
        cross = stream.random((nchild, 1)) < pc
        child = np.where(cross & mask, P2, P1) ^ (stream.random((nchild, n)) < (mut / n))
        Cx = prob.repair(child, stream)
        Fc = prob.evaluate(Cx)
        evals += nchild
        arch = archive_update(arch, Fc)
        XP, FP = _dedupe(np.vstack([X, Cx]), np.vstack([F, Fc]), stream)
        G = -FP.astype(float)
        rk = ranks_m(G, N)
        sel, r = [], 0
        cr_all = np.zeros(len(XP))
        while len(sel) < N:
            idx = np.flatnonzero(rk == r)
            if len(idx) == 0:
                break
            cd = crowding_m(G[idx])
            cr_all[idx] = cd
            if len(sel) + len(idx) <= N:
                sel.extend(idx.tolist())
            else:
                perm = stream.permutation(len(idx))
                o = perm[np.argsort(-cd[perm], kind="stable")]
                sel.extend(idx[o[:N - len(sel)]].tolist())
            r += 1
        sel = np.array(sel)
        X, F = XP[sel], FP[sel]
        rank, crowd = rk[sel], cr_all[sel]
        while ci < len(ck) and evals >= ck[ci]:
            snaps[ck[ci]] = arch.copy()
            ci += 1
    while ci < len(ck):
        snaps[ck[ci]] = arch.copy()
        ci += 1
    return arch, snaps, evals


def found_fraction(archive: np.ndarray, front: np.ndarray) -> float:
    """Anteil der exakten Frontpunkte, die im Archiv stehen (Schnittmenge der Zielvektoren)."""
    if len(archive) == 0:
        return 0.0
    af = {tuple(int(x) for x in r) for r in archive}
    return sum(1 for r in front if tuple(int(x) for x in r) in af) / len(front)
