"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import mzd_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def goal_label(k: int) -> str:
    return f"Ziel {k + 1} ({C.GOAL_NAMES[k]})"


def build_nadir_bars(ideal, true, tab):
    """Je Ziel: Ideal, wahres Nadir (Spaltenminimum der Front) und Tabellen-Nadir (Spaltenminimum der Tabellenzeilen)."""
    labels = [f"Ziel {k + 1}" for k in range(len(ideal))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[int(v) for v in ideal], name="Ideal", marker_color="rgba(150,150,150,0.55)"))
    fig.add_trace(go.Bar(x=labels, y=[int(v) for v in true], name="wahres Nadir (Front)", marker_color=C.COLOR_TRUE))
    fig.add_trace(go.Bar(x=labels, y=[int(v) for v in tab], name="Nadir aus der Tabelle", marker_color=C.COLOR_BAD))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Zielwert")
    return _base(fig)


def build_cells_chart(rows, title_y="Tabelle falsch in … von 30 Instanzen"):
    """Gruppierte Balken: x = n, je m ein Balken. rows: [{'n', 'm', 'value'}]."""
    fig = go.Figure()
    colors = {2: "#4c78a8", 3: "#f58518", 4: "#54a24b"}
    for m in sorted({r["m"] for r in rows}):
        pts = [r for r in rows if r["m"] == m]
        fig.add_trace(go.Bar(x=[f"n = {r['n']}" for r in pts], y=[r["value"] for r in pts], name=f"m = {m}", marker_color=colors.get(m),
                             hovertemplate="%{x}, " + f"m = {m}" + ": %{y}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=title_y)
    return _base(fig)


def build_growth(rows, log=True):
    """Frontgröße gegen n, je m eine Linie (Mittel über die Instanzen)."""
    fig = go.Figure()
    colors = {2: "#4c78a8", 3: "#f58518", 4: "#54a24b"}
    for m in sorted({r["m"] for r in rows}):
        pts = [r for r in rows if r["m"] == m]
        fig.add_trace(go.Scatter(x=[r["n"] for r in pts], y=[r["size_mean"] for r in pts], mode="lines+markers", name=f"m = {m}", line=dict(color=colors.get(m), width=3),
                                 hovertemplate=f"m = {m}, n = " + "%{x}: %{y:.1f} Punkte<extra></extra>"))
    fig.update_xaxes(title_text="Sendungen n")
    fig.update_yaxes(title_text="Frontgröße (Punkte, Mittel)", type="log" if log else "linear")
    return _base(fig)


def build_support_chart(rows):
    """Anteil nicht unterstützter Punkte gegen n, je m eine Linie; Lücken, wo die Front zu groß für das LP je Punkt ist."""
    fig = go.Figure()
    colors = {2: "#4c78a8", 3: "#f58518", 4: "#54a24b"}
    for m in sorted({r["m"] for r in rows}):
        pts = [r for r in rows if r["m"] == m and r["unsup_mean"] is not None]
        fig.add_trace(go.Scatter(x=[r["n"] for r in pts], y=[r["unsup_mean"] for r in pts], mode="lines+markers", name=f"m = {m}", line=dict(color=colors.get(m), width=3),
                                 hovertemplate=f"m = {m}, n = " + "%{x}: %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Sendungen n")
    fig.update_yaxes(title_text="Anteil nicht unterstützt", range=[0, 1])
    return _base(fig)


def build_front_matrix(F: np.ndarray):
    """Streudiagramm-Matrix aller Zielpaare."""
    m = F.shape[1]
    dims = [dict(label=f"Ziel {k + 1}", values=F[:, k].tolist()) for k in range(m)]
    fig = go.Figure(go.Splom(dimensions=dims, marker=dict(size=5, color=C.COLOR_CHOSEN, opacity=0.7), diagonal_visible=False, showupperhalf=False))
    fig.update_layout(height=140 + 170 * m, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", dragmode=False)
    return lock_axes(fig)


def build_parallel(F: np.ndarray):
    """Parallelkoordinaten: eine Linie je Frontpunkt."""
    dims = [dict(label=f"Ziel {k + 1}", values=F[:, k].tolist(), range=[int(F[:, k].min()), int(F[:, k].max()) or 1]) for k in range(F.shape[1])]
    fig = go.Figure(go.Parcoords(line=dict(color=F[:, 0].tolist(), colorscale="Viridis"), dimensions=dims))
    fig.update_layout(height=380, margin=dict(l=40, r=40, t=30, b=10))
    return fig


def build_front_3d(F: np.ndarray):
    """3D-Streudiagramm der ersten drei Ziele (bei vier Zielen: Farbe = Ziel 4)."""
    m = F.shape[1]
    marker = dict(size=3, opacity=0.8)
    if m >= 4:
        marker.update(color=F[:, 3].tolist(), colorscale="Viridis", colorbar=dict(title="Ziel 4"))
    else:
        marker.update(color=C.COLOR_CHOSEN)
    fig = go.Figure(go.Scatter3d(x=F[:, 0].tolist(), y=F[:, 1].tolist(), z=F[:, 2].tolist(), mode="markers", marker=marker))
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0), scene=dict(xaxis_title="Ziel 1", yaxis_title="Ziel 2", zaxis_title="Ziel 3"))
    return fig


def build_stair(F: np.ndarray, i: int, j: int, undominated: np.ndarray):
    """Projektion der Front auf zwei Ziele: die Treppe (nichtdominierte Projektionen) farbig, die in der Projektion dominierten Punkte grau."""
    pts = F[:, [i, j]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pts[~undominated, 0].tolist(), y=pts[~undominated, 1].tolist(), mode="markers", name="in der Projektion dominiert", marker=dict(color=C.COLOR_OTHER, size=6)))
    st_pts = np.unique(pts[undominated], axis=0)
    st_pts = st_pts[np.argsort(st_pts[:, 0])]
    fig.add_trace(go.Scatter(x=st_pts[:, 0].tolist(), y=st_pts[:, 1].tolist(), mode="lines+markers", name="Treppe", line=dict(color=C.COLOR_CHOSEN, width=2, shape="hv"), marker=dict(size=8)))
    fig.update_xaxes(title_text=f"Ziel {i + 1}")
    fig.update_yaxes(title_text=f"Ziel {j + 1}")
    return _base(fig)


def build_calls_chart(series):
    """Löser-Aufrufe je Frontpunkt je Instanz und Verfahren. series: [{'name', 'values'}]."""
    fig = go.Figure()
    for s in series:
        fig.add_trace(go.Bar(x=[f"Instanz {i + 1}" for i in range(len(s["values"]))], y=s["values"], name=s["name"]))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Löser-Aufrufe ÷ Frontpunkte")
    return _base(fig)


def build_found_chart(rows):
    """NSGA-II: Anteil gefundener Frontpunkte je Zelle und Budget. rows: [{'label', 'b20', 'b200'}]."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[r["label"] for r in rows], y=[r["low"] for r in rows], name="20 000 Auswertungen", marker_color="#f58518"))
    fig.add_trace(go.Bar(x=[r["label"] for r in rows], y=[r["high"] for r in rows], name="200 000 Auswertungen", marker_color=C.COLOR_TRUE))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Anteil gefundener Frontpunkte", range=[0.5, 1.0])
    return _base(fig)
