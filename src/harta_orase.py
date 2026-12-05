from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import retea_osm
from instanta_urbana import ORASE, construieste
from puncte_lansare import CRS_M, zone_construite
from zone_restrictie import zone

RAD = Path(__file__).resolve().parent.parent
IESIRE = RAD / "results" / "figuri" / "fig_harti_orase.pdf"
TITLU = {"bacau": "Bacău", "piatra": "Piatra Neamț"}
CULOARE_CAT = {"aviatie": "#7b3294", "militar": "#a6611a", "penitenciar": "#404040"}
NUME_CAT = {"aviatie": "aviation site", "militar": "military site", "penitenciar": "prison"}


def main():
    G = retea_osm.incarca_graf()
    strazi = gpd.GeoSeries([d["geometry"] if "geometry" in d else
                            shapely.LineString([(G.nodes[u]["x"], G.nodes[u]["y"]),
                                                (G.nodes[v]["x"], G.nodes[v]["y"])])
                            for u, v, d in G.edges(data=True)], crs=4326).to_crs(CRS_M)
    construit = gpd.GeoSeries([zone_construite()], crs=CRS_M)
    E, Z = zone(3.0)
    uniune = gpd.GeoSeries([shapely.unary_union(Z.geometry.values)], crs=CRS_M)

    fig, axe = plt.subplots(1, 2, figsize=(11, 5.6))
    for k, (ax, oras) in enumerate(zip(axe, ORASE)):
        I = construieste(oras, seed=0, zona_km=0.0)
        n = I.n
        pts = gpd.GeoSeries(gpd.points_from_xy(I.lon, I.lat), crs=4326).to_crs(CRS_M)
        _, raza = ORASE[oras]
        c = pts.iloc[0]
        r = (raza + 1.8) * 1000
        cadru = shapely.box(c.x - r, c.y - r, c.x + r, c.y + r)
        construit.intersection(cadru).plot(ax=ax, color="#f3e6dc", lw=0)
        strazi[strazi.intersects(cadru)].clip(cadru).plot(ax=ax, color="#b0b0b0", lw=0.35)
        uniune.intersection(cadru).plot(ax=ax, color="#d7301f", alpha=0.18, lw=0)
        uniune.intersection(cadru).boundary.plot(ax=ax, color="#d7301f", lw=0.9)
        e = E[E.intersects(cadru.buffer(3000))]
        for cat, col in CULOARE_CAT.items():
            sub = e[e.categorie == cat]
            pol = sub[sub.geometry.geom_type != "Point"]
            pun = sub[(sub.geometry.geom_type == "Point") & sub.intersects(cadru)]
            if len(pol):
                pol.geometry.buffer(60).clip(cadru).plot(ax=ax, color=col, lw=0)
            if len(pun):
                pun.plot(ax=ax, marker="^", color=col, markersize=70, edgecolor="k", lw=0.6)
        parc = pts.iloc[n + 1:]
        parc.plot(ax=ax, marker="s", color="#2c7bb6", markersize=7)
        clienti = pts.iloc[1:n + 1]
        in_z = shapely.intersects(uniune.iloc[0], clienti.values)
        clienti[~in_z].plot(ax=ax, color="#1a9641", markersize=16, edgecolor="k", lw=0.3)
        clienti[in_z].plot(ax=ax, color="white", markersize=16, edgecolor="k", lw=0.5)
        ax.plot(c.x, c.y, marker="*", color="gold", markeredgecolor="k", markersize=15)
        ax.set_xlim(c.x - r, c.x + r)
        ax.set_ylim(c.y - r, c.y + r)
        ax.set_title(f"({'ab'[k]}) {TITLU[oras]}: "
                     f"{int(in_z.sum())} of {n} customers inside 3 km zones", fontsize=10)
        ax.set_axis_off()
        x0, y0 = c.x - r + 300, c.y - r + 300
        ax.plot([x0, x0 + 1000], [y0, y0], color="k", lw=2)
        ax.text(x0 + 500, y0 + 150, "1 km", ha="center", fontsize=8)
    leg = [Patch(facecolor="#d7301f", alpha=0.3, edgecolor="#d7301f", label="3 km no-fly zones"),
           *[Patch(color=col, label=NUME_CAT[cat] + " (area or \u25B2 point)") for cat, col in CULOARE_CAT.items()],
           Patch(color="#f3e6dc", label="built-up area"),
           Line2D([], [], marker="o", ls="", color="#1a9641", markeredgecolor="k",
                  label="customer outside zones"),
           Line2D([], [], marker="o", ls="", color="white", markeredgecolor="k",
                  label="customer inside zones"),
           Line2D([], [], marker="s", ls="", color="#2c7bb6", label="public parking lot"),
           Line2D([], [], marker="*", ls="", color="gold", markeredgecolor="k", markersize=11,
                  label="depot")]
    fig.legend(handles=leg, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(IESIRE)
    print("scris", IESIRE)


if __name__ == "__main__":
    main()
