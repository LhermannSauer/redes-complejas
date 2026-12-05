"""Mapa animado para los snapshots mensuales de exportación."""

import ast
import json
import math
from pathlib import Path

import folium
import geopandas as gpd
import networkx as nx
import pandas as pd
import pycountry
import seaborn as sns
from branca.element import MacroElement, Template
from pyproj import Geod


def _bloques(notebook):
    """Lee las dos tablas literales sin ejecutar el notebook de clustering."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    names = {"ECONOMIC_BLOCS", "BLOC_COLORS"}
    tables = {}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if not any(f"{name} = " in source for name in names):
            continue
        for stmt in ast.parse(source).body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        tables[target.id] = ast.literal_eval(stmt.value)
    members = {
        iso: bloc for bloc, countries in tables["ECONOMIC_BLOCS"].items()
        for iso in countries
    }
    return members, tables["BLOC_COLORS"]


def _trayectoria(origen, destino, geod):
    """Divide la geodésica al cruzar el antimeridiano."""
    points = [origen, *geod.npts(*origen, *destino, 23), destino]
    segments = [[[origen[1], origen[0]]]]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if abs(x1 - x0) > 180:
            border = 180 if x0 > 0 else -180
            wrapped = x1 + 2 * border
            fraction = (border - x0) / (wrapped - x0) if wrapped != x0 else 0
            latitude = y0 + (y1 - y0) * fraction
            segments[-1].append([latitude, border])
            segments.append([[latitude, -border]])
        segments[-1].append([y1, x1])
    return [
        [[round(y, 4), round(x, 4)] for y, x in segment]
        for segment in segments
    ]


def _comunidades_referencia(graphs, year):
    """Louvain sobre comercio bilateral de un año, con peso logarítmico."""
    network = nx.Graph()
    for (y, _), graph in sorted(graphs.items()):
        if y != year:
            continue
        for u, v, data in graph.edges(data=True):
            usd = float(data["weight"])
            if u != v and math.isfinite(usd) and usd > 0:
                previous = network.get_edge_data(u, v, {}).get("usd", 0)
                network.add_edge(u, v, usd=previous + usd)
    for _, _, data in network.edges(data=True):
        data["weight"] = math.log1p(data["usd"] / 1e6)

    groups = nx.community.louvain_communities(network, seed=42) if network.size() else []
    groups = sorted(groups, key=lambda group: (-len(group), min(group)))
    names = [f"Comunidad {i}" for i in range(1, len(groups) + 1)]
    membership = {iso: name for name, group in zip(names, groups) for iso in group}
    colors = dict(zip(names, sns.color_palette("husl", len(groups)).as_hex()))
    colors["Sin comunidad"] = "#777777"
    return membership, colors


def mapa_exportaciones_mensuales(
    graphs, root, *, segundos=24, top=35,
    intensidad_luz=1.0, bolas_por_mes=50, grosor=1.0,
    segundos_por_recorrido=1.75, opacidad_fondo=0.07,
    velocidad_por_valor=False, usd_referencia=1e9,
    velocidad_minima=0.35, velocidad_maxima=2.6, gamma_luz=1.8,
):
    """Devuelve un mapa Folium y un resumen mensual de cobertura."""
    if not graphs or segundos <= 0 or top < 1:
        raise ValueError("Se necesita una serie mensual, duración positiva y top ≥ 1.")
    if (not isinstance(bolas_por_mes, int) or bolas_por_mes < 0
            or not math.isfinite(intensidad_luz) or intensidad_luz < 0
            or not math.isfinite(grosor) or grosor <= 0
            or not math.isfinite(segundos_por_recorrido) or segundos_por_recorrido <= 0
            or not 0 <= opacidad_fondo <= 1):
        raise ValueError("Revisá la cantidad de bolas, intensidad, grosor, recorrido y opacidad.")
    if (not all(math.isfinite(x) and x > 0 for x in
                (usd_referencia, velocidad_minima, velocidad_maxima, gamma_luz))
            or velocidad_minima > velocidad_maxima):
        raise ValueError("La referencia, las velocidades y gamma deben ser positivas; min ≤ max.")

    root = Path(root)
    blocs, colors = _bloques(root / "notebooks" / "Clustering_economic_groups.ipynb")
    world = gpd.read_file(root / "data" / "mundo_110m.geojson").to_crs(4326)
    world = world.loc[world["iso_a3"] != "ATA", ["iso_a3", "geometry"]].copy()
    world["bloc"] = world["iso_a3"].map(blocs).fillna("Unassigned")
    capitals = pd.read_csv(root / "data" / "capitales.csv").dropna(subset=["lon", "lat"])
    coords = {r.iso3: (r.lon, r.lat) for r in capitals.itertuples(index=False)}

    start, end = min(graphs), max(graphs)
    months = pd.period_range(f"{start[0]}-{start[1]:02d}", f"{end[0]}-{end[1]:02d}", freq="M")
    frames, routes, route_ids, summary = [], [], {}, []
    geod = Geod(ellps="WGS84")
    for month in months:
        graph = graphs.get((month.year, month.month))
        edges = [] if graph is None else [
            (u, v, float(data["weight"])) for u, v, data in graph.edges(data=True)
            if math.isfinite(float(data["weight"])) and float(data["weight"]) > 0
        ]
        located = [(u, v, usd) for u, v, usd in edges
                   if u in coords and v in coords and coords[u] != coords[v]]
        ranked = sorted(located, key=lambda edge: (-edge[2], edge[0], edge[1]))
        selected = ranked[:top]
        active = []
        for origin, destination, value in ranked if velocidad_por_valor else selected:
            key = (origin, destination)
            if key not in route_ids:
                route_ids[key] = len(routes)
                bloc = blocs.get(origin, "Unassigned")
                routes.append({
                    "origin": origin, "destination": destination,
                    "originBloc": bloc, "destinationBloc": blocs.get(destination, "Unassigned"),
                    "color": colors[bloc],
                    "segments": _trayectoria(coords[origin], coords[destination], geod),
                })
            active.append([route_ids[key], value])
        total = sum(usd for _, _, usd in edges)
        displayed = sum(usd for _, _, usd in selected)
        frames.append({"month": str(month), "total": total if graph is not None else None,
                       "count": len(edges), "displayed": displayed, "active": active})
        summary.append({"mes": str(month), "aristas": len(edges), "geolocalizables": len(located),
                        "visibles": len(selected), "usd_grafo": total if graph is not None else None,
                        "usd_visible": displayed})

    world_map = folium.Map(tiles=None, crs="EPSG3857", zoom_start=2, min_zoom=1,
                           prefer_canvas=True, zoom_snap=.25, zoom_control=False,
                           max_bounds=True, max_bounds_viscosity=1)
    world_layer = folium.GeoJson(
        world,
        style_function=lambda feature: {
            "fillColor": colors[feature["properties"]["bloc"]],
            "fillOpacity": .26, "color": "#496478", "weight": .55, "interactive": False,
        },
        smooth_factor=1,
    ).add_to(world_map)
    animation = MacroElement()
    template_path = Path(__file__).with_name("mapa_mensual.html.j2")
    animation._template = Template(template_path.read_text(encoding="utf-8"))
    animation.frames = frames
    animation.routes = routes
    animation.colors = colors
    animation.world_layer_name = world_layer.get_name()
    animation.duration = segundos * 1000
    animation.appearance = {
        "glow": intensidad_luz, "balls": bolas_por_mes, "scale": grosor,
        "travel": segundos_por_recorrido, "background": opacidad_fondo,
    }
    animation.trade_dynamics = {
        "enabled": velocidad_por_valor, "reference": usd_referencia,
        "minimum": velocidad_minima, "maximum": velocidad_maxima, "gamma": gamma_luz,
        "top": top,
    }
    countries = {iso for origin, destination in route_ids for iso in (origin, destination)}
    animation.country_names = {
        iso: getattr(pycountry.countries.get(alpha_3=iso), "name", iso)
        for iso in sorted(countries)
    }
    if velocidad_por_valor:
        reference_year = end[0]
        membership, palette = _comunidades_referencia(graphs, reference_year)
        animation.communities = {"year": reference_year, "membership": membership, "colors": palette}
    else:
        animation.communities = {}
    world_map.add_child(animation)
    figure = folium.Figure(height="680px")
    figure.add_child(world_map)
    return world_map, pd.DataFrame(summary).set_index("mes")
