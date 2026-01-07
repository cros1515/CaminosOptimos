"""
Proyecto: Rutas óptimas en Puno (tiempo/distancia) usando A* + KD-Tree
Incluye escenario "lluvia/inundación" (penalización por zonas de riesgo) SIN R-Tree.
Corregido para OSMnx nuevo: add_edge_lengths -> ox.distance.add_edge_lengths

Requisitos:
    pip install osmnx networkx scipy numpy folium
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import networkx as nx
import osmnx as ox
from scipy.spatial import cKDTree
import folium


# =========================
# CONFIGURACIÓN PRINCIPAL
# =========================

PLACE_CENTER = (-15.8402, -70.0219)  # Centro aprox Puno
DIST_METERS = 6000                   # Radio de descarga (m)
NETWORK_TYPE = "drive"
GRAPH_FILE = Path("puno_drive.graphml")

# Puntos de prueba (ajústalos)
ORIGIN_LATLON = (-15.84590328281793, -70.02179459757623)
DEST_LATLON   = (-15.82389759191745, -70.0194023171915)

# Zonas simples de “riesgo” (círculos) para simular aniegos/inundación
RISK_ZONES = [
    {"center": (-15.8385, -70.0170), "radius_m": 500, "multiplier": 5.0},
    {"center": (-15.835670061864004, -70.02142282788581), "radius_m": 300, "multiplier": 10.6},
    {"center": (-15.8462, -70.0188), "radius_m": 350, "multiplier": 6.5},
    {"center": (-15.854657, -70.007430), "radius_m": 200, "multiplier": 4.2},
    {"center": (-15.851846, -70.013371), "radius_m": 250, "multiplier": 8.0},
    {"center": (-15.841912, -70.025834), "radius_m": 300, "multiplier": 5.8},  # Zona suroeste
    {"center": (-15.8295, -70.0190), "radius_m": 280, "multiplier": 7.2},  # Zona norte-centro
    {"center": (-15.871652, -69.998126), "radius_m": 450, "multiplier": 9.0},
    
    {"center": (-15.865841, -69.999512), "radius_m": 250, "multiplier": 9.0},
    
]

# Velocidades (km/h) por tipo de vía (simple)
SPEED_KMH = {
    "motorway": 80, "trunk": 60, "primary": 50,
    "secondary": 40, "tertiary": 30,
    "unclassified": 25, "residential": 20,
    "service": 15, "living_street": 10
}


# =========================
# GRAFO
# =========================

def ensure_edge_lengths(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Asegura que exista 'length' (metros) en las aristas.
    En OSMnx moderno: ox.distance.add_edge_lengths(G)
    """
    # Si ya hay length en alguna arista, asumimos que está ok
    has_len = False
    for _, _, _, data in G.edges(keys=True, data=True):
        if "length" in  data:
            has_len = True
            break

    if not has_len:
        G = ox.distance.add_edge_lengths(G)

    return G


def ensure_graph(center_latlon: Tuple[float, float], dist_m: int, graph_file: Path) -> nx.MultiDiGraph:
    """
    Carga grafo desde disco; si no existe, lo descarga por RADIO (evita queries gigantes).
    """
    ox.settings.use_cache = True
    ox.settings.log_console = True

    if graph_file.exists():
        print(f"[OK] Cargando grafo desde: {graph_file.resolve()}")
        G = ox.load_graphml(graph_file)
        G = ensure_edge_lengths(G)
        return G

    print("[INFO] Descargando grafo de OSM por RADIO (rápido y manejable)...")
    G = ox.graph_from_point(center_latlon, dist=dist_m, network_type=NETWORK_TYPE, simplify=True)
    G = ensure_edge_lengths(G)

    ox.save_graphml(G, graph_file)
    print(f"[OK] Guardado en: {graph_file.resolve()}")
    return G


# =========================
# KD-TREE
# =========================

def build_kdtree(G: nx.MultiDiGraph) -> Tuple[List[int], np.ndarray, cKDTree]:
    nodes = list(G.nodes())
    coords = np.array([(G.nodes[n]["y"], G.nodes[n]["x"]) for n in nodes], dtype=float)  # (lat, lon)
    tree = cKDTree(coords)
    return nodes, coords, tree


def nearest_node(nodes: List[int], tree: cKDTree, lat: float, lon: float) -> int:
    _, idx = tree.query([lat, lon], k=1)
    return nodes[int(idx)]


# =========================
# PESOS (TIEMPO / LLUVIA)
# =========================

def edge_highway_value(highway) -> str:
    if isinstance(highway, list) and len(highway) > 0:
        return str(highway[0])
    if isinstance(highway, str):
        return highway
    return "residential"


def add_time_weights(G: nx.MultiDiGraph) -> None:
    """
    Agrega 'time_s' por arista: length/speed.
    """
    for u, v, k, data in G.edges(keys=True, data=True):
        length_m = float(data.get("length", 1.0))
        hw = edge_highway_value(data.get("highway", "residential"))
        speed_kmh = SPEED_KMH.get(hw, SPEED_KMH["residential"])
        speed_mps = speed_kmh * 1000.0 / 3600.0
        data["time_s"] = length_m / max(speed_mps, 0.1)


def great_circle_m(lat1, lon1, lat2, lon2) -> float:
    return float(ox.distance.great_circle(lat1, lon1, lat2, lon2))


def risk_penalty_factor(lat: float, lon: float, zones: List[Dict]) -> float:
    factor = 1.0
    for z in zones:
        clat, clon = z["center"]
        radius = float(z["radius_m"])
        mult = float(z["multiplier"])
        d = great_circle_m(lat, lon, clat, clon)
        if d <= radius:
            factor = max(factor, mult)
    return factor


def apply_rain_scenario(G: nx.MultiDiGraph, zones: List[Dict]) -> None:
    """
    Crea 'time_rain_s' penalizando aristas cuya mitad cae dentro de una zona de riesgo.
    """
    for u, v, k, data in G.edges(keys=True, data=True):
        base_t = float(data.get("time_s", 1.0))
        lat_u, lon_u = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
        lat_v, lon_v = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
        mid_lat, mid_lon = (lat_u + lat_v) / 2.0, (lon_u + lon_v) / 2.0

        factor = risk_penalty_factor(mid_lat, mid_lon, zones)
        data["time_rain_s"] = base_t * factor


# =========================
# RUTEO
# =========================

def a_star_route(G: nx.MultiDiGraph, source: int, target: int, weight: str) -> List[int]:
    def heuristic(n1: int, n2: int) -> float:
        lat1, lon1 = G.nodes[n1]["y"], G.nodes[n1]["x"]
        lat2, lon2 = G.nodes[n2]["y"], G.nodes[n2]["x"]
        # Heurística de distancia (en metros). Para tiempo estricto se divide por vmax.
        return great_circle_m(lat1, lon1, lat2, lon2)

    return nx.astar_path(G, source, target, heuristic=heuristic, weight=weight)


def dijkstra_route(G: nx.MultiDiGraph, source: int, target: int, weight: str) -> List[int]:
    return nx.shortest_path(G, source, target, weight=weight, method="dijkstra")


def route_stats(G: nx.MultiDiGraph, route: List[int]) -> Dict[str, float]:
    total_len = 0.0
    total_time = 0.0
    total_time_rain = 0.0

    for a, b in zip(route[:-1], route[1:]):
        edict = G.get_edge_data(a, b)
        if not edict:
            continue

        # Elegir la arista con menor length entre a->b
        best_key = min(edict.keys(), key=lambda kk: float(edict[kk].get("length", 1e18)))
        data = edict[best_key]

        total_len += float(data.get("length", 0.0))
        total_time += float(data.get("time_s", 0.0))
        total_time_rain += float(data.get("time_rain_s", data.get("time_s", 0.0)))

    return {
        "distance_km": total_len / 1000.0,
        "time_min": total_time / 60.0,
        "time_rain_min": total_time_rain / 60.0,
        "nodes_in_route": float(len(route)),
    }


# =========================
# MAPA
# =========================

def make_map(G: nx.MultiDiGraph, route_normal: List[int], route_rain: List[int],
             origin_latlon, dest_latlon) -> folium.Map:
    m = folium.Map(location=origin_latlon, zoom_start=13)

    folium.Marker(origin_latlon, tooltip="Origen").add_to(m)
    folium.Marker(dest_latlon, tooltip="Destino").add_to(m)

    def rt_to_latlon(rt: List[int]) -> List[Tuple[float, float]]:
        return [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in rt]

    folium.PolyLine(rt_to_latlon(route_normal), weight=6, opacity=0.8, tooltip="Ruta normal").add_to(m)
    folium.PolyLine(rt_to_latlon(route_rain), weight=6, opacity=0.8, tooltip="Ruta lluvia").add_to(m)

    for z in RISK_ZONES:
        folium.Circle(
            location=z["center"],
            radius=float(z["radius_m"]),
            fill=True,
            fill_opacity=0.15,
            tooltip=f"Zona riesgo (x{z['multiplier']})"
        ).add_to(m)

    return m


# =========================
# MAIN
# =========================

def run_routing(origin_latlon, dest_latlon):
    G = ensure_graph(PLACE_CENTER, DIST_METERS, GRAPH_FILE)

    add_time_weights(G)
    apply_rain_scenario(G, RISK_ZONES)

    nodes, _, tree = build_kdtree(G)

    o_node = nearest_node(nodes, tree, origin_latlon[0], origin_latlon[1])
    d_node = nearest_node(nodes, tree, dest_latlon[0], dest_latlon[1])
    print(f"[OK] Nodo origen: {o_node} | Nodo destino: {d_node}")

    # A* normal
    route_a_time = a_star_route(G, o_node, d_node, weight="time_s")

    # A* lluvia
    route_a_rain = a_star_route(G, o_node, d_node, weight="time_rain_s")

    stats_a = route_stats(G, route_a_time)
    stats_r = route_stats(G, route_a_rain)

    print("\n=== RESULTADOS ===")
    print(f"A* normal : {stats_a['distance_km']:.2f} km | {stats_a['time_min']:.1f} min")
    print(f"A* lluvia : {stats_r['distance_km']:.2f} km | {stats_r['time_rain_min']:.1f} min")

    # Mapa
    out_html = Path("rutas_puno.html")
    m = make_map(G, route_a_time, route_a_rain, origin_latlon, dest_latlon)
    m.save(out_html)

    print(f"[OK] Mapa generado: {out_html.resolve()}")

    return {
    "distance_km": stats_a["distance_km"],
    "time_normal_min": stats_a["time_min"],
    "time_rain_min": stats_r["time_rain_min"],
    "map_file": str(out_html)
    }



if __name__ == "__main__":
    ORIGIN_LATLON = (-15.8459, -70.0217)
    DEST_LATLON   = (-15.8239, -70.0194)
    run_routing(ORIGIN_LATLON, DEST_LATLON)

