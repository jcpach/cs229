#!/usr/bin/env python3
"""
Build PeMS D7 freeway graph using PeMS metadata + OSM motorway geometry.

Outputs (into OUTPUT_DIR):

- adjacency_binary.npz  : CSR sparse matrix (N x N), entries = 1 if edge exists
- vertices.csv          : vertex table (one row per station, aligned with rows/cols)
- X.npy                 : node feature matrix (N x F)
- edge_index.npy        : 2 x E array of [src_idx; dst_idx]
- edge_weight.npy       : length-E array with normalized weights in [0, 1]

Stations / edges:

- Uses all station types in metadata:
    ML (mainline), HV (HOV), CD (collector-distributor),
    OR (on-ramp), FR (off-ramp), FF (freeway-freeway connector),
    and any unknown types (treated as mainline-like).

- Mainline-like adjacency (ML/HV/CD/+unknown):
    * Group by (Fwy, Dir), sort by Abs_PM.
    * Connect consecutive stations in traffic direction:
        - N/E: smaller Abs_PM -> larger Abs_PM
        - S/W: reversed
    * Distance = haversine between station coordinates.

- Ramp/connector adjacency (OR/FR/FF):
    * Snap stations to OSM nodes:
        - ML/HV/CD -> motorway nodes for that freeway (from 'ref' tag)
        - OR/FR/FF -> motorway_link nodes
    * For each ramp/connector:
        - Find motorway_link ways containing its snapped node.
        - For that station's Fwy, find junction nodes where the link
          meets a motorway of that freeway.
        - Choose junction with minimum path length along the link.
        - Attach to nearest mainline station of same (Fwy, Dir) from junction.
        - Distance = link path length + haversine(junction, mainline).
    * Directions:
        - OR: ramp -> mainline
        - FR: mainline -> ramp
        - FF: both directions.

- Distances:
    * Normalized globally to [0, 1]:
        norm = (d - d_min) / (d_max - d_min)
        weight = 1 - norm

Requires: pandas, numpy, scipy
"""

import math
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------
# CONFIG – set via command line or environment variables
# ----------------------------------------------------------------------

from pathlib import Path
import argparse

DATASET_DIR = Path(__file__).parent.parent.parent / "dataset"
DEFAULT_PEMS_META_PATH = DATASET_DIR / "d07_text_meta_2023_12_22.txt"
DEFAULT_OSM_PATH = DATASET_DIR / "export.osm"
DEFAULT_OUTPUT_DIR = DATASET_DIR / "adjacency_matrix_v2"


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------


def haversine_m(lat1, lon1, lat2, lon2):
    """
    Haversine distance between two (lat, lon) points in meters.
    """
    R = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def extract_route_numbers(ref_str):
    """
    Extract integer route numbers from an OSM 'ref' string.

    Examples:
        "I 10"            -> [10]
        "CA 14;CA 138"    -> [14, 138]
        "CA 14 Truck"     -> [14]
        "US 101;CA 23"    -> [101, 23]
    """
    if not ref_str:
        return []
    nums = re.findall(r"\d+", ref_str)
    return [int(n) for n in nums]


# ----------------------------------------------------------------------
# Load PeMS metadata
# ----------------------------------------------------------------------


def load_pems_metadata(path):
    """
    Load PeMS D7 metadata from TSV and clean basic columns.

    Returns:
        stations: DataFrame with columns:
            ID, Fwy, Dir, Abs_PM, Latitude, Longitude, Type
    """
    df = pd.read_csv(path, sep="\t")

    cols = ["ID", "Fwy", "Dir", "Abs_PM", "Latitude", "Longitude", "Type"]
    stations = df[cols].copy()

    stations = stations.dropna(
        subset=["ID", "Fwy", "Dir", "Abs_PM", "Latitude", "Longitude", "Type"]
    )
    stations["ID"] = stations["ID"].astype(int)
    stations["Fwy"] = stations["Fwy"].astype(int)
    stations["Abs_PM"] = pd.to_numeric(stations["Abs_PM"], errors="coerce")
    stations = stations.dropna(subset=["Abs_PM"])

    stations["Dir"] = stations["Dir"].astype(str).str.strip()
    stations["Type"] = stations["Type"].astype(str).str.strip()

    known_types = {"ML", "OR", "FR", "HV", "FF", "CD"}
    found_types = set(stations["Type"].unique())
    unknown = found_types - known_types
    if unknown:
        print("WARNING: Found unknown station types:", unknown)
        print("These will be treated as mainline-like for graph construction.")

    return stations


# ----------------------------------------------------------------------
# Load OSM way/node data
# ----------------------------------------------------------------------


def load_osm(path):
    """
    Parse OSM file, extracting:
        nodes: dict[node_id] = (lat, lon)
        ways: dict[way_id] = {
            "highway": "motorway" or "motorway_link",
            "ref":     ref_string_or_None,
            "nodes":   [node_ids]
        }
        node_to_ways: dict[node_id] -> list of way_ids
    """
    print("Parsing OSM:", path)
    tree = ET.parse(path)
    root = tree.getroot()

    nodes = {}
    ways = {}
    node_to_ways = defaultdict(list)

    for elem in root:
        if elem.tag == "node":
            nid = int(elem.attrib["id"])
            lat = float(elem.attrib["lat"])
            lon = float(elem.attrib["lon"])
            nodes[nid] = (lat, lon)

        elif elem.tag == "way":
            wid = int(elem.attrib["id"])
            highway_val = None
            ref_val = None
            nds = []

            for child in elem:
                if child.tag == "nd":
                    nds.append(int(child.attrib["ref"]))
                elif child.tag == "tag":
                    k = child.attrib.get("k")
                    v = child.attrib.get("v")
                    if k == "highway":
                        highway_val = v
                    elif k == "ref":
                        ref_val = v

            if highway_val in {"motorway", "motorway_link"}:
                ways[wid] = {
                    "highway": highway_val,
                    "ref": ref_val,
                    "nodes": nds,
                }
                for n in nds:
                    node_to_ways[n].append(wid)

    print(
        f"Loaded {len(nodes)} nodes and {len(ways)} motorway/motorway_link ways from OSM."
    )
    return nodes, ways, node_to_ways


def build_motorway_indices(nodes, ways):
    """
    Build indices for motorway and motorway_link nodes.

    Returns:
        motorway_nodes_by_fwy: dict[fwy] -> set(node_ids) on that motorway
        node_is_motorway:      dict[node_id] -> bool
        node_is_motorway_link: dict[node_id] -> bool
        link_way_ids:          list of motorway_link way IDs
    """
    motorway_nodes_by_fwy = defaultdict(set)
    node_is_motorway = defaultdict(bool)
    node_is_motorway_link = defaultdict(bool)
    link_way_ids = []

    for wid, info in ways.items():
        hw = info["highway"]
        ref = info["ref"]
        nds = info["nodes"]

        if hw == "motorway":
            route_nums = extract_route_numbers(ref)
            for n in nds:
                node_is_motorway[n] = True
                for f in route_nums:
                    motorway_nodes_by_fwy[f].add(n)
        elif hw == "motorway_link":
            link_way_ids.append(wid)
            for n in nds:
                node_is_motorway_link[n] = True

    return motorway_nodes_by_fwy, node_is_motorway, node_is_motorway_link, link_way_ids


def build_kdtrees_for_mainline(nodes, motorway_nodes_by_fwy):
    """
    Build KDTree of node coords for each freeway's motorway nodes.

    Returns:
        mainline_snap_index: dict[fwy] -> {
            "node_ids": [node_id],
            "coords":   N x 2 array (lat, lon),
            "kdtree":   cKDTree
        }
    """
    mainline_snap_index = {}

    for fwy, node_ids in motorway_nodes_by_fwy.items():
        if not node_ids:
            continue
        node_ids = list(node_ids)
        coords = np.array([nodes[n] for n in node_ids])  # (lat, lon)
        tree = cKDTree(coords)
        mainline_snap_index[fwy] = {
            "node_ids": node_ids,
            "coords": coords,
            "kdtree": tree,
        }

    return mainline_snap_index


def build_kdtree_for_ramps(nodes, node_is_motorway_link):
    """
    Build KDTree for all motorway_link nodes.
    """
    ramp_node_ids = [nid for nid, flag in node_is_motorway_link.items() if flag]
    coords = (
        np.array([nodes[n] for n in ramp_node_ids])
        if ramp_node_ids
        else np.zeros((0, 2))
    )
    tree = cKDTree(coords) if len(ramp_node_ids) > 0 else None
    return {
        "node_ids": ramp_node_ids,
        "coords": coords,
        "kdtree": tree,
    }


# ----------------------------------------------------------------------
# Snap stations to OSM nodes
# ----------------------------------------------------------------------


def snap_stations_to_osm(stations, nodes, mainline_snap_index, ramp_snap_index):
    """
    Snap stations to OSM nodes:

    - ML/HV/CD (+ unknown) -> motorway nodes of that Fwy
    - OR/FR/FF             -> motorway_link nodes

    Returns:
        station_snap_node: dict[station_id] -> node_id
    """
    MAINLINE_TYPES = {"ML", "HV", "CD"}
    RAMP_TYPES = {"OR", "FR", "FF"}

    station_snap_node = {}

    for idx, row in stations.iterrows():
        sid = int(row["ID"])
        fwy = int(row["Fwy"])
        typ = row["Type"].upper()
        lat, lon = float(row["Latitude"]), float(row["Longitude"])

        if typ in RAMP_TYPES:
            kdt = ramp_snap_index["kdtree"]
            if kdt is None or len(ramp_snap_index["node_ids"]) == 0:
                raise RuntimeError("No motorway_link nodes in OSM; cannot snap ramps.")
            dist, i = kdt.query([lat, lon], k=1)
            node_id = ramp_snap_index["node_ids"][i]
            station_snap_node[sid] = node_id
        else:
            idx_info = mainline_snap_index.get(fwy)
            if idx_info is None:
                # fallback: snap to any ramp node if freeway not found
                print(
                    f"WARNING: Fwy {fwy} has no motorway nodes in OSM index; "
                    f"snapping station {sid} to global ramp nodes instead."
                )
                kdt = ramp_snap_index["kdtree"]
                dist, i = kdt.query([lat, lon], k=1)
                node_id = ramp_snap_index["node_ids"][i]
                station_snap_node[sid] = node_id
            else:
                kdt = idx_info["kdtree"]
                dist, i = kdt.query([lat, lon], k=1)
                node_id = idx_info["node_ids"][i]
                station_snap_node[sid] = node_id

    return station_snap_node


# ----------------------------------------------------------------------
# Mainline edges (PeMS-based)
# ----------------------------------------------------------------------


def build_edges_mainline(stations):
    """
    Build directed edges for mainline-like stations (ML, HV, CD, and unknown).

    For each (Fwy, Dir):
        - sort by Abs_PM
        - connect consecutive stations in traffic direction

    Returns:
        edges_raw: list of (id_u, id_v, dist_m)
    """
    RAMP_TYPES = {"OR", "FR", "FF"}

    main = stations[~stations["Type"].isin(RAMP_TYPES)].copy()
    edges_raw = []

    grouped = main.groupby(["Fwy", "Dir"])
    for (fwy, d), grp in grouped:
        grp_sorted = grp.sort_values("Abs_PM")

        ids = grp_sorted["ID"].to_numpy()
        lats = grp_sorted["Latitude"].to_numpy()
        lons = grp_sorted["Longitude"].to_numpy()

        for i in range(len(ids) - 1):
            id_a, id_b = ids[i], ids[i + 1]
            lat_a, lon_a = lats[i], lons[i]
            lat_b, lon_b = lats[i + 1], lons[i + 1]

            if d.upper() in {"N", "E"}:
                upstream_id, upstream_lat, upstream_lon = id_a, lat_a, lon_a
                downstream_id, downstream_lat, downstream_lon = id_b, lat_b, lon_b
            else:
                upstream_id, upstream_lat, upstream_lon = id_b, lat_b, lon_b
                downstream_id, downstream_lat, downstream_lon = id_a, lat_a, lon_a

            dist_m = haversine_m(
                upstream_lat, upstream_lon, downstream_lat, downstream_lon
            )
            edges_raw.append((upstream_id, downstream_id, dist_m))

    return edges_raw


# ----------------------------------------------------------------------
# Ramp / connector edges (OSM-based)
# ----------------------------------------------------------------------


def path_length_along_way(nodes, way_node_ids, idx_a, idx_b):
    """
    Sum haversine distances along a way between indices idx_a and idx_b.
    """
    if idx_a == idx_b:
        return 0.0
    i0, i1 = sorted((idx_a, idx_b))
    d = 0.0
    for i in range(i0, i1):
        n1 = way_node_ids[i]
        n2 = way_node_ids[i + 1]
        lat1, lon1 = nodes[n1]
        lat2, lon2 = nodes[n2]
        d += haversine_m(lat1, lon1, lat2, lon2)
    return d


def build_edges_ramps(
    stations,
    nodes,
    ways,
    node_to_ways,
    motorway_nodes_by_fwy,
    station_snap_node,
):
    """
    Build directed edges for ramp / connector stations (OR, FR, FF) using
    motorway_link geometry.

    Returns:
        edges_raw: list of (id_u, id_v, dist_m)
    """
    RAMP_TYPES = {"OR", "FR", "FF"}

    # Mainline subset and grouping
    mainline_mask = ~stations["Type"].isin(RAMP_TYPES)
    mainline = stations[mainline_mask].copy()
    mainline_by_fwy_dir = {(f, d): g for (f, d), g in mainline.groupby(["Fwy", "Dir"])}

    # Precompute link way nodes & junctions
    motorway_nodes_by_fwy = {f: set(nds) for f, nds in motorway_nodes_by_fwy.items()}
    link_way_nodes = {}
    link_way_junction_nodes_by_fwy = {}

    for wid, info in ways.items():
        if info["highway"] != "motorway_link":
            continue
        nds = info["nodes"]
        link_way_nodes[wid] = nds
        for fwy, mw_nodes in motorway_nodes_by_fwy.items():
            j_nodes = [n for n in nds if n in mw_nodes]
            if j_nodes:
                link_way_junction_nodes_by_fwy[(wid, fwy)] = j_nodes

    edges_raw = []

    # Reverse mapping node -> stations (if multiple snap to same node)
    node_to_stations = defaultdict(list)
    for sid, nid in station_snap_node.items():
        node_to_stations[nid].append(sid)

    ramps = stations[stations["Type"].isin(RAMP_TYPES)].copy()

    for idx, ramp in ramps.iterrows():
        sid_r = int(ramp["ID"])
        fwy = int(ramp["Fwy"])
        d = ramp["Dir"]
        typ = ramp["Type"].upper()
        node_r = station_snap_node[sid_r]

        # motorway_link ways containing node_r
        link_wids = [
            wid
            for wid in node_to_ways.get(node_r, [])
            if ways[wid]["highway"] == "motorway_link"
        ]

        best_j = None
        best_link_wid = None
        best_link_dist = None

        for wid in link_wids:
            way_nodes = link_way_nodes.get(wid, [])
            if not way_nodes:
                continue

            j_nodes = link_way_junction_nodes_by_fwy.get((wid, fwy), [])
            if not j_nodes:
                continue

            try:
                idx_r = way_nodes.index(node_r)
            except ValueError:
                continue

            for j in j_nodes:
                try:
                    idx_j = way_nodes.index(j)
                except ValueError:
                    continue
                link_dist = path_length_along_way(nodes, way_nodes, idx_r, idx_j)
                if best_link_dist is None or link_dist < best_link_dist:
                    best_link_dist = link_dist
                    best_j = j
                    best_link_wid = wid

        main_candidate = mainline_by_fwy_dir.get((fwy, d))
        if (
            best_j is not None
            and main_candidate is not None
            and not main_candidate.empty
        ):
            lat_j, lon_j = nodes[best_j]
            ml_coords = main_candidate[["Latitude", "Longitude"]].to_numpy()
            ml_ids = main_candidate["ID"].to_numpy()
            dists = np.array(
                [haversine_m(lat_j, lon_j, lat_m, lon_m) for lat_m, lon_m in ml_coords]
            )
            j_idx = np.argmin(dists)
            sid_m = int(ml_ids[j_idx])
            dist_j_to_m = float(dists[j_idx])
            total_dist = float(best_link_dist) + dist_j_to_m
        else:
            # fallback: nearest mainline station by straight-line distance
            if main_candidate is None or main_candidate.empty:
                print(
                    f"WARNING: No mainline candidate for ramp station {sid_r} (Fwy={fwy}, Dir={d}). Skipping."
                )
                continue
            lat_r, lon_r = float(ramp["Latitude"]), float(ramp["Longitude"])
            ml_coords = main_candidate[["Latitude", "Longitude"]].to_numpy()
            ml_ids = main_candidate["ID"].to_numpy()
            dists = np.array(
                [haversine_m(lat_r, lon_r, lat_m, lon_m) for lat_m, lon_m in ml_coords]
            )
            j_idx = np.argmin(dists)
            sid_m = int(ml_ids[j_idx])
            total_dist = float(dists[j_idx])

        # create edges based on type
        if typ == "OR":
            edges_raw.append((sid_r, sid_m, total_dist))
        elif typ == "FR":
            edges_raw.append((sid_m, sid_r, total_dist))
        elif typ == "FF":
            edges_raw.append((sid_m, sid_r, total_dist))
            edges_raw.append((sid_r, sid_m, total_dist))

    return edges_raw


# ----------------------------------------------------------------------
# Normalization and graph structures
# ----------------------------------------------------------------------


def normalize_weights(edges_raw):
    """
    Given [(u, v, d), ...], normalize distances to [0, 1]:

        w = 1 - (d - d_min) / (d_max - d_min)

    If all distances are equal, w = 1 for all.
    """
    if not edges_raw:
        return []

    dists = np.array([e[2] for e in edges_raw])
    d_min = float(dists.min())
    d_max = float(dists.max())

    if d_max == d_min:
        return [(u, v, 1.0) for (u, v, _) in edges_raw]

    edges = []
    for u, v, d in edges_raw:
        norm = (d - d_min) / (d_max - d_min)
        w = 1.0 - norm
        edges.append((u, v, float(w)))

    return edges


def build_graph_structures(stations, edges):
    """
    Build:
      - A_bin: binary adjacency (CSR, N x N), entries = 1 if edge exists
      - vertices: DataFrame, one row per node
      - X: node feature matrix (N x F)
      - edge_index: 2 x E array of [src_idx; dst_idx]
      - edge_weight: length-E array of weights in [0, 1]
    """
    station_ids = np.sort(stations["ID"].unique())
    id_to_idx = {sid: i for i, sid in enumerate(station_ids)}

    src_idx = []
    dst_idx = []
    edge_weight = []

    for u, v, w in edges:
        if u not in id_to_idx or v not in id_to_idx:
            continue
        i = id_to_idx[u]
        j = id_to_idx[v]
        src_idx.append(i)
        dst_idx.append(j)
        edge_weight.append(float(w))

    src_idx = np.array(src_idx, dtype=np.int64)
    dst_idx = np.array(dst_idx, dtype=np.int64)
    edge_weight = np.array(edge_weight, dtype=np.float32)

    N = len(station_ids)
    data = np.ones_like(edge_weight, dtype=np.float32)
    A_bin = sparse.csr_matrix((data, (src_idx, dst_idx)), shape=(N, N))

    base_cols = ["ID", "Fwy", "Dir", "Abs_PM", "Latitude", "Longitude", "Type"]
    meta = stations[base_cols].drop_duplicates(subset=["ID"]).copy()
    meta = meta.set_index("ID").reindex(station_ids)
    vertices = meta.reset_index().rename(columns={"index": "station_id"})

    # Optional: numeric node features
    dir_categories = {d: i for i, d in enumerate(sorted(vertices["Dir"].unique()))}
    type_categories = {t: i for i, t in enumerate(sorted(vertices["Type"].unique()))}

    vertices["dir_id"] = vertices["Dir"].map(dir_categories)
    vertices["type_id"] = vertices["Type"].map(type_categories)

    X = np.stack(
        [
            vertices["Fwy"].to_numpy(dtype=float),
            vertices["Abs_PM"].to_numpy(dtype=float),
            vertices["Latitude"].to_numpy(dtype=float),
            vertices["Longitude"].to_numpy(dtype=float),
            vertices["dir_id"].to_numpy(dtype=float),
            vertices["type_id"].to_numpy(dtype=float),
        ],
        axis=1,
    )

    edge_index = np.vstack([src_idx, dst_idx])  # shape (2, E)

    return A_bin, vertices, X, edge_index, edge_weight


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Build PeMS D7 adjacency graph from PeMS metadata + OSM data")
    parser.add_argument("--pems-meta", type=Path, default=DEFAULT_PEMS_META_PATH,
                        help="Path to PeMS metadata TSV file")
    parser.add_argument("--osm-path", type=Path, default=DEFAULT_OSM_PATH,
                        help="Path to OSM export file (motorway + motorway_link)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Output directory for graph files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading PeMS metadata...")
    stations = load_pems_metadata(str(args.pems_meta))
    print(f"Loaded {len(stations)} stations.")
    print("Station types:", stations["Type"].value_counts().to_dict())

    print("Loading OSM data...")
    nodes, ways, node_to_ways = load_osm(str(args.osm_path))

    print("Building motorway indices...")
    motorway_nodes_by_fwy, node_is_motorway, node_is_motorway_link, link_way_ids = (
        build_motorway_indices(nodes, ways)
    )

    print("Building KD-trees for snapping...")
    mainline_snap_index = build_kdtrees_for_mainline(nodes, motorway_nodes_by_fwy)
    ramp_snap_index = build_kdtree_for_ramps(nodes, node_is_motorway_link)

    print("Snapping stations to OSM nodes...")
    station_snap_node = snap_stations_to_osm(
        stations, nodes, mainline_snap_index, ramp_snap_index
    )

    print("Building mainline edges (PeMS-based)...")
    edges_main = build_edges_mainline(stations)
    print(f"Mainline edges: {len(edges_main)}")

    print("Building ramp / connector edges (OSM-based)...")
    edges_ramps = build_edges_ramps(
        stations,
        nodes,
        ways,
        node_to_ways,
        motorway_nodes_by_fwy,
        station_snap_node,
    )
    print(f"Ramp/connector edges: {len(edges_ramps)}")

    edges_raw = edges_main + edges_ramps
    print(f"Total raw edges: {len(edges_raw)}")

    print("Normalizing distances into [0, 1] weights...")
    edges = normalize_weights(edges_raw)

    print(
        "Building graph structures (binary adjacency + vertices + edge_index/edge_weight)..."
    )
    A_bin, vertices, X, edge_index, edge_weight = build_graph_structures(
        stations, edges
    )
    print(f"A_bin shape={A_bin.shape}, nnz={A_bin.nnz}")
    print(f"Vertices rows={len(vertices)}, X shape={X.shape}")
    print(f"edge_index shape={edge_index.shape}, edge_weight shape={edge_weight.shape}")

    # Save everything
    adj_path = args.output_dir / "adjacency_binary.npz"
    vert_path = args.output_dir / "vertices.csv"
    x_path = args.output_dir / "X.npy"
    ei_path = args.output_dir / "edge_index.npy"
    ew_path = args.output_dir / "edge_weight.npy"

    print(f"Saving binary adjacency to {adj_path} ...")
    sparse.save_npz(adj_path, A_bin)

    print(f"Saving vertices to {vert_path} ...")
    vertices.to_csv(vert_path, index=False)

    print(f"Saving node features to {x_path} ...")
    np.save(x_path, X)

    print(f"Saving edge_index to {ei_path} ...")
    np.save(ei_path, edge_index)

    print(f"Saving edge_weight to {ew_path} ...")
    np.save(ew_path, edge_weight)

    print("Done.")


if __name__ == "__main__":
    main()
