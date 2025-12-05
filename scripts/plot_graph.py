#!/usr/bin/env python3
"""
Plot the full PeMS D7 freeway graph in a single plot.

- Loads:
    * d07_text_meta_2023_12_22.txt  (PeMS metadata, TSV)
    * adjacency_matrix.npz          (CSR sparse matrix)
    * station_ids.csv               (index -> station_id mapping)

- Plots:
    * All stations as points (lat/lon)
    * All adjacency edges as line segments between stations

Markers:
    - Circles: mainline-like (ML, HV, CD, and unknown types)
    - Triangles: ramp-like (OR, FR, FF)

This gives a quick visual check that:
    - The chains trace the freeway geometry
    - Ramps/connectors attach at interchanges
"""

import numpy as np
import pandas as pd
from scipy import sparse
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

PEMS_META_PATH = "../../dataset/d07_text_meta_2023_12_22.txt"  # PeMS metadata
ADJ_NPZ_PATH = "../../dataset/adjacency_matrix_/adjacency_matrix.npz"  # adjacency matrix from build script
STATION_IDS_CSV = "../../dataset/adjacency_matrix/station_ids_to_matrix_index.csv"  # mapping from row/col index -> station_id


# ----------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------


def load_metadata(path):
    df = pd.read_csv(path, sep="\t")
    cols = ["ID", "Fwy", "Dir", "Abs_PM", "Latitude", "Longitude", "Type"]
    meta = df[cols].copy()
    meta = meta.dropna(subset=["ID", "Fwy", "Dir", "Abs_PM", "Latitude", "Longitude"])
    meta["ID"] = meta["ID"].astype(int)
    meta["Fwy"] = meta["Fwy"].astype(int)
    meta["Abs_PM"] = pd.to_numeric(meta["Abs_PM"], errors="coerce")
    meta["Dir"] = meta["Dir"].astype(str).str.strip()
    meta["Type"] = meta["Type"].astype(str).str.strip()
    meta = meta.dropna(subset=["Abs_PM"])
    return meta


def load_adjacency(adj_path, ids_path):
    A = sparse.load_npz(adj_path).tocsr()
    id_df = pd.read_csv(ids_path)
    station_ids = id_df["station_id"].to_numpy()
    id_to_idx = {sid: i for i, sid in enumerate(station_ids)}
    return A, station_ids, id_to_idx


# ----------------------------------------------------------------------
# Build global structures
# ----------------------------------------------------------------------


def build_global_structures(meta, A, station_ids):
    """
    Build:
        - sid_to_coord: station ID -> (lon, lat)
        - sid_to_type:  station ID -> Type
        - edges: list of (sid_u, sid_v, weight)
    """
    # Keep only stations that appear in adjacency
    meta_sub = meta[meta["ID"].isin(station_ids)].copy()
    meta_sub = meta_sub.drop_duplicates(subset=["ID"])

    # Maps
    sid_to_coord = {}
    sid_to_type = {}
    for _, row in meta_sub.iterrows():
        sid = int(row["ID"])
        lon = float(row["Longitude"])
        lat = float(row["Latitude"])
        sid_to_coord[sid] = (lon, lat)
        sid_to_type[sid] = row["Type"]

    # Collect edges from adjacency
    rows, cols = A.nonzero()
    data = A.data
    edges = []
    for i, j, w in zip(rows, cols, data):
        sid_u = station_ids[i]
        sid_v = station_ids[j]
        # Only consider edges where both stations have metadata
        if sid_u in sid_to_coord and sid_v in sid_to_coord:
            edges.append((sid_u, sid_v, float(w)))

    return sid_to_coord, sid_to_type, edges


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------


def plot_full_network(
    sid_to_coord, sid_to_type, edges, title="PeMS D7 Freeway Graph (All Routes)"
):
    """
    Plot the full network: all stations and all edges.

    sid_to_coord: dict[station_id] -> (lon, lat)
    sid_to_type:  dict[station_id] -> Type
    edges: list of (sid_u, sid_v, weight)
    """
    MAINLINE_TYPES = {"ML", "HV", "CD"}
    RAMP_TYPES = {"OR", "FR", "FF"}

    # Separate nodes by type
    xs_main, ys_main = [], []
    xs_ramp, ys_ramp = [], []

    for sid, (lon, lat) in sid_to_coord.items():
        typ = sid_to_type.get(sid, "")
        if typ in RAMP_TYPES:
            xs_ramp.append(lon)
            ys_ramp.append(lat)
        else:
            xs_main.append(lon)
            ys_main.append(lat)

    fig, ax = plt.subplots(figsize=(10, 10))

    # Plot edges first (lines)
    # Optional: you could subsample edges if it's too dense visually.
    for sid_u, sid_v, w in edges:
        lon_u, lat_u = sid_to_coord[sid_u]
        lon_v, lat_v = sid_to_coord[sid_v]
        ax.plot([lon_u, lon_v], [lat_u, lat_v], linewidth=0.5, alpha=0.4)

    # Plot mainline-like stations
    ax.scatter(xs_main, ys_main, s=10, marker="o", label="Mainline / HOV / CD / other")

    # Plot ramp/connector stations
    if xs_ramp:
        ax.scatter(
            xs_ramp, ys_ramp, s=15, marker="^", label="Ramps / connectors (OR/FR/FF)"
        )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect("equal", "box")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------


def main():
    print("Loading PeMS metadata...")
    meta = load_metadata(PEMS_META_PATH)
    print(f"Metadata stations: {len(meta)}")

    print("Loading adjacency and station IDs...")
    A, station_ids, id_to_idx = load_adjacency(ADJ_NPZ_PATH, STATION_IDS_CSV)
    print(f"Adjacency: shape={A.shape}, nnz={A.nnz}")

    print("Building global structures...")
    sid_to_coord, sid_to_type, edges = build_global_structures(meta, A, station_ids)
    print(f"Stations in graph (with coords): {len(sid_to_coord)}")
    print(f"Edges in graph: {len(edges)}")

    print("Plotting full network...")
    plot_full_network(sid_to_coord, sid_to_type, edges)

    print("Done.")


if __name__ == "__main__":
    main()
