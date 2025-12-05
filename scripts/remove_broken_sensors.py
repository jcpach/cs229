#!/usr/bin/env python
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import polars as pl
from scipy import sparse


# ==========================================================
# GRAPH LOADER (your original function)
# ==========================================================
def load_graph(graph_dir: Path) -> Dict[str, Any]:
    """Load graph files and preserve station ordering."""

    adj = sparse.load_npz(graph_dir / "adjacency_binary.npz")
    vertices = pl.read_csv(graph_dir / "vertices.csv")
    vertices = vertices.rename({"ID": "station_id"})  # ensure consistent naming
    vertices = vertices.cast({"station_id": pl.Utf8})
    node_order = vertices["station_id"].to_list()

    edge_index = np.load(graph_dir / "edge_index.npy")
    edge_weight = np.load(graph_dir / "edge_weight.npy")

    graph = {
        "adjacency": adj,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "vertices": vertices,
        "node_order": node_order,
    }

    x_path = graph_dir / "X.npy"
    graph["node_features"] = np.load(x_path) if x_path.exists() else None

    return graph


# ==========================================================
# UTILS
# ==========================================================
def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sigma = np.nanstd(x)
    if sigma == 0 or np.isnan(sigma):
        return np.zeros_like(x)
    return (x - mu) / sigma


# ==========================================================
# STEP 1: SENSOR STATS & QUALITY FILTER
# ==========================================================
def compute_sensor_stats(
    parquet_paths: List[Path],
    target_col: str = "total_flow",
) -> pl.DataFrame:
    """
    Compute per-station statistics from raw parquet files.

    Expects columns:
      - 'station'
      - target_col (e.g. 'total_flow')
    """
    lazy = pl.scan_parquet([str(p) for p in parquet_paths])

    stats = (
        lazy.group_by("station")
        .agg(
            pl.count().alias("n_rows"),
            pl.col(target_col).is_null().sum().alias("n_missing"),
            pl.col(target_col).mean().alias("mean_flow"),
            pl.col(target_col).std().alias("std_flow"),
        )
        .with_columns((1 - pl.col("n_missing") / pl.col("n_rows")).alias("coverage"))
        .collect()
    )

    return stats


def join_graph_info(stats: pl.DataFrame, graph: Dict[str, Any]) -> pl.DataFrame:
    """
    Join stats with graph vertices & degree.
    """
    vertices: pl.DataFrame = graph["vertices"]
    node_order: List[str] = graph["node_order"]
    adj: sparse.spmatrix = graph["adjacency"]

    # Ensure join key matches
    stats = stats.rename({"station": "station_id"})

    # Only keep stations that exist in graph vertices
    stats = stats.join(vertices.select(["station_id"]), on="station_id", how="inner")

    # Degree per node (from adjacency)
    degrees = np.array(adj.getnnz(axis=0)).astype(float)
    degree_df = pl.DataFrame({"station_id": node_order, "degree": degrees})

    stats = stats.join(degree_df, on="station_id", how="left").fill_null(0.0)

    return stats


def filter_good_sensors(
    stats_with_graph: pl.DataFrame,
    coverage_min: float,
    std_min: float,
) -> pl.DataFrame:
    """
    Filter out sensors with low coverage or low variance.
    """
    good = stats_with_graph.filter(pl.col("coverage") >= coverage_min)
    good = good.filter(pl.col("std_flow") >= std_min)
    return good


def compute_importance_score(stats: pl.DataFrame) -> np.ndarray:
    """
    Simple importance score (optional, for inspection only).
    """
    cov = stats["coverage"].to_numpy()
    std = stats["std_flow"].to_numpy()
    deg = stats["degree"].to_numpy()

    score = zscore(cov) + zscore(std) + 0.5 * zscore(deg)
    return score


# ==========================================================
# STEP 2: BUILD DOWNSAMPLED GRAPH (JUST DROP BAD SENSORS)
# ==========================================================
def build_downsampled_graph(
    original_graph_dir: Path,
    selected_station_ids: List[str],
    out_dir: Path,
):
    """
    Create a new graph folder containing only the selected stations.
    Simple subgraph: no connectivity enforcement, no bypass edges.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = load_graph(original_graph_dir)
    adj = graph["adjacency"]
    edge_index = graph["edge_index"]
    edge_weight = graph["edge_weight"]
    vertices = graph["vertices"]
    node_order = graph["node_order"]
    X = graph["node_features"]  # can be None

    # Map station_id -> old index
    station_to_old_idx = {sid: i for i, sid in enumerate(node_order)}

    # Selected indices in original ordering (preserve original ordering)
    selected_idx = sorted(station_to_old_idx[s] for s in selected_station_ids)
    old_to_new = {old: new for new, old in enumerate(selected_idx)}

    # New station order
    new_station_order = [node_order[i] for i in selected_idx]

    # New vertices (filter + reorder)
    new_vertices = vertices.filter(pl.col("station_id").is_in(new_station_order))
    new_vertices = (
        new_vertices.join(
            pl.DataFrame({"station_id": new_station_order}).with_row_index("tmp_idx"),
            on="station_id",
            how="inner",
        )
        .sort("tmp_idx")
        .drop("tmp_idx")
    )

    # Subset adjacency
    adj_sub = adj[selected_idx][:, selected_idx]

    # Subset node features if present (assume shape (N, d) aligned with node_order)
    if X is not None:
        X_sub = X[selected_idx]
    else:
        X_sub = None

    # Filter edges & remap indices
    ei = edge_index  # shape (2, E)
    src_old = ei[0]
    dst_old = ei[1]

    mask = np.isin(src_old, selected_idx) & np.isin(dst_old, selected_idx)
    src_old = src_old[mask]
    dst_old = dst_old[mask]
    ew_sub = edge_weight[mask]

    src_new = np.array([old_to_new[i] for i in src_old], dtype=np.int64)
    dst_new = np.array([old_to_new[i] for i in dst_old], dtype=np.int64)
    edge_index_sub = np.stack([src_new, dst_new], axis=0)

    # Save new graph files
    sparse.save_npz(out_dir / "adjacency_binary.npz", adj_sub)
    np.save(out_dir / "edge_index.npy", edge_index_sub)
    np.save(out_dir / "edge_weight.npy", ew_sub)
    new_vertices.write_csv(out_dir / "vertices.csv")

    if X_sub is not None:
        np.save(out_dir / "X.npy", X_sub)

    # Save mapping for reference
    mapping = {
        "node_order": new_station_order,
        "old_index_to_new_index": old_to_new,
    }
    (out_dir / "mapping.json").write_text(json.dumps(mapping, indent=2))

    print(f"✅ Cleaned graph saved to {out_dir}")
    print(f"   Num nodes: {len(new_station_order)} (from {len(node_order)})")
    print(f"   Num edges: {edge_index_sub.shape[1]} (from {edge_index.shape[1]})")


# ==========================================================
# MAIN CLI – JUST CLEAN BAD SENSORS
# ==========================================================
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Remove bad sensors (low coverage / low std) from the graph. "
            "No connectivity constraints."
        )
    )
    parser.add_argument("--graph-dir", required=True, type=str)
    parser.add_argument("--out-graph-dir", required=True, type=str)
    parser.add_argument(
        "--parquet",
        nargs="+",
        required=True,
        help="Paths to raw parquet files used for stats (e.g., train set).",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="total_flow",
        help="Target column name (default: total_flow).",
    )
    parser.add_argument(
        "--coverage-min",
        type=float,
        default=0.9,
        help="Minimum coverage to keep a sensor (0-1).",
    )
    parser.add_argument(
        "--std-min",
        type=float,
        default=0.01,
        help="Minimum std(target_col) to keep a sensor.",
    )

    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    out_dir = Path(args.out_graph_dir)
    parquet_paths = [Path(p) for p in args.parquet]

    print("📊 Computing per-sensor statistics...")
    stats = compute_sensor_stats(parquet_paths, target_col=args.target_col)

    print("🔗 Joining graph info (vertices + degree)...")
    graph = load_graph(graph_dir)
    stats_with_graph = join_graph_info(stats, graph)

    print(
        f"🧹 Filtering sensors with coverage >= {args.coverage_min} "
        f"and std >= {args.std_min}..."
    )
    good_stats = filter_good_sensors(
        stats_with_graph,
        coverage_min=args.coverage_min,
        std_min=args.std_min,
    )

    if good_stats.height == 0:
        raise RuntimeError(
            "All sensors were filtered out by coverage/std filters. "
            "Try lowering coverage-min or std-min."
        )

    good_station_ids = good_stats["station_id"].to_list()
    print(f"   -> {len(good_station_ids)} good sensors after quality filtering.")

    # Sensors that had stats but were considered bad
    bad_with_stats = stats_with_graph.filter(
        ~pl.col("station_id").is_in(good_station_ids)
    )

    # Sensors that are in the graph but had no stats at all
    node_order = graph["node_order"]
    stations_with_stats = set(stats_with_graph["station_id"].to_list())
    sensors_without_stats = sorted(set(node_order) - stations_with_stats)

    print(f"   -> {bad_with_stats.height} sensors with poor stats will be removed.")
    print(f"   -> {len(sensors_without_stats)} sensors with no stats will be removed.")

    # Optional: importance scores for inspection
    print(
        "⭐ Computing importance scores for all sensors with stats (for inspection)..."
    )
    score = compute_importance_score(stats_with_graph)
    stats_with_graph = stats_with_graph.with_columns(pl.Series("score", score))

    print("🧩 Building cleaned graph directory (good sensors only)...")
    # Keep only good sensors that are also in node_order, preserving original order
    selected_station_ids = [sid for sid in node_order if sid in good_station_ids]
    build_downsampled_graph(
        original_graph_dir=graph_dir,
        selected_station_ids=selected_station_ids,
        out_dir=out_dir,
    )

    # Save stats for inspection
    stats_with_graph.write_csv(out_dir / "all_sensor_stats.csv")
    good_stats.write_csv(out_dir / "good_sensor_stats.csv")
    bad_with_stats.write_csv(out_dir / "removed_bad_sensor_stats.csv")

    if sensors_without_stats:
        pl.DataFrame({"station_id": sensors_without_stats}).write_csv(
            out_dir / "removed_no_stats_sensors.csv"
        )

    print(
        "📄 Wrote all_sensor_stats.csv, good_sensor_stats.csv, "
        "removed_bad_sensor_stats.csv, and (if applicable) "
        "removed_no_stats_sensors.csv"
    )


if __name__ == "__main__":
    main()
