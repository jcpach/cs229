#!/usr/bin/env python3
"""
Build flat spatiotemporal tensors from Parquet data.

Outputs compressed .npz files for efficient storage.
Windows are created on-the-fly during training.

Usage:
    # 1. Build train (computes normalization stats)
    python build_dataset.py --parquet "data/train/*.parquet" --output data/tensors/train --graph-dir data/graph

    # 2. Build dev/test using train's normalization stats
    python build_dataset.py --parquet "data/dev/*.parquet" --output data/tensors/dev --graph-dir data/graph --norm-from data/tensors/train
    python build_dataset.py --parquet "data/test/*.parquet" --output data/tensors/test --graph-dir data/graph --norm-from data/tensors/train
"""

import polars as pl
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import json
import argparse

# =============================================================================
# Configuration
# =============================================================================

FEATURE_COLS = [
    "total_flow",
    "avg_occupancy",
    "avg_speed",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "holiday",
    "workday",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


@dataclass
class Config:
    input_steps: int = 12
    output_steps: int = 12
    feature_cols: list[str] = field(default_factory=lambda: FEATURE_COLS)
    target_col: str = "total_flow"
    station_col: str = "station"
    time_col: str = "timestamp"
    graph_dir: Optional[str] = None
    # Quality check ranges
    flow_range: tuple[float, float] = (0, 2000)
    speed_range: tuple[float, float] = (0, 100)
    occupancy_range: tuple[float, float] = (0, 1)
    stuck_threshold: int = 6


# =============================================================================
# Data Quality Stats
# =============================================================================


@dataclass
class DataStats:
    """Data quality statistics (informational, not used for masking)."""

    total_entries: int = 0
    target_valid: int = 0
    target_nan: int = 0
    nan_flow: int = 0
    nan_speed: int = 0
    nan_occupancy: int = 0
    oor_flow: int = 0
    oor_speed: int = 0
    oor_occupancy: int = 0
    stuck_sensors: int = 0
    stations_full: int = 0
    stations_partial: int = 0
    stations_dead: int = 0
    worst_stations: list = field(default_factory=list)

    def __str__(self) -> str:
        def pct(x):
            return (
                f"{x:,} ({x / self.total_entries * 100:.2f}%)"
                if self.total_entries
                else "0"
            )

        lines = [
            "=" * 60,
            "DATA QUALITY REPORT",
            "=" * 60,
            f"Total entries (T × S):    {self.total_entries:,}",
            "",
            "─── Target (determines mask) ───",
            f"  Valid:                  {pct(self.target_valid)}",
            f"  NaN:                    {pct(self.target_nan)}",
            "",
            "─── Input Features (model must handle) ───",
            f"  NaN flow:               {pct(self.nan_flow)}",
            f"  NaN speed:              {pct(self.nan_speed)}",
            f"  NaN occupancy:          {pct(self.nan_occupancy)}",
            f"  Out-of-range flow:      {pct(self.oor_flow)}",
            f"  Out-of-range speed:     {pct(self.oor_speed)}",
            f"  Out-of-range occupancy: {pct(self.oor_occupancy)}",
            f"  Stuck readings:         {pct(self.stuck_sensors)}",
            "",
            "─── Station Health ───",
            f"  Full coverage:          {self.stations_full:,}",
            f"  Partial coverage:       {self.stations_partial:,}",
            f"  Dead (no targets):      {self.stations_dead:,}",
        ]
        if self.worst_stations:
            lines += ["", "─── Worst 10 Stations ───"]
            for sid, pct_miss, cnt in self.worst_stations[:10]:
                lines.append(f"  {sid}: {pct_miss:.1f}% missing ({cnt:,})")
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "total_entries": self.total_entries,
            "target_valid": self.target_valid,
            "target_nan": self.target_nan,
            "mask_valid_pct": self.target_valid / self.total_entries * 100
            if self.total_entries
            else 0,
            "input_issues": {
                "nan_flow": self.nan_flow,
                "nan_speed": self.nan_speed,
                "nan_occupancy": self.nan_occupancy,
                "oor_flow": self.oor_flow,
                "oor_speed": self.oor_speed,
                "oor_occupancy": self.oor_occupancy,
                "stuck_sensors": self.stuck_sensors,
            },
            "stations": {
                "full": self.stations_full,
                "partial": self.stations_partial,
                "dead": self.stations_dead,
            },
            "worst_stations": [
                {"id": s, "missing_pct": p, "count": c}
                for s, p, c in self.worst_stations[:20]
            ],
        }


# =============================================================================
# Graph Loading
# =============================================================================


def load_graph_node_order(graph_dir: Path) -> list[str]:
    """Load station ordering from graph directory."""
    graph_dir = Path(graph_dir)

    # Try mapping.json first
    if (graph_dir / "mapping.json").exists():
        with open(graph_dir / "mapping.json") as f:
            order = json.load(f)["node_order"]
        print(f"  Graph node order: {len(order)} stations (from mapping.json)")
        return [str(s) for s in order]

    # Fall back to vertices.csv
    if (graph_dir / "vertices.csv").exists():
        vdf = pl.read_csv(graph_dir / "vertices.csv")
        for col in ["station_id", "ID", "id", "station"]:
            if col in vdf.columns:
                order = vdf[col].cast(pl.Utf8).to_list()
                print(f"  Graph node order: {len(order)} stations (from vertices.csv)")
                return order
        raise ValueError(f"No ID column in vertices.csv. Found: {vdf.columns}")

    raise FileNotFoundError(f"No mapping.json or vertices.csv in {graph_dir}")


# =============================================================================
# Builder
# =============================================================================


class DatasetBuilder:
    """Builds flat (T, S, F) tensors from Parquet data."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.timestamps = None
        self.stations = None
        self.norm_stats = None
        self.data_stats = None
        self.graph_order = (
            load_graph_node_order(Path(cfg.graph_dir)) if cfg.graph_dir else None
        )

    def build(self, parquet_path: str, output_dir: str, norm_from: str = None):
        """
        Main entry: parquet -> compressed tensors.

        Args:
            parquet_path: Input parquet file(s)
            output_dir: Output directory
            norm_from: If provided, load normalization stats from this directory
                       (use for dev/test to apply train statistics)
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Load
        print(f"Loading {parquet_path}...")
        df = pl.read_parquet(parquet_path)
        print(f"  {len(df):,} rows")

        # Build tensors
        X, y, mask = self._build_tensors(df)

        # Compute quality stats
        self.data_stats = self._compute_quality_stats(X, y, mask)
        print(self.data_stats)

        # Normalization: compute fresh or load from train
        if norm_from:
            print(f"  Loading normalization stats from {norm_from}")
            stats_file = Path(norm_from) / "norm_stats.npz"
            loaded = np.load(stats_file)
            self.norm_stats = {
                "mean": loaded["mean"],
                "std": loaded["std"],
                "min": loaded["min"],
                "max": loaded["max"],
            }
        else:
            print("  Computing normalization stats from this split")
            self.norm_stats = self._compute_norm_stats(X, mask)

        # Apply normalization
        X = (X - self.norm_stats["mean"]) / (self.norm_stats["std"] + 1e-8)

        # Fill NaNs with 0 (= normalized mean)
        X = np.nan_to_num(X, nan=0.0)
        y = np.nan_to_num(y, nan=0.0)

        # Save compressed
        self._save(out, X, y, mask, save_norm_stats=(norm_from is None))
        return out

    def _build_tensors(
        self, df: pl.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build (T, S, F) tensors via vectorized indexing."""
        cfg = self.cfg

        # Get timestamps
        self.timestamps = (
            df.select(pl.col(cfg.time_col).unique().sort()).to_series().to_list()
        )

        # Get stations (from graph or data)
        if self.graph_order:
            self.stations = self.graph_order
            df = df.filter(pl.col(cfg.station_col).cast(pl.Utf8).is_in(self.stations))
            data_stations = set(df[cfg.station_col].cast(pl.Utf8).unique().to_list())
            missing = set(self.stations) - data_stations
            if missing:
                print(f"  WARNING: {len(missing)} graph stations not in data")
        else:
            self.stations = (
                df.select(pl.col(cfg.station_col).cast(pl.Utf8).unique().sort())
                .to_series()
                .to_list()
            )
            print("  WARNING: No graph_dir, using alphabetical station order")

        T, S, F = len(self.timestamps), len(self.stations), len(cfg.feature_cols)
        print(f"  Tensor shape: ({T:,}, {S:,}, {F})")
        print(f"  Memory estimate: {(T * S * F * 4) / 1e9:.1f} GB")

        # Index mappings
        t_map = {t: i for i, t in enumerate(self.timestamps)}
        s_map = {s: i for i, s in enumerate(self.stations)}

        # Add indices to dataframe
        df = (
            df.with_columns(pl.col(cfg.station_col).cast(pl.Utf8))
            .with_columns(
                [
                    pl.col(cfg.time_col)
                    .replace_strict(t_map, default=None)
                    .alias("t_idx"),
                    pl.col(cfg.station_col)
                    .replace_strict(s_map, default=None)
                    .alias("s_idx"),
                ]
            )
            .filter(pl.col("t_idx").is_not_null() & pl.col("s_idx").is_not_null())
        )

        # Initialize with NaN
        X = np.full((T, S, F), np.nan, dtype=np.float32)
        y = np.full((T, S, 1), np.nan, dtype=np.float32)

        # Vectorized fill
        t_idx = df["t_idx"].to_numpy().astype(np.int32)
        s_idx = df["s_idx"].to_numpy().astype(np.int32)

        for f_i, col in enumerate(cfg.feature_cols):
            if col in df.columns:
                X[t_idx, s_idx, f_i] = df[col].to_numpy()
        y[t_idx, s_idx, 0] = df[cfg.target_col].to_numpy()

        # Mask: 1 where target valid
        mask = (~np.isnan(y)).astype(np.float32)

        return X, y, mask

    def _compute_quality_stats(
        self, X: np.ndarray, y: np.ndarray, mask: np.ndarray
    ) -> DataStats:
        """Compute data quality statistics."""
        cfg = self.cfg
        T, S, F = X.shape
        stats = DataStats(total_entries=T * S)

        # Target stats
        target_nan = np.isnan(y[:, :, 0])
        stats.target_nan = int(target_nan.sum())
        stats.target_valid = int(mask.sum())

        # Input NaN stats
        for feat, attr in [
            ("total_flow", "nan_flow"),
            ("avg_speed", "nan_speed"),
            ("avg_occupancy", "nan_occupancy"),
        ]:
            if feat in cfg.feature_cols:
                idx = cfg.feature_cols.index(feat)
                setattr(stats, attr, int(np.isnan(X[:, :, idx]).sum()))

        # Out-of-range stats
        for feat, (lo, hi), attr in [
            ("total_flow", cfg.flow_range, "oor_flow"),
            ("avg_speed", cfg.speed_range, "oor_speed"),
            ("avg_occupancy", cfg.occupancy_range, "oor_occupancy"),
        ]:
            if feat in cfg.feature_cols:
                idx = cfg.feature_cols.index(feat)
                v = X[:, :, idx]
                oor = ((v < lo) | (v > hi)) & ~np.isnan(v)
                setattr(stats, attr, int(oor.sum()))

        # Stuck sensor detection
        if "total_flow" in cfg.feature_cols:
            idx = cfg.feature_cols.index("total_flow")
            stats.stuck_sensors = int(
                self._detect_stuck(X[:, :, idx], cfg.stuck_threshold).sum()
            )

        # Station health
        validity = mask.mean(axis=0).flatten()
        stats.stations_full = int((validity == 1.0).sum())
        stats.stations_dead = int((validity == 0.0).sum())
        stats.stations_partial = S - stats.stations_full - stats.stations_dead

        # Worst stations
        missing_pct = (1 - validity) * 100
        worst_idx = np.argsort(missing_pct)[::-1][:20]
        missing_cnt = target_nan.sum(axis=0)
        stats.worst_stations = [
            (self.stations[i], float(missing_pct[i]), int(missing_cnt[i]))
            for i in worst_idx
            if missing_pct[i] > 0
        ]

        return stats

    def _detect_stuck(self, data: np.ndarray, threshold: int) -> np.ndarray:
        """Detect sensors reporting identical values for threshold+ timesteps."""
        T, S = data.shape
        stuck = np.zeros((T, S), dtype=bool)
        diff = np.diff(data, axis=0, prepend=np.nan)
        same = (diff == 0) & ~np.isnan(data)

        for s in range(S):
            cnt = 0
            for t in range(T):
                if same[t, s]:
                    cnt += 1
                    if cnt >= threshold:
                        stuck[t - threshold + 1 : t + 1, s] = True
                else:
                    cnt = 0
        return stuck

    def _compute_norm_stats(self, X: np.ndarray, mask: np.ndarray) -> dict:
        """Compute normalization stats on valid entries only."""
        mask_exp = np.broadcast_to(mask, X.shape)
        X_valid = np.where(mask_exp == 1, X, np.nan)
        return {
            "mean": np.nanmean(X_valid, axis=(0, 1)).astype(np.float32),
            "std": np.nanstd(X_valid, axis=(0, 1)).astype(np.float32),
            "min": np.nanmin(X_valid, axis=(0, 1)).astype(np.float32),
            "max": np.nanmax(X_valid, axis=(0, 1)).astype(np.float32),
        }

    def _save(
        self,
        out: Path,
        X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        save_norm_stats: bool = True,
    ):
        """Save compressed tensors and metadata."""
        print("Saving compressed tensors...")

        # Main tensors (compressed)
        np.savez_compressed(out / "tensors.npz", X=X, y=y, mask=mask)

        # Normalization stats (only for train, dev/test reuse train's)
        if save_norm_stats:
            np.savez(
                out / "norm_stats.npz",
                **self.norm_stats,
                feature_cols=self.cfg.feature_cols,
            )

        # Timestamps
        np.save(
            out / "timestamps.npy", np.array(self.timestamps, dtype="datetime64[us]")
        )

        # Metadata
        meta = {
            "shape": {"T": X.shape[0], "S": X.shape[1], "F": X.shape[2]},
            "stations": self.stations,
            "feature_cols": self.cfg.feature_cols,
            "target_col": self.cfg.target_col,
            "input_steps": self.cfg.input_steps,
            "output_steps": self.cfg.output_steps,
            "graph_aligned": self.graph_order is not None,
            "norm_stats_source": "self" if save_norm_stats else "external",
            "data_stats": self.data_stats.to_dict() if self.data_stats else None,
        }
        with open(out / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2, default=str)

        # Print sizes
        print("  File sizes:")
        total = 0
        for p in out.iterdir():
            if p.suffix in [".npz", ".npy", ".json"]:
                sz = p.stat().st_size / 1e6
                total += sz
                print(f"    {p.name}: {sz:.1f} MB")
        print(f"  Total: {total / 1e3:.2f} GB")
        print(
            f"  Compression ratio: {(X.nbytes + y.nbytes + mask.nbytes) / 1e9 / (total / 1e3):.1f}x"
        )


def verify_alignment(dataset_dir: str, graph_dir: str) -> bool:
    """Verify dataset station order matches graph."""
    with open(Path(dataset_dir) / "metadata.json") as f:
        ds_stations = json.load(f)["stations"]
    graph_stations = load_graph_node_order(Path(graph_dir))

    assert len(ds_stations) == len(graph_stations), (
        f"Count mismatch: {len(ds_stations)} vs {len(graph_stations)}"
    )
    mismatches = [
        (i, d, g)
        for i, (d, g) in enumerate(zip(ds_stations, graph_stations))
        if str(d) != str(g)
    ]
    assert not mismatches, f"Order mismatch at {len(mismatches)} positions"

    print(f"✓ Verified: {len(ds_stations)} stations aligned with graph")
    return True


# =============================================================================
# CLI
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Build flat spatiotemporal tensors from Parquet"
    )
    parser.add_argument("--parquet", required=True, help="Input parquet path/glob")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--graph-dir", required=True, help="Graph directory for node ordering"
    )
    parser.add_argument(
        "--norm-from", help="Load normalization stats from this dir (for dev/test)"
    )
    parser.add_argument("--input-steps", type=int, default=12)
    parser.add_argument("--output-steps", type=int, default=12)
    parser.add_argument(
        "--verify", action="store_true", help="Verify graph alignment after build"
    )
    args = parser.parse_args()

    cfg = Config(
        input_steps=args.input_steps,
        output_steps=args.output_steps,
        graph_dir=args.graph_dir,
    )

    builder = DatasetBuilder(cfg)
    builder.build(args.parquet, args.output, norm_from=args.norm_from)

    if args.verify:
        print()
        verify_alignment(args.output, args.graph_dir)


if __name__ == "__main__":
    main()
