import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json
from typing import TypedDict


class Window(TypedDict):
    """Data class for a single spatiotemporal window."""

    X: torch.Tensor  # Input features (T_in, S, F)
    y: torch.Tensor  # Target values (T_out, S, 1)
    mask_in: torch.Tensor  # Input validity mask (T_in, S, 1)
    mask_out: torch.Tensor  # Output validity mask (T_out, S, 1)
    t_start: int  # Starting timestep index


class SpatiotemporalDataset(Dataset[Window]):
    """
    PyTorch Dataset with on-the-fly sliding window creation.

    Supports two loading modes:
    - mmap=False: Load compressed tensors fully into RAM (~17 GB for train)
    - mmap=True: Decompress to .npy cache on first load, then memory-map
                 (slower first run, but uses minimal RAM after)
    """

    valid_indices: npt.NDArray[np.int32]

    def __init__(
        self,
        data_dir: Path,
        norm_stats: np.ndarray,
        input_steps: int = 12,
        output_steps: int = 12,
        min_output_validity: float = 0.3,
        mmap: bool = False,
    ):
        """
        Args:
            data_dir: Directory containing tensors.npz and metadata.json
            input_steps: Number of input timesteps (default: 12 = 1 hour)
            output_steps: Number of output timesteps (default: 12 = 1 hour)
            min_output_validity: Minimum fraction of valid targets in output window
            mmap: If True, use memory-mapped files (low RAM, slower random access)
        """
        self.data_dir = Path(data_dir)
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.window_size = input_steps + output_steps
        self.min_validity = min_output_validity
        self.use_mmap = mmap
        self.mean_stats = norm_stats["mean"]
        self.std_stats = norm_stats["std"]

        # Load tensors
        print(f"Loading {data_dir}...")
        self.X, self.y, self.mask = self._load_tensors()

        self.T, self.S, self.F = self.X.shape
        self.max_start = self.T - self.window_size

        # Load metadata
        with open(self.data_dir / "metadata.json") as f:
            self.meta = json.load(f)

        print(f"  Shape: ({self.T:,}, {self.S:,}, {self.F})")
        print(f"  Max windows: {self.max_start + 1:,}")

        self.valid_indices = self._compute_valid_indices()
        print(
            f"  Valid windows: {len(self.valid_indices):,} ({len(self.valid_indices) / (self.max_start + 1) * 100:.1f}%)"
        )

    def _load_tensors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load tensors, with optional mmap caching."""
        cache_dir = self.data_dir / ".cache"
        cache_files = {
            "X": cache_dir / "X.npy",
            "y": cache_dir / "y.npy",
            "mask": cache_dir / "mask.npy",
        }

        if self.use_mmap:
            # Check if cache exists
            if all(f.exists() for f in cache_files.values()):
                print("  Loading from mmap cache...")
                return (
                    np.load(cache_files["X"], mmap_mode="r"),
                    np.load(cache_files["y"], mmap_mode="r"),
                    np.load(cache_files["mask"], mmap_mode="r"),
                )

            # Decompress and cache
            print("  Decompressing to mmap cache (one-time)...")
            cache_dir.mkdir(exist_ok=True)
            tensors = np.load(self.data_dir / "tensors.npz", mmap_mode="r")

            for key, path in cache_files.items():
                np.save(path, tensors[key])

            # Reload as mmap
            return (
                np.load(cache_files["X"], mmap_mode="r"),
                np.load(cache_files["y"], mmap_mode="r"),
                np.load(cache_files["mask"], mmap_mode="r"),
            )

        # Load fully into RAM
        tensors = np.load(self.data_dir / "tensors.npz")
        mem_gb = (
            tensors["X"].nbytes + tensors["y"].nbytes + tensors["mask"].nbytes
        ) / 1e9
        print(f"  Loaded into RAM ({mem_gb:.1f} GB)")
        return (
            tensors["X"],
            tensors["y"],
            tensors["mask"],
        )

    def _compute_valid_indices(self) -> np.ndarray:
        """Find window starts where output has sufficient valid targets."""
        # Check for cached indices
        cache_path = self.data_dir / ".cache" / f"valid_indices_{self.min_validity}.npy"
        if cache_path.exists():
            return np.load(cache_path)

        print("  Computing valid window indices...")
        valid = []
        for t in range(self.max_start + 1):
            out_mask = self.mask[t + self.input_steps : t + self.window_size]
            if out_mask.mean() >= self.min_validity:
                valid.append(t)

        indices = np.array(valid, dtype=np.int32)

        # Cache for next time
        cache_path.parent.mkdir(exist_ok=True)
        np.save(cache_path, indices)

        return indices

    def __len__(self) -> int:
        if self.valid_indices is not None:
            return len(self.valid_indices)
        return self.max_start + 1

    def __getitem__(self, index: int) -> Window:
        # Map index to timestep
        t = self.valid_indices[index] if self.valid_indices is not None else index

        # Slice windows
        t_in_end = t + self.input_steps
        t_out_end = t + self.window_size

        # normalize y to be between 0 and 1
        y = self.y[t_in_end:t_out_end].copy()  # (12, S, 1)
        y = (y - self.mean_stats[0]) / (self.std_stats[0] + 1e-8)

        return {
            "X": torch.from_numpy(self.X[t:t_in_end].copy()),  # (12, S, F)
            "y": torch.from_numpy(y),  # (12, S, 1)
            "mask_in": torch.from_numpy(self.mask[t:t_in_end].copy()),  # (12, S, 1)
            "mask_out": torch.from_numpy(self.mask[t_in_end:t_out_end].copy()),
            "t_start": t,
        }  # (12, S, 1)

    @property
    def num_nodes(self) -> int:
        return self.S

    @property
    def num_features(self) -> int:
        return self.F

    @property
    def stations(self) -> list[str]:
        return self.meta["stations"]


def create_dataloaders(
    dir: Path,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    input_steps: int = 12,
    output_steps: int = 12,
    min_output_validity: float = 0.3,
    mmap: bool = False,
) -> dict[str, DataLoader]:
    """
    Create train/val/test DataLoaders.

    Args:
        mmap: If True, use memory-mapped files (low RAM usage).
              First run decompresses to cache, subsequent runs are fast.

    Returns:
        Dict with keys 'train', 'val', 'test' (if dirs provided)
    """

    norm_stats = np.load(dir / "train" / "norm_stats.npz")
    loaders = {}

    # Train
    train_ds = SpatiotemporalDataset(
        dir / "train",
        input_steps=input_steps,
        output_steps=output_steps,
        min_output_validity=min_output_validity,
        norm_stats=norm_stats,
        mmap=mmap,
    )
    loaders["train"] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    # dev
    if (dir / "dev").exists():
        dev_ds = SpatiotemporalDataset(
            dir / "dev",
            input_steps=input_steps,
            output_steps=output_steps,
            min_output_validity=min_output_validity,
            norm_stats=norm_stats,
            mmap=mmap,
        )
        loaders["dev"] = DataLoader(
            dev_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    # Test
    if (dir / "test").exists():
        test_ds = SpatiotemporalDataset(
            dir / "test",
            input_steps=input_steps,
            output_steps=output_steps,
            min_output_validity=min_output_validity,
            norm_stats=norm_stats,
            mmap=mmap,
        )
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    # Summary
    print(f"\nDataLoaders created (batch_size={batch_size}):")
    for name, loader in loaders.items():
        print(f"  {name}: {len(loader.dataset):,} windows, {len(loader):,} batches")

    return loaders


def load_graph(graph_dir: Path) -> dict:
    """Load graph adjacency matrix and edge data."""
    result = {}

    # Edge index (COO format)
    if (graph_dir / "edge_index.npy").exists():
        result["edge_index"] = torch.from_numpy(
            np.load(graph_dir / "edge_index.npy")
        ).long()

    # Edge weights
    if (graph_dir / "edge_weight.npy").exists():
        result["edge_weight"] = torch.from_numpy(
            np.load(graph_dir / "edge_weight.npy")
        ).float()

    # Sparse adjacency
    if (graph_dir / "adjacency.npz").exists():
        from scipy import sparse

        adj = sparse.load_npz(graph_dir / "adjacency.npz")
        result["adjacency"] = adj

    # Node mapping
    if (graph_dir / "mapping.json").exists():
        with open(graph_dir / "mapping.json") as f:
            result["mapping"] = json.load(f)

    return result


# =============================================================================
# Quick test
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="../../../../../dataset/tensors/train")
    parser.add_argument("--val-dir", default="../../../../../dataset/tensors/dev")
    parser.add_argument("--test-dir", default="../../../../../dataset/tensors/test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--mmap", action="store_true", help="Use memory-mapped files (low RAM)"
    )
    args = parser.parse_args()

    loaders = create_dataloaders(
        dir=Path(args.train_dir),
        batch_size=args.batch_size,
        num_workers=0,  # For testing
        mmap=args.mmap,
    )

    # Test a batch
    print("\nSample batch:")
    batch = next(iter(loaders["train"]))
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape} {v.dtype}")
        else:
            print(f"  {k}: {v}")

    # Check mask coverage
    print(f"\n  Output mask coverage: {batch['mask_out'].mean():.2%}")
