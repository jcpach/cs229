"""
Poisson Regression Baseline using sklearn.
Simple, correct, no manual normalization nonsense.
"""

import numpy as np
from pathlib import Path
import pickle
from dataclasses import dataclass
from tqdm import tqdm
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler


@dataclass
class Config:
    data_dir: Path = Path("../dataset/tensors")
    input_steps: int = 12
    output_steps: int = 12
    batch_size: int = 512
    max_train_samples: int = 20_000_000  # 20M samples (~6% of data)
    min_output_validity: float = 0.3
    alpha: float = 1e-4  # L2 regularization
    random_state: int = 42


FEAT = {
    "total_flow": 0,
    "avg_occupancy": 1,
    "avg_speed": 2,
    "temperature_2m": 3,
    "precipitation": 4,
    "wind_speed_10m": 5,
    "holiday": 6,
    "workday": 7,
    "dow_sin": 8,
    "dow_cos": 9,
    "hour_sin": 10,
    "hour_cos": 11,
    "month_sin": 12,
    "month_cos": 13,
}


class MmapDataset:
    """Memory-mapped dataset. Tensors contain RAW values."""

    def __init__(
        self,
        data_dir: Path,
        norm_stats: dict = None,
        input_steps: int = 12,
        output_steps: int = 12,
        min_validity: float = 0.3,
    ):
        self.data_dir = Path(data_dir)
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.window_size = input_steps + output_steps
        self.min_validity = min_validity

        self.X, self.y, self.mask = self._load_mmap()
        self.T, self.S, self.F = self.X.shape
        self.max_start = self.T - self.window_size
        self.valid_indices = self._get_valid_indices()
        print(f"  Shape: ({self.T:,}, {self.S:,}, {self.F})")
        print(f"  Valid windows: {len(self.valid_indices):,}")

    def _load_mmap(self):
        cache_dir = self.data_dir / ".cache"
        cache_files = {
            "X": cache_dir / "X.npy",
            "y": cache_dir / "y.npy",
            "mask": cache_dir / "mask.npy",
        }

        if all(f.exists() for f in cache_files.values()):
            print(f"  Loading mmap cache")
            return (
                np.load(cache_files["X"], mmap_mode="r"),
                np.load(cache_files["y"], mmap_mode="r"),
                np.load(cache_files["mask"], mmap_mode="r"),
            )

        print(f"  Decompressing to cache...")
        cache_dir.mkdir(exist_ok=True)
        tensors = np.load(self.data_dir / "tensors.npz")
        for key, path in cache_files.items():
            np.save(path, tensors[key])

        return (
            np.load(cache_files["X"], mmap_mode="r"),
            np.load(cache_files["y"], mmap_mode="r"),
            np.load(cache_files["mask"], mmap_mode="r"),
        )

    def _get_valid_indices(self) -> np.ndarray:
        cache = self.data_dir / ".cache" / f"valid_idx_{self.min_validity}.npy"
        if cache.exists():
            return np.load(cache)

        print("  Computing valid indices...")
        valid = []
        for t in tqdm(range(self.max_start + 1), desc="  Scanning"):
            out_mask = self.mask[t + self.input_steps : t + self.window_size]
            if out_mask.mean() >= self.min_validity:
                valid.append(t)

        indices = np.array(valid, dtype=np.int32)
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, indices)
        return indices

    def __len__(self):
        return len(self.valid_indices)

    @property
    def n_sensors(self):
        return self.S

    def get_window(self, idx: int):
        t = self.valid_indices[idx]
        t_mid = t + self.input_steps
        t_end = t + self.window_size

        return (
            np.array(self.X[t:t_mid]),
            np.array(self.y[t_mid:t_end]),
            np.array(self.mask[t_mid:t_end]),
        )

    def iter_batches(self, batch_size: int, shuffle: bool = True):
        indices = np.arange(len(self))
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            X_batch, y_batch, m_batch = [], [], []

            for idx in batch_idx:
                X_in, y_out, mask_out = self.get_window(idx)
                X_batch.append(X_in)
                y_batch.append(y_out)
                m_batch.append(mask_out)

            yield np.stack(X_batch), np.stack(y_batch), np.stack(m_batch)


class TrafficPoissonModel:
    """
    Sklearn PoissonRegressor baseline.
    One model per horizon, StandardScaler for features.
    Assumes tensors contain RAW (non-normalized) values.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.models = {}  # horizon -> PoissonRegressor
        self.scaler = StandardScaler()

    def _extract_features(self, X_in: np.ndarray) -> np.ndarray:
        """(B, 12, S, F) → (B*S, n_features). Raw values."""
        B, T, S, F = X_in.shape
        X = X_in.transpose(0, 2, 1, 3).reshape(B * S, T, F)

        feats = []
        feats.append(X[:, -1, :])  # Last timestep
        for i in [0, 1, 2]:  # flow, occ, speed stats
            feats.append(X[:, :, i].mean(axis=1, keepdims=True))
            feats.append(X[:, :, i].std(axis=1, keepdims=True))
        feats.append((X[:, -1, 0] - X[:, 0, 0]).reshape(-1, 1))  # trend
        feats.append(X[:, :, 0].min(axis=1, keepdims=True))
        feats.append(X[:, :, 0].max(axis=1, keepdims=True))

        out = np.hstack(feats).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _collect_data(self, ds: MmapDataset, max_samples: int = None):
        """Collect features and targets into arrays (vectorized)."""
        total = len(ds) * ds.n_sensors

        if max_samples and total > max_samples:
            n_windows = max_samples // ds.n_sensors
            indices = np.random.choice(len(ds), n_windows, replace=False)
            print(
                f"  Sampling {n_windows:,} windows ({n_windows * ds.n_sensors:,} samples)"
            )
        else:
            indices = np.arange(len(ds))
            print(f"  Using all {len(ds):,} windows ({total:,} samples)")

        # Load all windows first
        print("  Loading windows into memory...")
        X_windows, y_all, m_all = [], [], []
        for idx in tqdm(indices, desc="  Loading"):
            X_in, y_out, mask_out = ds.get_window(idx)
            X_windows.append(X_in)
            y_all.append(y_out[:, :, 0])  # (12, S)
            m_all.append(mask_out[:, :, 0])

        X_windows = np.stack(X_windows)  # (n_windows, 12, S, F)
        y_all = np.stack(y_all)  # (n_windows, 12, S)
        m_all = np.stack(m_all)

        # Extract features in one vectorized call
        print("  Extracting features (vectorized)...")
        X_all = self._extract_features(X_windows)

        return X_all, y_all, m_all

    def fit(self, train_dir: Path, val_dir: Path = None):
        """Fit sklearn PoissonRegressor."""
        print("=" * 60)
        print("LOADING TRAINING DATA")
        print("=" * 60)
        train_ds = MmapDataset(
            train_dir,
            {},  # No norm_stats needed
            self.cfg.input_steps,
            self.cfg.output_steps,
            self.cfg.min_output_validity,
        )

        print("\nCollecting training data...")
        X_train, y_train, m_train = self._collect_data(
            train_ds, self.cfg.max_train_samples
        )

        # Fit scaler
        print("Fitting scaler...")
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)

        print(f"\n{'=' * 60}")
        print(f"TRAINING POISSON REGRESSION ({self.cfg.output_steps} models)")
        print("=" * 60)

        n_windows, n_horizons, n_sensors = y_train.shape

        for h in range(1, self.cfg.output_steps + 1):
            print(f"\nHorizon {h}/{self.cfg.output_steps}")

            # Flatten: (n_windows, S) → (n_windows * S,)
            y_h = y_train[:, h - 1, :].reshape(-1)
            m_h = m_train[:, h - 1, :].reshape(-1).astype(bool)

            X_valid = X_train_scaled[m_h]
            # Clip to positive for Poisson after masking (more efficient)
            y_valid = np.clip(y_h[m_h], 1e-3, None)

            print(f"  Samples: {X_valid.shape[0]:,}")
            print(
                f"  Target range: [{y_valid.min():.1f}, {y_valid.max():.1f}], mean={y_valid.mean():.1f}"
            )

            model = PoissonRegressor(alpha=self.cfg.alpha, max_iter=200, tol=1e-3, verbose=1)
            model.fit(X_valid, y_valid)
            self.models[h] = model

            # Quick score
            preds = model.predict(X_valid)
            mae = np.abs(y_valid - preds).mean()
            print(f"  Train MAE: {mae:.2f}")

        del X_train, X_train_scaled, y_train, m_train

        if val_dir and val_dir.exists():
            print(f"\n{'=' * 60}")
            print("VALIDATION")
            print("=" * 60)
            self.evaluate(val_dir, "Val")

    def evaluate(self, data_dir: Path, name: str = "Test") -> dict:
        """Evaluate on dataset."""
        ds = MmapDataset(
            data_dir,
            {},  # No norm_stats needed
            self.cfg.input_steps,
            self.cfg.output_steps,
            self.cfg.min_output_validity,
        )

        all_preds = {h: [] for h in range(1, self.cfg.output_steps + 1)}
        all_true = {h: [] for h in range(1, self.cfg.output_steps + 1)}

        n_batches = (len(ds) + self.cfg.batch_size - 1) // self.cfg.batch_size
        pbar = tqdm(
            ds.iter_batches(self.cfg.batch_size, shuffle=False),
            total=n_batches,
            desc=f"Evaluating {name}",
        )

        for X_b, y_b, m_b in pbar:
            X_feat = self._extract_features(X_b)
            X_scaled = self.scaler.transform(X_feat)

            B, T, S, _ = y_b.shape

            for h in range(1, self.cfg.output_steps + 1):
                y_h = y_b[:, h - 1, :, 0].reshape(-1)  # Raw values
                m_h = m_b[:, h - 1, :, 0].reshape(-1).astype(bool)

                # Predict (raw scale)
                preds = self.models[h].predict(X_scaled)
                preds = np.clip(preds, 0, None)

                all_preds[h].append(preds[m_h])
                all_true[h].append(y_h[m_h])

        # Metrics
        print(f"\n{name} Metrics:")
        print("-" * 55)
        print(f"{'Horizon':<10} {'MAE':<12} {'RMSE':<12} {'MAPE':<12}")
        print("-" * 55)

        metrics = {}
        all_mae, all_rmse, all_mape = [], [], []

        for h in range(1, self.cfg.output_steps + 1):
            y_true = np.concatenate(all_true[h])
            y_pred = np.concatenate(all_preds[h])

            mae = np.abs(y_true - y_pred).mean()
            rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
            mask = y_true > 1
            mape = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]).mean() * 100

            metrics[h] = {"mae": mae, "rmse": rmse, "mape": mape}
            all_mae.append(mae)
            all_rmse.append(rmse)
            all_mape.append(mape)

            print(f"h={h:<8} {mae:<12.2f} {rmse:<12.2f} {mape:<11.2f}%")

        print("-" * 55)
        print(
            f"{'Average':<10} {np.mean(all_mae):<12.2f} {np.mean(all_rmse):<12.2f} {np.mean(all_mape):<11.2f}%"
        )

        return metrics

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(
                {"models": self.models, "scaler": self.scaler, "cfg": self.cfg}, f
            )
        print(f"Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "TrafficPoissonModel":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["cfg"])
        m.models = d["models"]
        m.scaler = d["scaler"]
        return m


if __name__ == "__main__":
    cfg = Config(
        data_dir=Path("../dataset/tensors"), max_train_samples=20_000_000, alpha=1e-4
    )

    model = TrafficPoissonModel(cfg)

    model.fit(train_dir=cfg.data_dir / "train", val_dir=cfg.data_dir / "dev")

    model.save("poisson_model.pkl")

    print(f"\n{'=' * 60}")
    print("TEST EVALUATION")
    print("=" * 60)
    model.evaluate(cfg.data_dir / "test", "Test")
