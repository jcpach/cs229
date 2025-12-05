"""
XGBoost Baseline for Traffic Flow Prediction
In-memory training with optional sampling.
Assumes tensors contain RAW (non-normalized) values.
"""

import numpy as np
from pathlib import Path
import pickle
from dataclasses import dataclass
from tqdm import tqdm
import xgboost as xgb


@dataclass
class Config:
    data_dir: Path = Path("../dataset/tensors")
    input_steps: int = 12
    output_steps: int = 12
    min_output_validity: float = 0.3
    batch_size: int = 512
    max_train_samples: int = 20_000_000  # 20M samples (~6% of data)
    # Train all 12 horizons (5, 10, 15, ..., 60 min)
    # Or use (1, 3, 6, 12) for faster training (4 key horizons)
    horizons: tuple = tuple(range(1, 13))  # All 12 horizons
    # XGBoost params - OPTIMIZED FOR SPEED
    n_estimators: int = 100  # Reduced from 200 (2x faster)
    max_depth: int = 6        # Reduced from 8 (faster + less overfitting)
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    n_jobs: int = 0           # Use all CPU cores (0 = all in XGBoost)
    use_gpu: bool = False     # Set True if you have CUDA GPU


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
        """Get raw window values."""
        t = self.valid_indices[idx]
        t_mid = t + self.input_steps
        t_end = t + self.window_size

        return (
            np.array(self.X[t:t_mid]),  # (12, S, F)
            np.array(self.y[t_mid:t_end, :, 0]),  # (12, S)
            np.array(self.mask[t_mid:t_end, :, 0]),  # (12, S)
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


def collect_training_data(ds: MmapDataset, max_samples: int = None):
    """
    Collect and prepare training data in memory.
    Returns features (N, 23) and targets per horizon {h: (N,)}.
    """
    total_samples = len(ds) * ds.n_sensors

    if max_samples and total_samples > max_samples:
        n_windows = max_samples // ds.n_sensors
        indices = np.random.choice(len(ds), n_windows, replace=False)
        print(f"  Sampling {n_windows:,} windows ({n_windows * ds.n_sensors:,} samples)")
    else:
        indices = np.arange(len(ds))
        print(f"  Using all {len(ds):,} windows ({total_samples:,} samples)")

    print("  Loading data into memory...")
    X_all, y_all, m_all = [], [], []

    for idx in tqdm(indices, desc="  Collecting"):
        X_in, y_out, mask_out = ds.get_window(idx)
        X_all.append(X_in)
        y_all.append(y_out)
        m_all.append(mask_out)

    X_all = np.stack(X_all)  # (N_windows, 12, S, F)
    y_all = np.stack(y_all)  # (N_windows, 12, S)
    m_all = np.stack(m_all)  # (N_windows, 12, S)

    print("  Extracting features...")
    # Extract features: (N_windows, 12, S, F) → (N_windows * S, 23)
    B, T, S, F = X_all.shape
    X = X_all.transpose(0, 2, 1, 3).reshape(B * S, T, F)

    feats = []
    feats.append(X[:, -1, :])  # Last timestep (14 features)
    for i in [FEAT["total_flow"], FEAT["avg_occupancy"], FEAT["avg_speed"]]:
        feats.append(X[:, :, i].mean(axis=1, keepdims=True))
        feats.append(X[:, :, i].std(axis=1, keepdims=True))
    feats.append((X[:, -1, 0] - X[:, 0, 0]).reshape(-1, 1))  # trend
    feats.append(X[:, :, 0].min(axis=1, keepdims=True))  # min
    feats.append(X[:, :, 0].max(axis=1, keepdims=True))  # max

    X_feat = np.hstack(feats).astype(np.float32)
    X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)

    # Prepare targets per horizon
    targets = {}
    masks = {}
    for h in range(1, 13):
        targets[h] = y_all[:, h - 1, :].reshape(-1)  # (N_windows * S,)
        masks[h] = m_all[:, h - 1, :].reshape(-1).astype(bool)

    print(f"  Features shape: {X_feat.shape}")
    return X_feat, targets, masks


class TrafficXGBoost:
    """XGBoost with in-memory training and optional sampling."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.models = {}
        self._n_features = 23

    def _extract_features(self, X_in: np.ndarray) -> np.ndarray:
        """For inference: X_in: (B, 12, S, F) → (B*S, 23)."""
        B, T, S, F = X_in.shape
        X = X_in.transpose(0, 2, 1, 3).reshape(B * S, T, F)

        feats = []
        feats.append(X[:, -1, :])
        for i in [FEAT["total_flow"], FEAT["avg_occupancy"], FEAT["avg_speed"]]:
            feats.append(X[:, :, i].mean(axis=1, keepdims=True))
            feats.append(X[:, :, i].std(axis=1, keepdims=True))
        feats.append((X[:, -1, 0] - X[:, 0, 0]).reshape(-1, 1))
        feats.append(X[:, :, 0].min(axis=1, keepdims=True))
        feats.append(X[:, :, 0].max(axis=1, keepdims=True))

        out = np.hstack(feats).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _extract_targets(self, y_out: np.ndarray, mask: np.ndarray, horizon: int):
        """Extract raw target for specific horizon."""
        B, T, S = y_out.shape
        y_h = y_out[:, horizon - 1, :].reshape(-1)
        m_h = mask[:, horizon - 1, :].reshape(-1).astype(bool)
        return y_h, m_h

    def fit(self, train_dir: Path, val_dir: Path = None):
        """Fit XGBoost using in-memory data (much faster than streaming)."""
        print("=" * 60)
        print("LOADING TRAINING DATA")
        print("=" * 60)
        train_ds = MmapDataset(
            train_dir,
            self.cfg.input_steps,
            self.cfg.output_steps,
            self.cfg.min_output_validity,
        )

        # Collect all data into memory once
        X_feat, targets, masks = collect_training_data(train_ds, self.cfg.max_train_samples)

        print(f"\n{'=' * 60}")
        print(f"TRAINING XGBOOST (IN-MEMORY)")
        print("=" * 60)

        params = {
            "max_depth": self.cfg.max_depth,
            "learning_rate": self.cfg.learning_rate,
            "subsample": self.cfg.subsample,
            "colsample_bytree": self.cfg.colsample_bytree,
            "tree_method": "gpu_hist" if self.cfg.use_gpu else "hist",
            "device": "cuda" if self.cfg.use_gpu else "cpu",
            "nthread": self.cfg.n_jobs,  # Use all CPU cores
            "objective": "reg:squarederror",
            "seed": self.cfg.random_state,
        }

        import os
        n_threads = os.cpu_count() if self.cfg.n_jobs == 0 else self.cfg.n_jobs

        horizon_minutes = [h*5 for h in self.cfg.horizons]
        print(f"Training {len(self.cfg.horizons)} horizons: {horizon_minutes} minutes")
        print(f"Using: {'GPU' if self.cfg.use_gpu else 'CPU'} with {n_threads} threads")
        print(f"Trees per horizon: {self.cfg.n_estimators}, Max depth: {self.cfg.max_depth}")

        for h in self.cfg.horizons:
            print(f"\n[{h}/{len(self.cfg.horizons)}] Horizon {h} ({h*5} min)")

            # Filter to valid samples for this horizon
            mask_h = masks[h]
            X_h = X_feat[mask_h]
            y_h = targets[h][mask_h]

            print(f"  Samples: {X_h.shape[0]:,}")
            print(f"  Target range: [{y_h.min():.1f}, {y_h.max():.1f}], mean={y_h.mean():.1f}")

            # Create DMatrix from numpy arrays (fast!)
            dtrain = xgb.DMatrix(X_h, label=y_h)

            print(f"  Training {self.cfg.n_estimators} trees...")
            booster = xgb.train(
                params, dtrain, num_boost_round=self.cfg.n_estimators, verbose_eval=50
            )

            self.models[h] = booster

            # Quick train MAE
            preds = booster.predict(dtrain)
            mae = np.abs(y_h - preds).mean()
            print(f"  Train MAE: {mae:.2f}")

        # Free memory
        del X_feat, targets, masks

        print("\nTraining complete!")

        if val_dir and val_dir.exists():
            print(f"\n{'=' * 60}")
            print("VALIDATION")
            print("=" * 60)
            self.evaluate(val_dir, "Val")

    def evaluate(self, data_dir: Path, name: str = "Test") -> dict:
        """Evaluate streaming through data."""
        ds = MmapDataset(
            data_dir,
            self.cfg.input_steps,
            self.cfg.output_steps,
            self.cfg.min_output_validity,
        )

        all_preds = {h: [] for h in self.cfg.horizons}
        all_true = {h: [] for h in self.cfg.horizons}

        n_batches = (len(ds) + self.cfg.batch_size - 1) // self.cfg.batch_size
        pbar = tqdm(
            ds.iter_batches(self.cfg.batch_size, shuffle=False),
            total=n_batches,
            desc=f"Evaluating {name}",
        )

        for X_b, y_b, m_b in pbar:
            X_feat = self._extract_features(X_b)
            dmat = xgb.DMatrix(X_feat)

            for h in self.cfg.horizons:
                y_h, mask_h = self._extract_targets(y_b, m_b, h)
                preds = self.models[h].predict(dmat)
                preds = np.clip(preds, 0, None)

                all_preds[h].append(preds[mask_h])
                all_true[h].append(y_h[mask_h])

        # Metrics
        print(f"\n{name} Metrics:")
        print("-" * 55)
        print(f"{'Horizon':<10} {'MAE':<12} {'RMSE':<12} {'MAPE':<12}")
        print("-" * 55)

        metrics = {}
        all_mae, all_rmse, all_mape = [], [], []

        for h in self.cfg.horizons:
            y_true = np.concatenate(all_true[h])
            y_pred = np.concatenate(all_preds[h])

            mae = np.abs(y_true - y_pred).mean()
            rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
            valid = y_true > 1
            mape = np.abs((y_true[valid] - y_pred[valid]) / y_true[valid]).mean() * 100

            metrics[h] = {"mae": mae, "rmse": rmse, "mape": mape}
            all_mae.append(mae)
            all_rmse.append(rmse)
            all_mape.append(mape)

            print(f"{h*5}min ({h}): {mae:<10.2f} {rmse:<12.2f} {mape:<11.2f}%")

        print("-" * 55)
        print(
            f"{'Average':<10} {np.mean(all_mae):<12.2f} {np.mean(all_rmse):<12.2f} {np.mean(all_mape):<11.2f}%"
        )

        return metrics

    def save(self, path: str):
        if not self.models:
            print("ERROR: No models to save! Training may have failed.")
            return

        base = Path(path).stem
        model_dir = Path(path).parent / f"{base}_models"
        model_dir.mkdir(exist_ok=True)

        print(f"Saving {len(self.models)} horizon models to {model_dir}")
        for h, booster in self.models.items():
            booster.save_model(model_dir / f"h{h}.json")

        with open(path, "wb") as f:
            pickle.dump({"model_dir": str(model_dir), "cfg": self.cfg}, f)
        print(f"Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "TrafficXGBoost":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["cfg"])

        model_dir = Path(d["model_dir"])
        for h in m.cfg.horizons:
            booster = xgb.Booster()
            booster.load_model(model_dir / f"h{h}.json")
            m.models[h] = booster
        return m


if __name__ == "__main__":
    # Use optimized config (100 trees, depth 6, all 12 horizons)
    # For faster training with 4 horizons only, set: horizons=(1, 3, 6, 12)
    cfg = Config(
        data_dir=Path("../dataset/tensors"),
        # All defaults are already optimized for speed
    )

    model = TrafficXGBoost(cfg)

    model.fit(train_dir=cfg.data_dir / "train", val_dir=None)

    model.save("xgboost_model.pkl")
