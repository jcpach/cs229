"""
Poisson HMM Baseline for Traffic Flow Prediction
Global model across all sensors - same structure as Poisson regression baseline.
"""

import numpy as np
from pathlib import Path
import pickle
from dataclasses import dataclass
from tqdm import tqdm
from hmmlearn.hmm import PoissonHMM


@dataclass
class Config:
    data_dir: Path = Path("../dataset/tensors")
    n_states: int = 3          # 3 states: low/medium/high traffic
    input_steps: int = 12
    output_steps: int = 12
    n_iter: int = 10           # Fewer iterations for speed
    min_output_validity: float = 0.3
    batch_size: int = 512
    max_train_samples: int = 5_000_000  # 5M samples (faster training)
    random_state: int = 42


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
        """
        Get window: flow_in (12, S), flow_out (12, S), mask_out (12, S).
        Returns RAW flow values (already counts) for PoissonHMM.
        """
        t = self.valid_indices[idx]
        t_mid = t + self.input_steps
        t_end = t + self.window_size

        # Flow is feature 0 - already raw counts
        flow_in = np.array(self.X[t:t_mid, :, 0])
        flow_out = np.array(self.y[t_mid:t_end, :, 0])
        mask_out = np.array(self.mask[t_mid:t_end, :, 0])

        return flow_in, flow_out, mask_out

    def iter_batches(self, batch_size: int, shuffle: bool = True):
        """Yield batches of windows."""
        indices = np.arange(len(self))
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            flow_in, flow_out, mask_out = [], [], []

            for idx in batch_idx:
                fi, fo, mo = self.get_window(idx)
                flow_in.append(fi)
                flow_out.append(fo)
                mask_out.append(mo)

            yield np.stack(flow_in), np.stack(flow_out), np.stack(mask_out)


class TrafficPoissonHMM:
    """
    Global Poisson HMM: learns traffic regimes from flow sequences.
    Same structure as Poisson regression - processes (window, sensor) pairs.
    Assumes tensors contain RAW values.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model: PoissonHMM = None

    def _prepare_sequences(self, ds: MmapDataset, max_samples: int = None):
        """
        Extract flow sequences for HMM training (vectorized).
        Each sensor's 12-step input window = one sequence.
        Returns concatenated sequences + lengths for hmmlearn.
        """
        total_samples = len(ds) * ds.n_sensors
        if max_samples and total_samples > max_samples:
            # Sample windows
            n_windows = max_samples // ds.n_sensors
            window_indices = np.random.choice(len(ds), n_windows, replace=False)
        else:
            window_indices = np.arange(len(ds))

        print(
            f"  Extracting {len(window_indices):,} windows × {ds.n_sensors:,} sensors"
        )

        # Load all windows first
        print("  Loading windows into memory...")
        flow_all = []
        for idx in tqdm(window_indices, desc="  Loading"):
            flow_in, _, _ = ds.get_window(idx)  # (12, S)
            flow_all.append(flow_in)

        flow_all = np.stack(flow_all)  # (n_windows, 12, S)

        # Vectorized sequence preparation
        print("  Preparing sequences (vectorized)...")
        n_win, T, S = flow_all.shape

        # Reshape: (n_windows, 12, S) -> (n_windows * S, 12) -> flatten to (n_windows * S * 12, 1)
        X = flow_all.transpose(0, 2, 1).reshape(-1, T)  # (n_windows*S, 12)
        X = np.clip(X, 0, None).astype(np.int32)
        X = X.reshape(-1, 1)  # (n_windows * S * 12, 1)

        # All sequences have the same length
        n_sequences = n_win * S
        lengths = np.full(n_sequences, self.cfg.input_steps, dtype=np.int32)

        print(f"  Total sequences: {len(lengths):,}")
        print(f"  Total observations: {X.shape[0]:,}")

        return X, lengths

    def fit(self, train_dir: Path, val_dir: Path = None):
        """Fit global HMM on all sensor sequences."""
        print("=" * 60)
        print("LOADING TRAINING DATA")
        print("=" * 60)
        train_ds = MmapDataset(
            train_dir,
            None,
            self.cfg.input_steps,
            self.cfg.output_steps,
            self.cfg.min_output_validity,
        )

        print(f"\nPreparing training sequences...")
        X_train, lengths = self._prepare_sequences(train_ds, self.cfg.max_train_samples)

        print(f"\n{'=' * 60}")
        print(f"FITTING POISSON HMM ({self.cfg.n_states} states)")
        print("=" * 60)

        self.model = PoissonHMM(
            n_components=self.cfg.n_states,
            n_iter=self.cfg.n_iter,
            random_state=self.cfg.random_state,
            verbose=True,
        )

        self.model.fit(X_train, lengths)

        print(f"\nConverged: {self.model.monitor_.converged}")
        print(f"\nLearned traffic regimes (Poisson λ per state):")
        lambdas = self.model.lambdas_.flatten()
        order = np.argsort(lambdas)
        for rank, i in enumerate(order):
            print(
                f"  State {i}: λ = {lambdas[i]:>8.1f} (regime {rank}: {'low' if rank < 3 else 'med' if rank < 6 else 'high'})"
            )

        print(f"\nTransition matrix (rows=from, cols=to):")
        print(np.round(self.model.transmat_, 2))

        # Free memory
        del X_train, lengths

        if val_dir and val_dir.exists():
            print(f"\n{'=' * 60}")
            print("VALIDATION")
            print("=" * 60)
            self.evaluate(val_dir, "Val")

    def _predict_window(self, flow_in: np.ndarray) -> np.ndarray:
        """
        Predict next 12 steps for all sensors.
        flow_in: (12, S) → returns (12, S) predictions
        """
        S = flow_in.shape[1]
        predictions = np.zeros((self.cfg.output_steps, S))

        trans = self.model.transmat_
        lambdas = self.model.lambdas_.flatten()

        for s in range(S):
            seq = flow_in[:, s].reshape(-1, 1)
            seq = np.clip(seq, 0, None).astype(np.int32)

            # Get state distribution at end of sequence
            _, state_probs = self.model.score_samples(seq)
            state_dist = state_probs[-1]

            # Roll forward
            for h in range(self.cfg.output_steps):
                predictions[h, s] = np.dot(state_dist, lambdas)
                state_dist = state_dist @ trans

        return predictions

    def evaluate(self, data_dir: Path, name: str = "Test") -> dict:
        """Evaluate per horizon."""
        ds = MmapDataset(
            data_dir,
            None,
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

        for flow_in_b, flow_out_b, mask_out_b in pbar:
            B = flow_in_b.shape[0]

            for i in range(B):
                pred = self._predict_window(flow_in_b[i])  # (12, S)
                true = flow_out_b[i]  # (12, S)
                mask = mask_out_b[i]  # (12, S)

                for h in range(1, self.cfg.output_steps + 1):
                    valid = mask[h - 1].astype(bool)
                    all_preds[h].append(pred[h - 1, valid])
                    all_true[h].append(true[h - 1, valid])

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
            valid = y_true > 1
            mape = np.abs((y_true[valid] - y_pred[valid]) / y_true[valid]).mean() * 100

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
            pickle.dump({"model": self.model, "cfg": self.cfg}, f)
        print(f"Saved to {path}")

    @classmethod
    def load(cls, path: str) -> "TrafficPoissonHMM":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["cfg"])
        m.model = d["model"]
        return m


if __name__ == "__main__":
    # Use optimized config (5 states, 15 iters, 1M samples)
    # This is ~15x faster than original (8 states, 50 iters, 5M samples)
    cfg = Config(
        data_dir=Path("../dataset/tensors"),
        # All defaults are already optimized for speed
    )

    model = TrafficPoissonHMM(cfg)

    model.fit(train_dir=cfg.data_dir / "train", val_dir=cfg.data_dir / "dev")

    model.save("poisson_hmm_model.pkl")

    print(f"\n{'=' * 60}")
    print("TEST EVALUATION")
    print("=" * 60)
    model.evaluate(cfg.data_dir / "test", "Test")
