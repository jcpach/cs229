#!/usr/bin/env python3
"""
Unified Model Comparison Script for Paper Results.
Evaluates all models (baselines + neural) on the test set and generates comparison tables.

Models:
    - Persistence (last value baseline)
    - Linear (Ridge Regression)
    - Poisson Regression
    - Poisson HMM
    - XGBoost
    - STTransformerGATv2
    - GraphWaveNet

Usage:
    python evaluate_all_models.py \
        --linear-model linear_model.pkl \
        --poisson-model poisson_model.pkl \
        --poisson-hmm-model poisson_hmm_model.pkl \
        --xgboost-model xgboost_model.pkl \
        --transformer-model checkpoints/transformer.safetensors \
        --graphwavenet-model checkpoints/gwnet.safetensors \
        --output-dir paper_results
"""

import numpy as np
import torch
import argparse
import json
import pickle
from pathlib import Path
from dataclasses import dataclass
from tqdm import tqdm
import xgboost as xgb

# Normalization parameters (from training data)
TARGET_MEAN = 65.20527
TARGET_STD = 173.92809


# =============================================================================
# CONFIG CLASSES (needed for unpickling trained models)
# =============================================================================

@dataclass
class Config:
    """Generic config that accepts any kwargs - for unpickling compatibility."""
    data_dir: Path = Path("../dataset/tensors")
    input_steps: int = 12
    output_steps: int = 12
    batch_size: int = 512
    max_train_samples: int = 20_000_000
    min_output_validity: float = 0.3
    alpha: float = 1e-4
    random_state: int = 42
    # XGBoost specific
    horizons: tuple = tuple(range(1, 13))
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    n_jobs: int = 0
    use_gpu: bool = False
    # HMM specific
    n_states: int = 5
    n_iter: int = 15


class ConfigUnpickler(pickle.Unpickler):
    """Custom unpickler that redirects Config classes from training scripts."""

    def find_class(self, module, name):
        # Redirect Config from any training script to our local Config
        if name == "Config" and module in (
            "linear_train", "poisson_train", "poisson_hmm", "xgboost_train",
            "__main__"
        ):
            return Config
        return super().find_class(module, name)


def load_model_pickle(path: Path) -> dict:
    """Load pickle with Config class compatibility."""
    with open(path, "rb") as f:
        return ConfigUnpickler(f).load()


# =============================================================================
# DATA LOADING (Unified for all models)
# =============================================================================

class MmapDataset:
    """Memory-mapped dataset for evaluation. X is NORMALIZED, y is RAW."""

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
        """Get window: X_in (12, S, F), y_out (12, S), mask_out (12, S)."""
        t = self.valid_indices[idx]
        t_mid = t + self.input_steps
        t_end = t + self.window_size

        return (
            np.array(self.X[t:t_mid]),  # (12, S, F)
            np.array(self.y[t_mid:t_end, :, 0]),  # (12, S) - flow only
            np.array(self.mask[t_mid:t_end, :, 0]),  # (12, S)
        )

    def iter_batches(self, batch_size: int, shuffle: bool = False):
        """Yield batches."""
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


# =============================================================================
# FEATURE EXTRACTION (Shared by baselines)
# =============================================================================

def extract_features(X_in: np.ndarray) -> np.ndarray:
    """(B, 12, S, F) → (B*S, 23). Raw values."""
    B, T, S, F = X_in.shape
    X = X_in.transpose(0, 2, 1, 3).reshape(B * S, T, F)

    feats = []
    feats.append(X[:, -1, :])  # Last timestep (14 features)
    for i in [0, 1, 2]:  # flow, occ, speed stats (6 features)
        feats.append(X[:, :, i].mean(axis=1, keepdims=True))
        feats.append(X[:, :, i].std(axis=1, keepdims=True))
    feats.append((X[:, -1, 0] - X[:, 0, 0]).reshape(-1, 1))  # trend
    feats.append(X[:, :, 0].min(axis=1, keepdims=True))  # min
    feats.append(X[:, :, 0].max(axis=1, keepdims=True))  # max

    out = np.hstack(feats).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# METRICS COMPUTATION
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict:
    """Compute MAE, RMSE, MAPE, R² on valid (masked) predictions."""
    valid = mask.flatten() > 0.5
    y_t = y_true.flatten()[valid]
    y_p = y_pred.flatten()[valid]

    errors = y_p - y_t
    abs_errors = np.abs(errors)

    mae = abs_errors.mean()
    rmse = np.sqrt((errors ** 2).mean())

    # MAPE: filter y_true > 1 to avoid division issues
    mape_mask = y_t > 1
    if mape_mask.sum() > 0:
        mape = (abs_errors[mape_mask] / y_t[mape_mask]).mean() * 100
    else:
        mape = np.nan

    # R²
    ss_res = (errors ** 2).sum()
    ss_tot = ((y_t - y_t.mean()) ** 2).sum()
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "r2": float(r2),
        "n_samples": int(valid.sum()),
    }


def compute_metrics_by_horizon(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> list:
    """Compute metrics per horizon (12 horizons = 5 to 60 minutes)."""
    n_horizons = y_true.shape[1]
    results = []

    for h in range(n_horizons):
        y_t_h = y_true[:, h, :].flatten()
        y_p_h = y_pred[:, h, :].flatten()
        m_h = mask[:, h, :].flatten()

        valid = m_h > 0.5
        y_t = y_t_h[valid]
        y_p = y_p_h[valid]

        errors = y_p - y_t
        abs_errors = np.abs(errors)

        mae = abs_errors.mean()
        rmse = np.sqrt((errors ** 2).mean())

        mape_mask = y_t > 1
        mape = (abs_errors[mape_mask] / y_t[mape_mask]).mean() * 100 if mape_mask.sum() > 0 else np.nan

        results.append({
            "horizon": h + 1,
            "minutes": (h + 1) * 5,
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
        })

    return results


def compute_metrics_by_flow_range(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> list:
    """Compute metrics stratified by traffic flow ranges (buckets)."""
    # Traffic flow buckets (vehicles per 5-min interval)
    buckets = [
        (0, 50, "Free Flow (0-50)"),
        (50, 150, "Light-Moderate (50-150)"),
        (150, 250, "Heavy (150-250)"),
        (250, np.inf, "Severe (>250)"),
    ]

    # Flatten arrays
    valid = mask.flatten() > 0.5
    y_t = y_true.flatten()[valid]
    y_p = y_pred.flatten()[valid]

    results = []
    for lower, upper, label in buckets:
        bucket_mask = (y_t >= lower) & (y_t < upper)

        if bucket_mask.sum() == 0:
            continue

        y_t_bucket = y_t[bucket_mask]
        y_p_bucket = y_p[bucket_mask]

        errors = y_p_bucket - y_t_bucket
        abs_errors = np.abs(errors)

        mae = abs_errors.mean()
        rmse = np.sqrt((errors ** 2).mean())

        # R²
        ss_res = (errors ** 2).sum()
        ss_tot = ((y_t_bucket - y_t_bucket.mean()) ** 2).sum()
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # MAPE
        mape_mask = y_t_bucket > 1
        mape = (abs_errors[mape_mask] / y_t_bucket[mape_mask]).mean() * 100 if mape_mask.sum() > 0 else np.nan

        # NRMSE (normalized by mean of bucket)
        nrmse = (rmse / y_t_bucket.mean()) * 100 if y_t_bucket.mean() > 0 else np.nan

        results.append({
            "bucket": label,
            "lower": lower,
            "upper": upper if upper != np.inf else "inf",
            "n_samples": int(bucket_mask.sum()),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
            "r2": float(r2),
            "nrmse": float(nrmse),
            "mean_actual": float(y_t_bucket.mean()),
        })

    return results


# =============================================================================
# BASELINE MODEL EVALUATORS
# =============================================================================

def evaluate_persistence(ds: MmapDataset, batch_size: int) -> dict:
    """
    Evaluate persistence (last value) baseline.
    Predicts the last observed value for all future horizons.
    NOTE: X tensors are NORMALIZED, y tensors are RAW.
    """
    print("\n" + "=" * 60)
    print("EVALUATING: Persistence (Last Value)")
    print("=" * 60)

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="Persistence"):
        B, T_in, S, F = X_b.shape

        # Last observed flow value (feature 0 = total_flow)
        # X is NORMALIZED, need to denormalize: raw = normalized * std + mean
        last_value_norm = X_b[:, -1, :, 0]  # (B, S)
        last_value = last_value_norm * TARGET_STD + TARGET_MEAN  # Denormalize

        # Repeat for all 12 horizons
        pred_batch = np.tile(last_value[:, np.newaxis, :], (1, 12, 1))  # (B, 12, S)

        all_pred.append(pred_batch)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")
    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


def evaluate_linear(model_path: Path, ds: MmapDataset, batch_size: int) -> dict:
    """Evaluate Linear (Ridge) regression model."""
    print("\n" + "=" * 60)
    print("EVALUATING: Linear (Ridge) Regression")
    print("=" * 60)

    data = load_model_pickle(model_path)

    models = data["models"]  # horizon -> Ridge
    scaler = data["scaler"]

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="Linear"):
        X_feat = extract_features(X_b)
        X_scaled = scaler.transform(X_feat)

        B, T, S = y_b.shape
        pred_batch = np.zeros_like(y_b)

        for h in range(1, 13):
            preds = models[h].predict(X_scaled)
            preds = np.clip(preds, 0, None)
            pred_batch[:, h - 1, :] = preds.reshape(B, S)

        all_pred.append(pred_batch)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")
    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


def evaluate_poisson(model_path: Path, ds: MmapDataset, batch_size: int) -> dict:
    """Evaluate Poisson Regression model."""
    print("\n" + "=" * 60)
    print("EVALUATING: Poisson Regression")
    print("=" * 60)

    data = load_model_pickle(model_path)

    models = data["models"]
    scaler = data["scaler"]

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="Poisson"):
        X_feat = extract_features(X_b)
        X_scaled = scaler.transform(X_feat)

        B, T, S = y_b.shape
        pred_batch = np.zeros_like(y_b)

        for h in range(1, 13):
            preds = models[h].predict(X_scaled)
            preds = np.clip(preds, 0, None)
            pred_batch[:, h - 1, :] = preds.reshape(B, S)

        all_pred.append(pred_batch)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")
    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


def evaluate_poisson_hmm(model_path: Path, ds: MmapDataset, batch_size: int) -> dict:
    """Evaluate Poisson HMM model."""
    print("\n" + "=" * 60)
    print("EVALUATING: Poisson HMM")
    print("=" * 60)

    data = load_model_pickle(model_path)

    hmm_model = data["model"]

    trans = hmm_model.transmat_
    lambdas = hmm_model.lambdas_.flatten()

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="PoissonHMM"):
        B, T_in, S, F = X_b.shape
        pred_batch = np.zeros((B, 12, S))

        for b in range(B):
            for s in range(S):
                seq = X_b[b, :, s, 0].reshape(-1, 1)  # Flow feature
                seq = np.clip(seq, 0, None).astype(np.int32)

                _, state_probs = hmm_model.score_samples(seq)
                state_dist = state_probs[-1]

                for h in range(12):
                    pred_batch[b, h, s] = np.dot(state_dist, lambdas)
                    state_dist = state_dist @ trans

        all_pred.append(pred_batch)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")
    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


def evaluate_xgboost(model_path: Path, ds: MmapDataset, batch_size: int) -> dict:
    """Evaluate XGBoost model."""
    print("\n" + "=" * 60)
    print("EVALUATING: XGBoost")
    print("=" * 60)

    data = load_model_pickle(model_path)

    # model_dir may be relative - resolve relative to pickle file location
    model_dir = Path(data["model_dir"])
    if not model_dir.is_absolute():
        model_dir = model_path.parent / model_dir

    if not model_dir.exists():
        raise FileNotFoundError(f"XGBoost model directory not found: {model_dir}")

    # Load boosters for all horizons
    models = {}
    for h in range(1, 13):
        model_file = model_dir / f"h{h}.json"
        if not model_file.exists():
            raise FileNotFoundError(f"XGBoost horizon model not found: {model_file}")
        booster = xgb.Booster()
        booster.load_model(model_file)
        models[h] = booster

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="XGBoost"):
        X_feat = extract_features(X_b)
        dmat = xgb.DMatrix(X_feat)

        B, T, S = y_b.shape
        pred_batch = np.zeros_like(y_b)

        for h in range(1, 13):
            preds = models[h].predict(dmat)
            preds = np.clip(preds, 0, None)
            pred_batch[:, h - 1, :] = preds.reshape(B, S)

        all_pred.append(pred_batch)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")
    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


# =============================================================================
# NEURAL MODEL EVALUATORS
# =============================================================================

def load_adjacency(graph_dir: Path, device: torch.device):
    """Load adjacency matrix and convert to edge_index, edge_weight."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "packages" / "geospacial" / "src"))
    from geospacial import load_adjacency as _load_adj

    A_w = _load_adj(graph_dir)
    edge_index = A_w.nonzero(as_tuple=False).T.to(device)
    edge_weight = A_w[edge_index[0].cpu(), edge_index[1].cpu()].to(device)
    return edge_index, edge_weight, A_w.shape[0]


@torch.no_grad()
def evaluate_transformer(
    model_path: Path,
    ds: MmapDataset,
    graph_dir: Path,
    device: torch.device,
    batch_size: int,
    use_graph: bool = True,
    model_name: str = None,
) -> dict:
    """
    Evaluate STTransformerGATv2 model.

    Args:
        use_graph: If False, disable GATv2 spatial attention (ablation study).
        model_name: Custom name for display (e.g., "STTransformer (no graph)")
    """
    name = model_name or ("STTransformerGATv2" if use_graph else "STTransformer (no graph)")
    print("\n" + "=" * 60)
    print(f"EVALUATING: {name}")
    print("=" * 60)

    # Load graph
    edge_index, edge_weight, n_sensors = load_adjacency(graph_dir, device)

    # Load model
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "models" / "neural" / "src"))
    from neural import STTransformerGATv2
    from safetensors.torch import load_file

    model = STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=14,
        d_model=256,
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=2,
        use_graph=use_graph,
    ).to(device)

    # Load weights - for ablation, we load the same checkpoint but the model
    # architecture is different (linear instead of GATv2), so we use strict=False
    state_dict = load_file(model_path)
    if use_graph:
        model.load_state_dict(state_dict)
    else:
        # Ablation: load compatible weights, skip GATv2-specific ones
        model.load_state_dict(state_dict, strict=False)
        print(f"  Note: Ablation mode - GATv2 weights not loaded (using random linear)")

    model.eval()
    print(f"  Loaded model ({model.count_parameters():,} parameters, use_graph={use_graph})")

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="Transformer"):
        x = torch.from_numpy(X_b).float().to(device)
        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
        y_pred = y_pred.squeeze(-1).cpu().numpy()  # (B, 12, S)

        # Denormalize predictions
        y_pred_denorm = y_pred * TARGET_STD + TARGET_MEAN
        y_pred_denorm = np.clip(y_pred_denorm, 0, None)

        all_pred.append(y_pred_denorm)
        all_true.append(y_b)  # Already raw
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")

    # Clear GPU memory
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


@torch.no_grad()
def evaluate_graphwavenet(
    model_path: Path,
    ds: MmapDataset,
    graph_dir: Path,
    device: torch.device,
    batch_size: int
) -> dict:
    """Evaluate GraphWaveNet model."""
    print("\n" + "=" * 60)
    print("EVALUATING: GraphWaveNet")
    print("=" * 60)

    # Load graph
    edge_index, edge_weight, n_sensors = load_adjacency(graph_dir, device)

    # Load model
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "models" / "neural" / "src"))
    from neural import GraphWaveNetModel
    from safetensors.torch import load_file

    model = GraphWaveNetModel(
        input_size=14,
        output_size=1,
        horizon=12,
        hidden_size=32,
        n_nodes=n_sensors,
    ).to(device)

    model.load_state_dict(load_file(model_path))
    model.eval()

    all_pred, all_true, all_mask = [], [], []
    n_batches = (len(ds) + batch_size - 1) // batch_size

    for X_b, y_b, m_b in tqdm(ds.iter_batches(batch_size), total=n_batches, desc="GraphWaveNet"):
        x = torch.from_numpy(X_b).float().to(device)
        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)

        if y_pred.dim() == 4:
            y_pred = y_pred.squeeze(-1)  # (B, T, N, 1) -> (B, T, N)
        y_pred = y_pred.cpu().numpy()

        # Denormalize
        y_pred_denorm = y_pred * TARGET_STD + TARGET_MEAN
        y_pred_denorm = np.clip(y_pred_denorm, 0, None)

        all_pred.append(y_pred_denorm)
        all_true.append(y_b)
        all_mask.append(m_b)

    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    overall = compute_metrics(y_true, y_pred, mask)
    by_horizon = compute_metrics_by_horizon(y_true, y_pred, mask)
    by_bucket = compute_metrics_by_flow_range(y_true, y_pred, mask)

    print(f"  MAE: {overall['mae']:.2f}, RMSE: {overall['rmse']:.2f}, MAPE: {overall['mape']:.2f}%")

    # Clear GPU memory
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return {"overall": overall, "by_horizon": by_horizon, "by_bucket": by_bucket}


# =============================================================================
# OUTPUT GENERATION
# =============================================================================

def generate_markdown(results: dict, output_path: Path):
    """Generate markdown comparison table."""
    md = "# Model Comparison Results - Test Set\n\n"

    # All horizons: t_1 (5min) through t_12 (60min)
    ALL_HORIZONS = list(range(1, 13))

    # All Horizons Performance Table - MAE
    md += "## MAE at All Horizons\n\n"
    md += "| Model |"
    for h in ALL_HORIZONS:
        subscripts = "₁₂₃₄₅₆₇₈₉₀"
        if h >= 10:
            t_sub = f"t{subscripts[h // 10 - 1]}{subscripts[h % 10 - 1] if h % 10 != 0 else subscripts[9]}"
        else:
            t_sub = f"t{subscripts[h - 1]}"
        md += f" {t_sub} ({h*5}min) |"
    md += "\n"

    md += "|-------|"
    for _ in ALL_HORIZONS:
        md += "---------|"
    md += "\n"

    for model_name, data in results.items():
        md += f"| **{model_name}** |"
        for h in ALL_HORIZONS:
            mae = data["by_horizon"][h - 1]["mae"]
            md += f" {mae:.2f} |"
        md += "\n"

    md += "\n"

    # All Horizons Performance Table - RMSE
    md += "## RMSE at All Horizons\n\n"
    md += "| Model |"
    for h in ALL_HORIZONS:
        subscripts = "₁₂₃₄₅₆₇₈₉₀"
        if h >= 10:
            t_sub = f"t{subscripts[h // 10 - 1]}{subscripts[h % 10 - 1] if h % 10 != 0 else subscripts[9]}"
        else:
            t_sub = f"t{subscripts[h - 1]}"
        md += f" {t_sub} ({h*5}min) |"
    md += "\n"

    md += "|-------|"
    for _ in ALL_HORIZONS:
        md += "---------|"
    md += "\n"

    for model_name, data in results.items():
        md += f"| **{model_name}** |"
        for h in ALL_HORIZONS:
            rmse = data["by_horizon"][h - 1]["rmse"]
            md += f" {rmse:.2f} |"
        md += "\n"

    md += "\n---\n\n"

    # Overall metrics table
    md += "## Overall Performance\n\n"
    md += "| Model | MAE | RMSE | MAPE (%) | R² | N Samples |\n"
    md += "|-------|-----|------|----------|----|-----------|\n"

    for model_name, data in results.items():
        o = data["overall"]
        md += f"| **{model_name}** | {o['mae']:.2f} | {o['rmse']:.2f} | {o['mape']:.2f} | {o['r2']:.4f} | {o['n_samples']:,} |\n"

    md += "\n---\n\n"

    # Per-horizon table
    md += "## Performance by Prediction Horizon\n\n"

    # Header
    md += "| Horizon (min) |"
    for model_name in results.keys():
        md += f" {model_name} MAE |"
    md += "\n"

    md += "|---------------|"
    for _ in results.keys():
        md += "------------|"
    md += "\n"

    # Data rows
    for h in range(12):
        minutes = (h + 1) * 5
        md += f"| {minutes} |"
        for model_name, data in results.items():
            mae = data["by_horizon"][h]["mae"]
            md += f" {mae:.2f} |"
        md += "\n"

    md += "\n---\n\n"

    # RMSE by horizon
    md += "## RMSE by Prediction Horizon\n\n"

    md += "| Horizon (min) |"
    for model_name in results.keys():
        md += f" {model_name} |"
    md += "\n"

    md += "|---------------|"
    for _ in results.keys():
        md += "----------|"
    md += "\n"

    for h in range(12):
        minutes = (h + 1) * 5
        md += f"| {minutes} |"
        for model_name, data in results.items():
            rmse = data["by_horizon"][h]["rmse"]
            md += f" {rmse:.2f} |"
        md += "\n"

    md += "\n---\n\n"

    # Performance by traffic flow bucket
    md += "## Performance by Traffic Flow Range\n\n"

    buckets = ["Free Flow (0-50)", "Light-Moderate (50-150)", "Heavy (150-250)", "Severe (>250)"]

    # MAE by bucket
    md += "### MAE by Flow Range\n\n"
    md += "| Flow Range |"
    for model_name in results.keys():
        md += f" {model_name} |"
    md += "\n"

    md += "|------------|"
    for _ in results.keys():
        md += "----------|"
    md += "\n"

    for bucket_name in buckets:
        md += f"| {bucket_name} |"
        for model_name, data in results.items():
            bucket_data = next((b for b in data["by_bucket"] if b["bucket"] == bucket_name), None)
            if bucket_data:
                md += f" {bucket_data['mae']:.2f} |"
            else:
                md += " - |"
        md += "\n"

    md += "\n"

    # RMSE by bucket
    md += "### RMSE by Flow Range\n\n"
    md += "| Flow Range |"
    for model_name in results.keys():
        md += f" {model_name} |"
    md += "\n"

    md += "|------------|"
    for _ in results.keys():
        md += "----------|"
    md += "\n"

    for bucket_name in buckets:
        md += f"| {bucket_name} |"
        for model_name, data in results.items():
            bucket_data = next((b for b in data["by_bucket"] if b["bucket"] == bucket_name), None)
            if bucket_data:
                md += f" {bucket_data['rmse']:.2f} |"
            else:
                md += " - |"
        md += "\n"

    md += "\n"

    # MAPE by bucket
    md += "### MAPE (%) by Flow Range\n\n"
    md += "| Flow Range |"
    for model_name in results.keys():
        md += f" {model_name} |"
    md += "\n"

    md += "|------------|"
    for _ in results.keys():
        md += "----------|"
    md += "\n"

    for bucket_name in buckets:
        md += f"| {bucket_name} |"
        for model_name, data in results.items():
            bucket_data = next((b for b in data["by_bucket"] if b["bucket"] == bucket_name), None)
            if bucket_data:
                md += f" {bucket_data['mape']:.1f} |"
            else:
                md += " - |"
        md += "\n"

    md += "\n"

    # Sample counts by bucket
    md += "### Sample Distribution by Flow Range\n\n"
    md += "| Flow Range | N Samples | % of Total |\n"
    md += "|------------|-----------|------------|\n"

    # Get bucket data from first model
    first_model = list(results.values())[0]
    total_samples = sum(b["n_samples"] for b in first_model["by_bucket"])

    for bucket_name in buckets:
        bucket_data = next((b for b in first_model["by_bucket"] if b["bucket"] == bucket_name), None)
        if bucket_data:
            pct = (bucket_data["n_samples"] / total_samples) * 100
            md += f"| {bucket_name} | {bucket_data['n_samples']:,} | {pct:.1f}% |\n"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nSaved markdown to: {output_path}")


def print_summary(results: dict):
    """Print comparison summary to console."""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 80)

    # Key horizons
    KEY_HORIZONS = [1, 3, 6, 12]

    # Overall metrics
    print(f"\n{'Model':<20} {'MAE':>10} {'RMSE':>10} {'MAPE (%)':>10} {'R²':>10}")
    print("-" * 60)

    sorted_models = sorted(results.items(), key=lambda x: x[1]["overall"]["mae"])

    for model_name, data in sorted_models:
        o = data["overall"]
        print(f"{model_name:<20} {o['mae']:>10.2f} {o['rmse']:>10.2f} {o['mape']:>10.2f} {o['r2']:>10.4f}")

    print("-" * 60)

    # Key horizons MAE
    print("\n" + "-" * 80)
    print("MAE AT KEY HORIZONS")
    print("-" * 80)
    print(f"{'Model':<20} {'t1 (5m)':>10} {'t3 (15m)':>10} {'t6 (30m)':>10} {'t12 (60m)':>10}")
    print("-" * 60)

    for model_name, data in sorted_models:
        row = f"{model_name:<20}"
        for h in KEY_HORIZONS:
            mae = data["by_horizon"][h - 1]["mae"]
            row += f" {mae:>9.2f}"
        print(row)

    print("-" * 60)

    # Key horizons RMSE
    print("\n" + "-" * 80)
    print("RMSE AT KEY HORIZONS")
    print("-" * 80)
    print(f"{'Model':<20} {'t1 (5m)':>10} {'t3 (15m)':>10} {'t6 (30m)':>10} {'t12 (60m)':>10}")
    print("-" * 60)

    for model_name, data in sorted_models:
        row = f"{model_name:<20}"
        for h in KEY_HORIZONS:
            rmse = data["by_horizon"][h - 1]["rmse"]
            row += f" {rmse:>9.2f}"
        print(row)

    print("-" * 60)

    # Best model
    best = sorted_models[0][0]
    print(f"\nBest model by MAE: {best}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Unified model comparison for paper")
    parser.add_argument("--data-dir", type=Path, default=Path("../dataset/tensors"))
    parser.add_argument("--graph-dir", type=Path, default=Path("../dataset/adjacency_matrix_v2_cleaned"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper_results"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)

    # Model paths (all optional - only evaluates models with provided paths)
    parser.add_argument("--linear-model", type=Path, default=None, help="Linear (Ridge) model pkl")
    parser.add_argument("--poisson-model", type=Path, default=None, help="Poisson regression model pkl")
    parser.add_argument("--poisson-hmm-model", type=Path, default=None, help="Poisson HMM model pkl")
    parser.add_argument("--xgboost-model", type=Path, default=None, help="XGBoost model pkl")
    parser.add_argument("--transformer-model", type=Path, default=None, help="STTransformerGATv2 safetensors")
    parser.add_argument("--graphwavenet-model", type=Path, default=None, help="GraphWaveNet safetensors")

    # Ablation options
    parser.add_argument("--transformer-ablation", action="store_true",
                        help="Also evaluate transformer WITHOUT graph (ablation study)")

    args = parser.parse_args()

    # Validate model paths - error if provided but not found
    model_paths = [
        ("--linear-model", args.linear_model),
        ("--poisson-model", args.poisson_model),
        ("--poisson-hmm-model", args.poisson_hmm_model),
        ("--xgboost-model", args.xgboost_model),
        ("--transformer-model", args.transformer_model),
        ("--graphwavenet-model", args.graphwavenet_model),
    ]
    for arg_name, path in model_paths:
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{arg_name}: Model file not found: {path}")

    # Setup
    args.output_dir.mkdir(exist_ok=True, parents=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test data
    print("\n" + "=" * 60)
    print("LOADING TEST DATA")
    print("=" * 60)
    test_ds = MmapDataset(args.data_dir / "test")

    # Evaluate models
    results = {}

    # Persistence baseline (always runs - no model needed)
    results["Persistence"] = evaluate_persistence(test_ds, args.batch_size)

    if args.linear_model:
        results["Linear"] = evaluate_linear(args.linear_model, test_ds, args.batch_size)

    if args.poisson_model:
        results["Poisson"] = evaluate_poisson(args.poisson_model, test_ds, args.batch_size)

    if args.poisson_hmm_model:
        results["PoissonHMM"] = evaluate_poisson_hmm(args.poisson_hmm_model, test_ds, args.batch_size)

    if args.xgboost_model:
        results["XGBoost"] = evaluate_xgboost(args.xgboost_model, test_ds, args.batch_size)

    if args.transformer_model:
        results["STTransformer"] = evaluate_transformer(
            args.transformer_model, test_ds, args.graph_dir, device, batch_size=10,
            use_graph=True,
        )

        # Ablation: evaluate without graph structure
        if args.transformer_ablation:
            results["STTransformer (no graph)"] = evaluate_transformer(
                args.transformer_model, test_ds, args.graph_dir, device, batch_size=10,
                use_graph=False,
            )

    if args.graphwavenet_model:
        results["GraphWaveNet"] = evaluate_graphwavenet(
            args.graphwavenet_model, test_ds, args.graph_dir, device, batch_size=10  # Smaller batch for GPU memory
        )

    if len(results) == 1:  # Only persistence
        print("\nNo trained models provided (only persistence baseline). Use --help to see options.")

    # Generate outputs
    print_summary(results)
    generate_markdown(results, args.output_dir / "model_comparison.md")

    with open(args.output_dir / "model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON to: {args.output_dir / 'model_comparison.json'}")

    print("\n" + "=" * 60)
    print(f"ALL RESULTS SAVED TO: {args.output_dir.absolute()}")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    import traceback
    try:
        main()
    except Exception as e:
        print(f"\n\nFATAL ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
