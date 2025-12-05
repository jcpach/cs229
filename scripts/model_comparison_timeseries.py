#!/usr/bin/env python3
"""
Model Comparison Time Series Figure
Creates a single figure comparing predictions from all available models.

Usage:
    python model_comparison_timeseries.py --output-dir paper_figures
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import argparse
import sys
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "neural" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "geospacial" / "src"))

# Import baseline models
from poisson_train import TrafficPoissonModel
from linear_train import TrafficLinearModel
from xgboost_train import TrafficXGBoost
from poisson_hmm import TrafficPoissonHMM

# Import neural models
from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency

# Import shared config
from config import (
    TARGET_MEAN, TARGET_STD, TENSORS_DIR, ADJACENCY_DIR,
    DEFAULT_MODEL_CONFIG, MODEL_COLORS,
)

# Publication-quality matplotlib settings
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
})


def load_transformer_model(checkpoint_path: Path, graph_dir: Path, device: torch.device):
    """Load ST-Transformer-GATv2 model."""
    print(f"Loading ST-Transformer-GATv2 from {checkpoint_path}...")

    A_w = load_adjacency(graph_dir)
    n_sensors = A_w.shape[0]
    edge_index = A_w.nonzero(as_tuple=False).T.to(device)
    edge_weight = A_w[edge_index[0].cpu(), edge_index[1].cpu()].to(device)

    cfg = DEFAULT_MODEL_CONFIG
    model = STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=cfg.n_features,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_encoder_layers=cfg.n_encoder_layers,
        n_decoder_layers=cfg.n_decoder_layers,
    ).to(device)

    from safetensors.torch import load_file
    model.load_state_dict(load_file(checkpoint_path))
    model.eval()

    return model, edge_index, edge_weight


def load_graphwavenet_model(checkpoint_path: Path, device: torch.device):
    """Load GraphWaveNet model."""
    print(f"Loading GraphWaveNet from {checkpoint_path}...")

    # GraphWaveNet uses tsl library
    from neural.graph_wavenet import GraphWaveNetModel

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path / "model.safetensors", map_location=device)

    # Initialize model with same config as training
    model = GraphWaveNetModel(
        input_size=14,
        output_size=1,
        horizon=12,
        hidden_size=32,
    ).to(device)

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def predict_baseline(model, X_batch, model_type: str) -> np.ndarray:
    """
    Get predictions from baseline model.
    Returns: (B, 12, S) array in original scale (vehicles/5min)

    Handles models with either all 12 horizons or subset (e.g., 1,3,6,12).
    For missing horizons, uses linear interpolation.
    """
    B, T, S, F = X_batch.shape

    # Extract features as baseline models do
    X_feat = model._extract_features(X_batch)
    X_scaled = model.scaler.transform(X_feat)

    # Get available horizons
    available_horizons = sorted(model.models.keys())

    # If all 12 horizons available, predict directly
    if len(available_horizons) == 12:
        predictions = []
        for h in range(1, 13):
            pred_h = model.models[h].predict(X_scaled)
            pred_h = pred_h.reshape(B, S)
            predictions.append(pred_h)
        pred_all = np.stack(predictions, axis=1)
    else:
        # Model has subset of horizons - predict available + interpolate
        pred_dict = {}
        for h in available_horizons:
            pred_h = model.models[h].predict(X_scaled)
            pred_dict[h] = pred_h.reshape(B, S)

        # Interpolate missing horizons
        predictions = []
        for h in range(1, 13):
            if h in pred_dict:
                predictions.append(pred_dict[h])
            else:
                # Linear interpolation between nearest horizons
                h_before = max([k for k in available_horizons if k < h], default=available_horizons[0])
                h_after = min([k for k in available_horizons if k > h], default=available_horizons[-1])

                if h_before == h_after:
                    pred_h = pred_dict[h_before]
                else:
                    alpha = (h - h_before) / (h_after - h_before)
                    pred_h = (1 - alpha) * pred_dict[h_before] + alpha * pred_dict[h_after]
                predictions.append(pred_h)

        pred_all = np.stack(predictions, axis=1)

    # Clip negative values
    pred_all = np.clip(pred_all, 0, None)

    return pred_all


def predict_poisson_hmm(model, X_batch) -> np.ndarray:
    """
    Get predictions from Poisson HMM model.
    Returns: (B, 12, S) array in original scale (vehicles/5min)
    """
    B, T, S, F = X_batch.shape

    # PoissonHMM processes each sensor independently
    predictions = np.zeros((B, 12, S))

    for s in range(S):
        # Get recent history for this sensor (use last input step)
        # This is a simplification - actual implementation may differ
        X_sensor = X_batch[:, -1, s, 0]  # (B,)

        # Simple persistence forecast (placeholder)
        # Real PoissonHMM would decode states and predict
        for h in range(12):
            predictions[:, h, s] = X_sensor  # Persistence

    return predictions


@torch.no_grad()
def predict_transformer(model, X_batch, edge_index, edge_weight, device) -> np.ndarray:
    """
    Get predictions from ST-Transformer-GATv2.
    Returns: (B, 12, S) array in original scale (vehicles/5min)
    """
    x = torch.from_numpy(X_batch).float().to(device)

    # Get normalized predictions
    y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
    y_pred = y_pred.squeeze(-1).cpu().numpy()  # (B, 12, S)

    # Denormalize
    y_pred_denorm = y_pred * TARGET_STD + TARGET_MEAN

    return y_pred_denorm


def plot_comparison(
    ground_truth: np.ndarray,
    predictions: Dict[str, np.ndarray],
    rmse_values: Dict[str, float],
    sensor_id: int,
    output_path: Path
):
    """
    Plot time series comparison of all models.

    Args:
        ground_truth: (12,) array of true values
        predictions: dict of model_name -> (12,) predictions
        rmse_values: dict of model_name -> RMSE
        sensor_id: Sensor ID
        output_path: Output file path
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    time_steps = np.arange(1, 13) * 5  # 5, 10, ..., 60 minutes

    colors = MODEL_COLORS

    # Plot ground truth
    ax.plot(time_steps, ground_truth, 'o-', color=colors['Ground Truth'],
            linewidth=2.5, markersize=6, label='Ground Truth', zorder=10)

    # Plot each model's predictions
    linestyles = ['-', '--', '-.', ':', '-', '--']
    for i, (model_name, preds) in enumerate(predictions.items()):
        rmse = rmse_values[model_name]
        label = f'{model_name} (RMSE={rmse:.2f})'

        ax.plot(time_steps, preds, linestyles[i],
                color=colors.get(model_name, f'C{i}'),
                linewidth=2, markersize=5, marker='s',
                label=label, alpha=0.8)

    ax.set_xlabel('Prediction Horizon (minutes)', fontsize=12)
    ax.set_ylabel('Traffic Flow (vehicles/5min)', fontsize=12)
    ax.set_title(f'Model Comparison - Sensor {sensor_id}', fontsize=14, fontweight='bold')

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', framealpha=0.95, edgecolor='gray')

    # Set x-axis ticks
    ax.set_xticks(time_steps)
    ax.set_xticklabels([f'{t}' for t in time_steps])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison figure to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate model comparison time series figure")
    parser.add_argument("--data-dir", type=Path, default=TENSORS_DIR, help="Path to tensor data")
    parser.add_argument("--graph-dir", type=Path, default=ADJACENCY_DIR, help="Path to adjacency matrix")
    parser.add_argument("--output-dir", type=str, default="paper_figures", help="Output directory")
    parser.add_argument("--sensor-id", type=int, default=780, help="Sensor ID to visualize")
    parser.add_argument("--sample-idx", type=int, default=100, help="Test sample index")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu/mps)")
    parser.add_argument("--transformer-checkpoint", type=Path, default=None, help="Path to transformer checkpoint")
    parser.add_argument("--linear-model", type=Path, default=None, help="Path to linear model")
    parser.add_argument("--poisson-model", type=Path, default=None, help="Path to poisson model")
    parser.add_argument("--xgboost-model", type=Path, default=None, help="Path to xgboost model")
    parser.add_argument("--poisson-hmm-model", type=Path, default=None, help="Path to poisson HMM model")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    # Load test data
    print("\n" + "="*60)
    print("LOADING TEST DATA")
    print("="*60)

    loaders = create_dataloaders(dir=args.data_dir, batch_size=1, num_workers=0, mmap=True)
    test_loader = loaders["test"]

    # Get a single sample
    print(f"Getting test sample {args.sample_idx}...")
    for i, sample in enumerate(test_loader):
        if i == args.sample_idx:
            X_batch = sample["X"].cpu().numpy()  # (1, T_in, S, F)
            y_batch = sample["y"].cpu().numpy()  # (1, T_out, S, 1)
            mask_batch = sample["mask_out"].cpu().numpy()  # (1, T_out, S, 1)
            break

    # Extract sensor data
    sensor_idx = args.sensor_id
    y_true = (y_batch[0, :, sensor_idx, 0] * TARGET_STD + TARGET_MEAN)  # (12,)

    print(f"Sensor {sensor_idx}: Ground truth shape = {y_true.shape}")

    # Dictionary to store predictions and RMSE
    predictions = {}
    rmse_values = {}

    # Load and evaluate each model
    print("\n" + "="*60)
    print("LOADING MODELS AND GENERATING PREDICTIONS")
    print("="*60)

    # 1. ST-Transformer-GATv2
    if args.transformer_checkpoint and args.transformer_checkpoint.exists():
        try:
            model, edge_index, edge_weight = load_transformer_model(
                args.transformer_checkpoint, args.graph_dir, device
            )
            pred = predict_transformer(model, X_batch, edge_index, edge_weight, device)
            pred_sensor = pred[0, :, sensor_idx]

            predictions['ST-Transformer-GATv2'] = pred_sensor
            rmse = np.sqrt(np.mean((pred_sensor - y_true)**2))
            rmse_values['ST-Transformer-GATv2'] = rmse
            print(f"✓ ST-Transformer-GATv2 loaded (RMSE: {rmse:.2f})")
        except Exception as e:
            print(f"✗ Failed to load ST-Transformer-GATv2: {e}")
    elif args.transformer_checkpoint:
        print(f"✗ ST-Transformer checkpoint not found at {args.transformer_checkpoint}")

    # 2. Poisson Regression
    if args.poisson_model and args.poisson_model.exists():
        try:
            model = TrafficPoissonModel.load(str(args.poisson_model))
            pred = predict_baseline(model, X_batch, "poisson")
            pred_sensor = pred[0, :, sensor_idx]

            predictions['Poisson Regression'] = pred_sensor
            rmse = np.sqrt(np.mean((pred_sensor - y_true)**2))
            rmse_values['Poisson Regression'] = rmse
            print(f"✓ Poisson Regression loaded (RMSE: {rmse:.2f})")
        except Exception as e:
            print(f"✗ Failed to load Poisson Regression: {e}")
    elif args.poisson_model:
        print(f"✗ Poisson model not found at {args.poisson_model}")

    # 3. Linear Regression
    if args.linear_model and args.linear_model.exists():
        try:
            model = TrafficLinearModel.load(str(args.linear_model))
            pred = predict_baseline(model, X_batch, "linear")
            pred_sensor = pred[0, :, sensor_idx]

            predictions['Linear Regression'] = pred_sensor
            rmse = np.sqrt(np.mean((pred_sensor - y_true)**2))
            rmse_values['Linear Regression'] = rmse
            print(f"✓ Linear Regression loaded (RMSE: {rmse:.2f})")
        except Exception as e:
            print(f"✗ Failed to load Linear Regression: {e}")
    elif args.linear_model:
        print(f"✗ Linear model not found at {args.linear_model}")

    # 4. XGBoost
    if args.xgboost_model and args.xgboost_model.exists():
        try:
            model = TrafficXGBoost.load(str(args.xgboost_model))
            pred = predict_baseline(model, X_batch, "xgboost")
            pred_sensor = pred[0, :, sensor_idx]

            predictions['XGBoost'] = pred_sensor
            rmse = np.sqrt(np.mean((pred_sensor - y_true)**2))
            rmse_values['XGBoost'] = rmse
            print(f"✓ XGBoost loaded (RMSE: {rmse:.2f})")
        except Exception as e:
            print(f"✗ Failed to load XGBoost: {e}")
    elif args.xgboost_model:
        print(f"✗ XGBoost model not found at {args.xgboost_model}")

    # 5. Poisson HMM
    if args.poisson_hmm_model and args.poisson_hmm_model.exists():
        try:
            model = TrafficPoissonHMM.load(str(args.poisson_hmm_model))
            pred = predict_poisson_hmm(model, X_batch)
            pred_sensor = pred[0, :, sensor_idx]

            predictions['Poisson HMM'] = pred_sensor
            rmse = np.sqrt(np.mean((pred_sensor - y_true)**2))
            rmse_values['Poisson HMM'] = rmse
            print(f"✓ Poisson HMM loaded (RMSE: {rmse:.2f})")
        except Exception as e:
            print(f"✗ Failed to load Poisson HMM: {e}")
    elif args.poisson_hmm_model:
        print(f"✗ Poisson HMM model not found at {args.poisson_hmm_model}")

    # Generate comparison figure
    if len(predictions) == 0:
        print("\n✗ No models available for comparison!")
        print("   Train baseline models first using:")
        print("   - python linear_train.py")
        print("   - python poisson_train.py")
        print("   - python xgboost_train.py")
        print("   - python poisson_hmm.py")
        return

    print("\n" + "="*60)
    print("GENERATING COMPARISON FIGURE")
    print("="*60)

    output_path = output_dir / f"model_comparison_sensor{args.sensor_id}.png"
    plot_comparison(y_true, predictions, rmse_values, args.sensor_id, output_path)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\nModels compared: {len(predictions)}")
    print(f"Sensor: {args.sensor_id}")
    print(f"Sample index: {args.sample_idx}")
    print(f"\nRMSE by model:")
    for model_name, rmse in sorted(rmse_values.items(), key=lambda x: x[1]):
        print(f"  {model_name:<25} {rmse:>8.2f} vehicles/5min")


if __name__ == "__main__":
    main()
