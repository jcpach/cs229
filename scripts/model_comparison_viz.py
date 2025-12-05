#!/usr/bin/env python3
"""
Model Comparison Visualization Script

Generates publication-quality figures comparing STTransformer and XGBoost:
1. Predicted vs Actual scatter plots (side-by-side)
2. Error by hour of day (heatmap/line plot)
3. XGBoost feature importance
4. Error distribution violin/box plots

Usage:
    python model_comparison_viz.py \
        --transformer-checkpoint path/to/model.safetensors \
        --xgboost-checkpoint path/to/xgboost_model.pkl \
        --output-dir comparison_figures \
        --device mps
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from pathlib import Path
import argparse
from tqdm import tqdm
from datetime import datetime
import xgboost as xgb
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "neural" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "geospacial" / "src"))

from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency
from config import (
    TARGET_MEAN, TARGET_STD, TENSORS_DIR, ADJACENCY_DIR,
    DEFAULT_MODEL_CONFIG, BASELINE_FEATURE_NAMES,
)

# Import Config from xgboost_train for pickle loading
from xgboost_train import Config

FEATURE_NAMES = BASELINE_FEATURE_NAMES

# Publication-quality matplotlib settings
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'axes.axisbelow': True,
})


class XGBoostPredictor:
    """Wrapper for XGBoost inference matching the training code."""

    def __init__(self, model_path: Path, horizons: tuple = tuple(range(1, 13))):
        self.horizons = horizons
        self.models = {}

        # Load model metadata
        with open(model_path, "rb") as f:
            d = pickle.load(f)

        model_dir = Path(d["model_dir"])
        print(f"Loading XGBoost models from {model_dir}")

        for h in self.horizons:
            model_file = model_dir / f"h{h}.json"
            if model_file.exists():
                booster = xgb.Booster()
                booster.load_model(model_file)
                self.models[h] = booster
            else:
                print(f"  Warning: Missing model for horizon {h}")

    def extract_features(self, X_in: np.ndarray) -> np.ndarray:
        """Extract features from input window. X_in: (B, T, S, F) -> (B*S, 23)"""
        B, T, S, F = X_in.shape
        X = X_in.transpose(0, 2, 1, 3).reshape(B * S, T, F)

        feats = []
        feats.append(X[:, -1, :])  # Last timestep (14 features)

        # Aggregate statistics for flow, occupancy, speed
        for i in [0, 1, 2]:  # total_flow, avg_occupancy, avg_speed
            feats.append(X[:, :, i].mean(axis=1, keepdims=True))
            feats.append(X[:, :, i].std(axis=1, keepdims=True))

        feats.append((X[:, -1, 0] - X[:, 0, 0]).reshape(-1, 1))  # flow trend
        feats.append(X[:, :, 0].min(axis=1, keepdims=True))  # flow min
        feats.append(X[:, :, 0].max(axis=1, keepdims=True))  # flow max

        out = np.hstack(feats).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, X_in: np.ndarray) -> np.ndarray:
        """Predict for all horizons. X_in: (B, T, S, F) -> (B, H, S)"""
        B, T, S, F = X_in.shape
        X_feat = self.extract_features(X_in)
        dmat = xgb.DMatrix(X_feat)

        preds = np.zeros((B, len(self.horizons), S))

        for i, h in enumerate(self.horizons):
            if h in self.models:
                pred_flat = self.models[h].predict(dmat)
                pred_flat = np.clip(pred_flat, 0, None)
                preds[:, i, :] = pred_flat.reshape(B, S)

        return preds

    def get_feature_importance(self, importance_type: str = "gain") -> dict:
        """Get aggregated feature importance across all horizons."""
        importance = np.zeros(len(FEATURE_NAMES))

        for h, model in self.models.items():
            scores = model.get_score(importance_type=importance_type)
            for feat, score in scores.items():
                # XGBoost uses f0, f1, etc. as feature names
                idx = int(feat.replace("f", ""))
                if idx < len(FEATURE_NAMES):
                    importance[idx] += score

        # Normalize by number of models
        importance /= len(self.models)

        return dict(zip(FEATURE_NAMES, importance))


def recover_hour_from_encoding(hour_sin: np.ndarray, hour_cos: np.ndarray) -> np.ndarray:
    """Recover hour (0-23) from sin/cos encoding."""
    hour_rad = np.arctan2(hour_sin, hour_cos)
    hour = (hour_rad * 24 / (2 * np.pi)) % 24
    return np.round(hour).astype(int) % 24


@torch.no_grad()
def evaluate_models(transformer, xgb_model, dataloader, edge_index, edge_weight, timestamps, device):
    """
    Evaluate both models on the test set.
    Returns predictions, ground truth, masks, and hours for each sample.
    """
    print("\n" + "="*60)
    print("EVALUATING MODELS ON TEST SET")
    print("="*60)

    transformer.eval()

    all_transformer_pred = []
    all_xgb_pred = []
    all_true = []
    all_mask = []
    all_hours = []
    all_t_starts = []

    for sample in tqdm(dataloader, desc="Evaluating"):
        x = sample["X"]
        y_true = sample["y"].squeeze(-1).numpy()  # (B, H, S)
        mask = sample["mask_out"].squeeze(-1).numpy()
        t_start = sample["t_start"].numpy()

        # Transformer prediction
        x_gpu = x.to(device)
        transformer_pred = transformer(x_gpu, edge_index=edge_index, edge_weight=edge_weight)
        transformer_pred = transformer_pred.squeeze(-1).cpu().numpy()

        # XGBoost prediction (needs raw values, but we have normalized)
        # For XGBoost, use raw input features (already in X)
        x_np = x.numpy()  # (B, T, S, F)
        xgb_pred = xgb_model.predict(x_np)

        # Normalize XGBoost predictions to match transformer scale
        xgb_pred_normalized = (xgb_pred - TARGET_MEAN) / TARGET_STD

        # Extract hour from the last timestep's hour encoding
        # Feature indices: hour_sin=10, hour_cos=11
        hour_sin = x_np[:, -1, 0, 10]  # Use first sensor, last timestep
        hour_cos = x_np[:, -1, 0, 11]
        hours = recover_hour_from_encoding(hour_sin, hour_cos)

        all_transformer_pred.append(transformer_pred)
        all_xgb_pred.append(xgb_pred_normalized)
        all_true.append(y_true)
        all_mask.append(mask)
        all_hours.append(hours)
        all_t_starts.append(t_start)

    # Concatenate all results
    results = {
        'transformer_pred': np.concatenate(all_transformer_pred),
        'xgb_pred': np.concatenate(all_xgb_pred),
        'y_true': np.concatenate(all_true),
        'mask': np.concatenate(all_mask),
        'hours': np.concatenate(all_hours),
        't_starts': np.concatenate(all_t_starts),
    }

    print(f"\nTotal samples: {results['transformer_pred'].shape[0]:,}")
    print(f"Shape: {results['transformer_pred'].shape}")

    return results


def figure_predicted_vs_actual_comparison(results, output_path, max_points=30000):
    """
    Side-by-side scatter plots comparing STTransformer and XGBoost.
    Shows if STTransformer compresses predictions toward the mean.
    """
    print("\n[Figure] Predicted vs Actual Comparison...")

    # Flatten and denormalize
    transformer_flat = (results['transformer_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    xgb_flat = (results['xgb_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    true_flat = (results['y_true'] * TARGET_STD + TARGET_MEAN).flatten()
    mask_flat = results['mask'].flatten()

    valid = mask_flat > 0.5
    transformer_valid = transformer_flat[valid]
    xgb_valid = xgb_flat[valid]
    true_valid = true_flat[valid]

    print(f"  Total valid predictions: {len(true_valid):,}")

    # Subsample for visualization
    if len(true_valid) > max_points:
        idx = np.random.choice(len(true_valid), max_points, replace=False)
        transformer_sample = transformer_valid[idx]
        xgb_sample = xgb_valid[idx]
        true_sample = true_valid[idx]
        print(f"  Subsampled to {max_points:,} points")
    else:
        transformer_sample = transformer_valid
        xgb_sample = xgb_valid
        true_sample = true_valid

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # Calculate common axis limits
    min_val = min(true_sample.min(), transformer_sample.min(), xgb_sample.min())
    max_val = max(true_sample.max(), transformer_sample.max(), xgb_sample.max())

    # STTransformer plot
    ax1 = axes[0]
    hexbin1 = ax1.hexbin(true_sample, transformer_sample, gridsize=50, cmap="Blues",
                          mincnt=1, alpha=0.95, edgecolors="none")
    ax1.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, alpha=0.8,
             label="Perfect Prediction")
    ax1.set_xlabel("Actual Traffic Flow (vehicles/5min)", fontweight="bold")
    ax1.set_ylabel("Predicted Traffic Flow (vehicles/5min)", fontweight="bold")
    ax1.set_title("STTransformer", fontweight="bold", fontsize=14)
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(loc="upper left")
    plt.colorbar(hexbin1, ax=ax1, label="Density")

    # Calculate R² and RMSE for STTransformer
    errors_t = transformer_sample - true_sample
    rmse_t = np.sqrt(np.mean(errors_t**2))
    ss_res_t = np.sum(errors_t**2)
    ss_tot = np.sum((true_sample - true_sample.mean())**2)
    r2_t = 1 - (ss_res_t / ss_tot)
    ax1.text(0.05, 0.95, f"R² = {r2_t:.4f}\nRMSE = {rmse_t:.1f}",
             transform=ax1.transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # XGBoost plot
    ax2 = axes[1]
    hexbin2 = ax2.hexbin(true_sample, xgb_sample, gridsize=50, cmap="Oranges",
                          mincnt=1, alpha=0.95, edgecolors="none")
    ax2.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, alpha=0.8,
             label="Perfect Prediction")
    ax2.set_xlabel("Actual Traffic Flow (vehicles/5min)", fontweight="bold")
    ax2.set_ylabel("Predicted Traffic Flow (vehicles/5min)", fontweight="bold")
    ax2.set_title("XGBoost", fontweight="bold", fontsize=14)
    ax2.set_aspect("equal", adjustable="box")
    ax2.legend(loc="upper left")
    plt.colorbar(hexbin2, ax=ax2, label="Density")

    # Calculate R² and RMSE for XGBoost
    errors_x = xgb_sample - true_sample
    rmse_x = np.sqrt(np.mean(errors_x**2))
    ss_res_x = np.sum(errors_x**2)
    r2_x = 1 - (ss_res_x / ss_tot)
    ax2.text(0.05, 0.95, f"R² = {r2_x:.4f}\nRMSE = {rmse_x:.1f}",
             transform=ax2.transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle("Predicted vs Actual: Model Comparison", fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved to {output_path}")


def figure_error_by_hour(results, output_path):
    """
    Error by hour of day - shows if models struggle during rush hours.
    Creates both line plot and heatmap versions.
    """
    print("\n[Figure] Error by Hour of Day...")

    # Flatten and denormalize
    transformer_flat = (results['transformer_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    xgb_flat = (results['xgb_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    true_flat = (results['y_true'] * TARGET_STD + TARGET_MEAN).flatten()
    mask_flat = results['mask'].flatten()

    # Expand hours to match flattened predictions
    # hours shape: (N_samples,), predictions shape: (N_samples, H, S)
    hours = results['hours']
    n_samples, n_horizons, n_sensors = results['transformer_pred'].shape
    hours_expanded = np.repeat(hours[:, np.newaxis, np.newaxis], n_horizons, axis=1)
    hours_expanded = np.repeat(hours_expanded, n_sensors, axis=2)
    hours_flat = hours_expanded.flatten()

    valid = mask_flat > 0.5

    # Calculate errors
    transformer_errors = np.abs(transformer_flat[valid] - true_flat[valid])
    xgb_errors = np.abs(xgb_flat[valid] - true_flat[valid])
    hours_valid = hours_flat[valid]
    true_valid = true_flat[valid]

    # Group by hour
    hours_list = list(range(24))
    transformer_mae_by_hour = []
    xgb_mae_by_hour = []
    actual_mean_by_hour = []
    counts_by_hour = []

    for h in hours_list:
        mask_h = hours_valid == h
        if mask_h.sum() > 0:
            transformer_mae_by_hour.append(transformer_errors[mask_h].mean())
            xgb_mae_by_hour.append(xgb_errors[mask_h].mean())
            actual_mean_by_hour.append(true_valid[mask_h].mean())
            counts_by_hour.append(mask_h.sum())
        else:
            transformer_mae_by_hour.append(0)
            xgb_mae_by_hour.append(0)
            actual_mean_by_hour.append(0)
            counts_by_hour.append(0)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), dpi=300)

    # Top plot: MAE by hour
    ax1 = axes[0]
    x = np.arange(24)
    width = 0.35

    bars1 = ax1.bar(x - width/2, transformer_mae_by_hour, width, label='STTransformer',
                    color='#1f77b4', edgecolor='black', linewidth=0.5)
    bars2 = ax1.bar(x + width/2, xgb_mae_by_hour, width, label='XGBoost',
                    color='#ff7f0e', edgecolor='black', linewidth=0.5)

    # Highlight rush hours
    for rush_start, rush_end in [(7, 10), (16, 19)]:
        ax1.axvspan(rush_start - 0.5, rush_end + 0.5, alpha=0.15, color='red',
                    label='Rush Hours' if rush_start == 7 else '')

    ax1.set_xlabel("Hour of Day", fontweight="bold")
    ax1.set_ylabel("Mean Absolute Error (vehicles/5min)", fontweight="bold")
    ax1.set_title("Prediction Error by Hour of Day", fontweight="bold", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h:02d}" for h in hours_list])
    ax1.legend(loc='upper right')

    # Bottom plot: Actual traffic flow by hour (context)
    ax2 = axes[1]
    ax2.bar(x, actual_mean_by_hour, color='#2ca02c', edgecolor='black', linewidth=0.5, alpha=0.7)
    ax2.set_xlabel("Hour of Day", fontweight="bold")
    ax2.set_ylabel("Mean Actual Flow (vehicles/5min)", fontweight="bold")
    ax2.set_title("Average Traffic Flow by Hour (Context)", fontweight="bold", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h:02d}" for h in hours_list])

    # Highlight rush hours
    for rush_start, rush_end in [(7, 10), (16, 19)]:
        ax2.axvspan(rush_start - 0.5, rush_end + 0.5, alpha=0.15, color='red')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved to {output_path}")

    # Print summary statistics
    print("\n  MAE by Hour Summary:")
    print(f"  {'Hour':<6} {'Transformer':>12} {'XGBoost':>12} {'Actual Flow':>12}")
    print("  " + "-" * 44)
    for h in [0, 6, 8, 12, 17, 21]:  # Sample hours
        print(f"  {h:02d}:00  {transformer_mae_by_hour[h]:>12.2f} {xgb_mae_by_hour[h]:>12.2f} {actual_mean_by_hour[h]:>12.1f}")


def figure_xgboost_feature_importance(xgb_model, output_path):
    """
    XGBoost feature importance plot - explains why it wins.
    Shows which features matter most.
    """
    print("\n[Figure] XGBoost Feature Importance...")

    importance = xgb_model.get_feature_importance(importance_type="gain")

    # Sort by importance
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    features = [x[0] for x in sorted_importance]
    values = [x[1] for x in sorted_importance]

    # Create readable labels
    label_map = {
        "total_flow": "Total Flow (t-1)",
        "avg_occupancy": "Avg Occupancy (t-1)",
        "avg_speed": "Avg Speed (t-1)",
        "temperature_2m": "Temperature",
        "precipitation": "Precipitation",
        "wind_speed_10m": "Wind Speed",
        "holiday": "Holiday Flag",
        "workday": "Workday Flag",
        "dow_sin": "Day of Week (sin)",
        "dow_cos": "Day of Week (cos)",
        "hour_sin": "Hour (sin)",
        "hour_cos": "Hour (cos)",
        "month_sin": "Month (sin)",
        "month_cos": "Month (cos)",
        "flow_mean": "Flow Mean (12 steps)",
        "flow_std": "Flow Std (12 steps)",
        "occupancy_mean": "Occupancy Mean",
        "occupancy_std": "Occupancy Std",
        "speed_mean": "Speed Mean",
        "speed_std": "Speed Std",
        "flow_trend": "Flow Trend",
        "flow_min": "Flow Min",
        "flow_max": "Flow Max",
    }

    labels = [label_map.get(f, f) for f in features]

    # Color by feature category
    category_colors = {
        "traffic": "#1f77b4",      # Blue
        "temporal": "#2ca02c",     # Green
        "weather": "#ff7f0e",      # Orange
        "aggregated": "#9467bd",   # Purple
    }

    def get_category(feat):
        if feat in ["total_flow", "avg_occupancy", "avg_speed"]:
            return "traffic"
        elif feat in ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "holiday", "workday"]:
            return "temporal"
        elif feat in ["temperature_2m", "precipitation", "wind_speed_10m"]:
            return "weather"
        else:
            return "aggregated"

    colors = [category_colors[get_category(f)] for f in features]

    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    y_pos = np.arange(len(features))
    bars = ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # Most important at top
    ax.set_xlabel("Feature Importance (Gain)", fontweight="bold")
    ax.set_title("XGBoost Feature Importance", fontweight="bold", fontsize=14)

    # Add legend for categories
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=category_colors["traffic"], edgecolor='black', label='Traffic Features'),
        Patch(facecolor=category_colors["temporal"], edgecolor='black', label='Temporal Features'),
        Patch(facecolor=category_colors["weather"], edgecolor='black', label='Weather Features'),
        Patch(facecolor=category_colors["aggregated"], edgecolor='black', label='Aggregated Stats'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved to {output_path}")

    # Print top features
    print("\n  Top 10 Features:")
    for i, (feat, val) in enumerate(sorted_importance[:10], 1):
        print(f"  {i:2d}. {label_map.get(feat, feat):<25} {val:.2f}")


def figure_error_distribution(results, output_path):
    """
    Error distribution violin/box plots - shows the shape of errors per model.
    """
    print("\n[Figure] Error Distribution...")

    # Flatten and denormalize
    transformer_flat = (results['transformer_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    xgb_flat = (results['xgb_pred'] * TARGET_STD + TARGET_MEAN).flatten()
    true_flat = (results['y_true'] * TARGET_STD + TARGET_MEAN).flatten()
    mask_flat = results['mask'].flatten()

    valid = mask_flat > 0.5

    # Calculate errors (signed)
    transformer_errors = transformer_flat[valid] - true_flat[valid]
    xgb_errors = xgb_flat[valid] - true_flat[valid]

    # Subsample for violin plot (too many points is slow)
    max_points = 100000
    if len(transformer_errors) > max_points:
        idx = np.random.choice(len(transformer_errors), max_points, replace=False)
        transformer_errors = transformer_errors[idx]
        xgb_errors = xgb_errors[idx]
        print(f"  Subsampled to {max_points:,} points for violin plot")

    # Clip extreme outliers for better visualization
    clip_val = 200  # vehicles/5min
    transformer_errors_clipped = np.clip(transformer_errors, -clip_val, clip_val)
    xgb_errors_clipped = np.clip(xgb_errors, -clip_val, clip_val)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # Violin plot
    ax1 = axes[0]
    data_violin = [transformer_errors_clipped, xgb_errors_clipped]
    parts = ax1.violinplot(data_violin, positions=[1, 2], showmeans=True, showmedians=True)

    # Customize violin colors
    colors = ['#1f77b4', '#ff7f0e']
    for i, pc in enumerate(parts['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)

    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Zero Error')
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels(['STTransformer', 'XGBoost'])
    ax1.set_ylabel("Prediction Error (vehicles/5min)", fontweight="bold")
    ax1.set_title("Error Distribution (Violin Plot)", fontweight="bold", fontsize=14)
    ax1.legend()

    # Box plot
    ax2 = axes[1]
    bp = ax2.boxplot([transformer_errors_clipped, xgb_errors_clipped],
                      labels=['STTransformer', 'XGBoost'],
                      patch_artist=True,
                      showfliers=False)  # Hide outliers for cleaner plot

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Zero Error')
    ax2.set_ylabel("Prediction Error (vehicles/5min)", fontweight="bold")
    ax2.set_title("Error Distribution (Box Plot)", fontweight="bold", fontsize=14)
    ax2.legend()

    # Add statistics annotations
    stats_text = (
        f"STTransformer:\n"
        f"  Mean: {transformer_errors.mean():.2f}\n"
        f"  Std: {transformer_errors.std():.2f}\n"
        f"  Median: {np.median(transformer_errors):.2f}\n\n"
        f"XGBoost:\n"
        f"  Mean: {xgb_errors.mean():.2f}\n"
        f"  Std: {xgb_errors.std():.2f}\n"
        f"  Median: {np.median(xgb_errors):.2f}"
    )

    fig.text(0.98, 0.98, stats_text, transform=fig.transFigure, fontsize=10,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontfamily='monospace')

    fig.suptitle("Prediction Error Distribution Comparison", fontsize=15, fontweight="bold", y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved to {output_path}")

    # Print statistics
    print("\n  Error Statistics:")
    print(f"  {'Metric':<15} {'STTransformer':>15} {'XGBoost':>15}")
    print("  " + "-" * 47)
    print(f"  {'Mean':<15} {transformer_errors.mean():>15.2f} {xgb_errors.mean():>15.2f}")
    print(f"  {'Std':<15} {transformer_errors.std():>15.2f} {xgb_errors.std():>15.2f}")
    print(f"  {'Median':<15} {np.median(transformer_errors):>15.2f} {np.median(xgb_errors):>15.2f}")
    print(f"  {'MAE':<15} {np.abs(transformer_errors).mean():>15.2f} {np.abs(xgb_errors).mean():>15.2f}")


def main():
    parser = argparse.ArgumentParser(description="Model comparison visualization")
    parser.add_argument("--transformer-checkpoint", type=Path, required=True,
                        help="Path to STTransformer checkpoint (.safetensors)")
    parser.add_argument("--xgboost-checkpoint", type=Path, required=True,
                        help="Path to XGBoost checkpoint (.pkl)")
    parser.add_argument("--data-dir", type=Path, default=TENSORS_DIR,
                        help="Path to tensor data directory")
    parser.add_argument("--graph-dir", type=Path, default=ADJACENCY_DIR,
                        help="Path to adjacency matrix directory")
    parser.add_argument("--output-dir", type=Path, default=Path("comparison_figures"),
                        help="Output directory for figures")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda/cpu/mps)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for evaluation")
    args = parser.parse_args()

    # Setup
    args.output_dir.mkdir(exist_ok=True, parents=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(args.device)
    print(f"\nUsing device: {device}")

    # Load STTransformer
    print("\n" + "="*60)
    print("LOADING STTRANSFORMER")
    print("="*60)

    A_w = load_adjacency(args.graph_dir)
    n_sensors = A_w.shape[0]
    edge_index = A_w.nonzero(as_tuple=False).T.to(device)
    edge_weight = A_w[edge_index[0].cpu(), edge_index[1].cpu()].to(device)

    cfg = DEFAULT_MODEL_CONFIG
    transformer = STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=cfg.n_features,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_encoder_layers=cfg.n_encoder_layers,
        n_decoder_layers=cfg.n_decoder_layers,
    ).to(device)

    from safetensors.torch import load_file
    transformer.load_state_dict(load_file(args.transformer_checkpoint))
    transformer.eval()
    print(f"  Loaded ({transformer.count_parameters():,} parameters)")

    # Load XGBoost
    print("\n" + "="*60)
    print("LOADING XGBOOST")
    print("="*60)
    xgb_model = XGBoostPredictor(args.xgboost_checkpoint)
    print(f"  Loaded {len(xgb_model.models)} horizon models")

    # Load data
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)

    loaders = create_dataloaders(dir=args.data_dir, batch_size=args.batch_size, num_workers=0, mmap=True)
    test_loader = loaders["test"]

    # Load timestamps
    timestamps = np.load(args.data_dir / "test" / "timestamps.npy")
    print(f"  Test set: {len(test_loader):,} batches")
    print(f"  Timestamps shape: {timestamps.shape}")

    # Evaluate both models
    results = evaluate_models(transformer, xgb_model, test_loader, edge_index, edge_weight, timestamps, device)

    # Generate figures
    print("\n" + "="*60)
    print("GENERATING FIGURES")
    print("="*60)

    figure_predicted_vs_actual_comparison(
        results,
        args.output_dir / "fig1_predicted_vs_actual.png"
    )

    figure_error_by_hour(
        results,
        args.output_dir / "fig2_error_by_hour.png"
    )

    figure_xgboost_feature_importance(
        xgb_model,
        args.output_dir / "fig3_xgboost_importance.png"
    )

    figure_error_distribution(
        results,
        args.output_dir / "fig4_error_distribution.png"
    )

    print("\n" + "="*60)
    print(f"ALL FIGURES SAVED TO: {args.output_dir.absolute()}")
    print("="*60)
    print("\nFiles generated:")
    print("  - fig1_predicted_vs_actual.png  (scatter comparison)")
    print("  - fig2_error_by_hour.png        (MAE by hour)")
    print("  - fig3_xgboost_importance.png   (feature importance)")
    print("  - fig4_error_distribution.png   (violin/box plots)")


if __name__ == "__main__":
    main()
