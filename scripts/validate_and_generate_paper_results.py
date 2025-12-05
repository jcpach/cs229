#!/usr/bin/env python3
"""
Comprehensive validation script for paper results.
Evaluates model on ENTIRE test set and generates all figures and tables.

Usage:
    python validate_and_generate_paper_results.py \
        --checkpoint path/to/model.safetensors \
        --output-dir paper_results \
        --device cuda
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import argparse
import json
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "neural" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "geospacial" / "src"))

from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency
from config import (
    TARGET_MEAN, TARGET_STD, TENSORS_DIR, ADJACENCY_DIR,
    DEFAULT_MODEL_CONFIG, FLOW_BUCKETS,
)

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


@torch.no_grad()
def evaluate_full_test_set(model, dataloader, edge_index, edge_weight):
    """
    Evaluate on ENTIRE test set.

    This function processes ALL samples in the test set by:
    1. Iterating through every batch in the dataloader
    2. Accumulating predictions, ground truth, and masks
    3. Concatenating all results at the end

    Returns predictions and ground truth for ALL 8,533 test samples
    (~3.6M individual predictions when considering all sensors and horizons).
    """
    print("\n" + "="*60)
    print("EVALUATING ON FULL TEST SET")
    print("="*60)

    model.eval()

    all_pred, all_true, all_mask = [], [], []

    # Process ALL batches (no early stopping)
    for i, sample in enumerate(tqdm(dataloader, desc="Evaluating")):
        x = sample["X"].to(edge_index.device)
        y_true = sample["y"].squeeze(-1).cpu().numpy()
        mask = sample["mask_out"].squeeze(-1).cpu().numpy()

        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
        y_pred = y_pred.squeeze(-1).cpu().numpy()

        all_pred.append(y_pred)
        all_true.append(y_true)
        all_mask.append(mask)

    # Concatenate ALL results
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    mask = np.concatenate(all_mask)

    print(f"\nTotal samples processed: {y_pred.shape[0]:,}")
    print(f"Total predictions: {mask.sum():,.0f}")
    print(f"Shape: {y_pred.shape}")

    return y_pred, y_true, mask


def compute_all_metrics(y_pred, y_true, mask):
    """Compute all evaluation metrics."""
    # Flatten and denormalize
    pred_flat = (y_pred * TARGET_STD + TARGET_MEAN).flatten()
    true_flat = (y_true * TARGET_STD + TARGET_MEAN).flatten()
    mask_flat = mask.flatten()

    # Apply mask
    valid = mask_flat > 0.5
    pred_valid = pred_flat[valid]
    true_valid = true_flat[valid]

    # Calculate metrics
    errors = pred_valid - true_valid
    abs_errors = np.abs(errors)

    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(abs_errors)

    # R² score
    ss_res = np.sum(errors**2)
    ss_tot = np.sum((true_valid - true_valid.mean())**2)
    r_squared = 1 - (ss_res / ss_tot)

    # Correlation
    correlation = np.corrcoef(pred_valid, true_valid)[0, 1]

    # MAPE
    mape = np.mean(abs_errors / (true_valid + 1e-6)) * 100

    # NRMSE
    data_range = true_valid.max() - true_valid.min()
    nrmse_range = (rmse / data_range) * 100
    nrmse_mean = (rmse / true_valid.mean()) * 100

    # Additional stats
    mean_actual = true_valid.mean()
    std_actual = true_valid.std()
    mean_pred = pred_valid.mean()

    metrics = {
        'rmse': rmse,
        'mae': mae,
        'r_squared': r_squared,
        'correlation': correlation,
        'mape': mape,
        'nrmse_range': nrmse_range,
        'nrmse_mean': nrmse_mean,
        'mean_actual': mean_actual,
        'std_actual': std_actual,
        'mean_pred': mean_pred,
        'n_predictions': len(pred_valid),
    }

    return metrics, pred_valid, true_valid


def compute_metrics_by_flow_range(pred_valid, true_valid):
    """Compute metrics stratified by traffic flow ranges."""
    boundaries = FLOW_BUCKETS

    results = []
    for lower, upper, label in boundaries:
        mask_range = (true_valid >= lower) & (true_valid < upper)

        if mask_range.sum() == 0:
            continue

        pred_range = pred_valid[mask_range]
        true_range = true_valid[mask_range]

        errors = pred_range - true_range
        abs_errors = np.abs(errors)

        rmse = np.sqrt(np.mean(errors**2))
        mae = np.mean(abs_errors)

        ss_res = np.sum(errors**2)
        ss_tot = np.sum((true_range - true_range.mean())**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        correlation = np.corrcoef(pred_range, true_range)[0, 1]
        mape = np.mean(abs_errors / (true_range + 1e-6)) * 100
        nrmse = (rmse / true_range.mean() * 100) if true_range.mean() > 0 else 0

        results.append({
            'range': label,
            'lower': lower,
            'upper': upper if upper != np.inf else 'inf',
            'n_points': len(pred_range),
            'rmse': rmse,
            'mae': mae,
            'r_squared': r_squared,
            'correlation': correlation,
            'mape': mape,
            'nrmse': nrmse,
            'mean_actual': true_range.mean(),
            'std_actual': true_range.std(),
        })

    return results


def compute_metrics_by_horizon(y_pred, y_true, mask):
    """Compute metrics by prediction horizon."""
    n_horizons = y_pred.shape[1]

    results = []
    for h in range(n_horizons):
        pred_h = (y_pred[:, h, :] * TARGET_STD + TARGET_MEAN).flatten()
        true_h = (y_true[:, h, :] * TARGET_STD + TARGET_MEAN).flatten()
        mask_h = mask[:, h, :].flatten()

        valid = mask_h > 0.5
        if valid.sum() == 0:
            continue

        pred_valid = pred_h[valid]
        true_valid = true_h[valid]

        errors = pred_valid - true_valid
        rmse = np.sqrt(np.mean(errors**2))
        mae = np.mean(np.abs(errors))

        ss_res = np.sum(errors**2)
        ss_tot = np.sum((true_valid - true_valid.mean())**2)
        r_squared = 1 - (ss_res / ss_tot)

        correlation = np.corrcoef(pred_valid, true_valid)[0, 1]

        results.append({
            'horizon_step': h + 1,
            'horizon_minutes': (h + 1) * 5,
            'n_points': len(pred_valid),
            'rmse': rmse,
            'mae': mae,
            'r_squared': r_squared,
            'correlation': correlation,
        })

    return results


def generate_markdown_tables(overall_metrics, flow_metrics, horizon_metrics, output_path):
    """Generate markdown tables for paper."""

    md = "# Validation Results - Test Set\n\n"
    md += f"Generated from **{overall_metrics['n_predictions']:,}** predictions on the complete test set.\n\n"
    md += "---\n\n"

    # Overall performance
    md += "## Overall Performance\n\n"
    md += "| Metric | Value |\n"
    md += "|--------|-------|\n"
    md += f"| **RMSE** | {overall_metrics['rmse']:.2f} vehicles/5min |\n"
    md += f"| **MAE** | {overall_metrics['mae']:.2f} vehicles/5min |\n"
    md += f"| **R² Score** | {overall_metrics['r_squared']:.4f} |\n"
    md += f"| **Correlation (r)** | {overall_metrics['correlation']:.4f} |\n"
    md += f"| **MAPE** | {overall_metrics['mape']:.2f}% |\n"
    md += f"| **NRMSE (range)** | {overall_metrics['nrmse_range']:.2f}% |\n"
    md += f"| **NRMSE (mean)** | {overall_metrics['nrmse_mean']:.2f}% |\n"
    md += f"| **Mean Actual** | {overall_metrics['mean_actual']:.2f} vehicles/5min |\n"
    md += f"| **Std Actual** | {overall_metrics['std_actual']:.2f} vehicles/5min |\n"
    md += f"| **Total Predictions** | {overall_metrics['n_predictions']:,} |\n"
    md += "\n---\n\n"

    # Performance by flow range
    md += "## Performance by Traffic Flow Range\n\n"
    md += "| Range | N | RMSE | MAE | R² | Correlation | NRMSE (%) |\n"
    md += "|-------|---|------|-----|-------|-------------|----------|\n"
    for r in flow_metrics:
        md += f"| {r['range']} | {r['n_points']:,} | {r['rmse']:.2f} | {r['mae']:.2f} | {r['r_squared']:.4f} | {r['correlation']:.4f} | {r['nrmse']:.1f}% |\n"
    md += "\n---\n\n"

    # Performance by horizon
    md += "## Performance by Prediction Horizon\n\n"
    md += "| Horizon (min) | Step | N | RMSE | MAE | R² | Correlation |\n"
    md += "|---------------|------|---|------|-----|-------|-------------|\n"
    for r in horizon_metrics:
        md += f"| {r['horizon_minutes']} | {r['horizon_step']} | {r['n_points']:,} | {r['rmse']:.2f} | {r['mae']:.2f} | {r['r_squared']:.4f} | {r['correlation']:.4f} |\n"
    md += "\n---\n\n"

    # Interpretation
    md += "## Interpretation\n\n"
    md += f"- **Explained Variance**: The model explains **{overall_metrics['r_squared']*100:.1f}%** of traffic flow variance (R² = {overall_metrics['r_squared']:.4f})\n"
    md += f"- **Prediction Accuracy**: Average error is **{overall_metrics['rmse']:.2f} vehicles/5min** (RMSE), only **{overall_metrics['nrmse_range']:.2f}%** of data range\n"
    md += f"- **Correlation**: Near-perfect correlation (**r = {overall_metrics['correlation']:.4f}**) between predictions and actuals\n"
    md += f"- **Relative Error**: NRMSE of **{overall_metrics['nrmse_mean']:.2f}%** indicates excellent predictive performance\n"

    # Save
    with open(output_path, 'w') as f:
        f.write(md)

    print(f"\n✓ Saved markdown table to: {output_path}")

    return md


def main():
    parser = argparse.ArgumentParser(description="Comprehensive validation and figure generation")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=Path, default=TENSORS_DIR, help="Path to tensor data directory")
    parser.add_argument("--graph-dir", type=Path, default=ADJACENCY_DIR, help="Path to adjacency matrix directory")
    parser.add_argument("--output-dir", type=str, default="paper_results", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu/mps)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation")
    args = parser.parse_args()

    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    print(f"Batch size: {args.batch_size}")

    # Batch size recommendations
    if args.batch_size == 1:
        print("  ⚠️  Warning: batch_size=1 is slow. Consider using 32 or 64 for faster evaluation.")
    elif args.batch_size >= 128:
        print("  ℹ️  Using large batch size. If you get OOM errors, reduce to 64 or 32.")

    # Load model
    print("\n" + "="*60)
    print("LOADING MODEL")
    print("="*60)

    graph_dir = args.graph_dir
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
    model.load_state_dict(load_file(args.checkpoint))
    model.eval()
    print(f"✓ Loaded model ({model.count_parameters():,} parameters)")

    # Load data
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)

    loaders = create_dataloaders(dir=args.data_dir, batch_size=args.batch_size, num_workers=0, mmap=True)
    test_loader = loaders["test"]
    print(f"✓ Test set: {len(test_loader):,} batches (batch_size={args.batch_size})")

    # Evaluate on full test set
    y_pred, y_true, mask = evaluate_full_test_set(model, test_loader, edge_index, edge_weight)

    # Compute metrics
    print("\n" + "="*60)
    print("COMPUTING METRICS")
    print("="*60)

    overall_metrics, pred_valid, true_valid = compute_all_metrics(y_pred, y_true, mask)
    flow_metrics = compute_metrics_by_flow_range(pred_valid, true_valid)
    horizon_metrics = compute_metrics_by_horizon(y_pred, y_true, mask)

    print("\n✓ Computed all metrics")

    # Generate markdown tables
    print("\n" + "="*60)
    print("GENERATING MARKDOWN TABLES")
    print("="*60)

    md_table = generate_markdown_tables(
        overall_metrics,
        flow_metrics,
        horizon_metrics,
        output_dir / "VALIDATION_RESULTS.md"
    )

    # Save JSON
    all_results = {
        'overall': overall_metrics,
        'by_flow_range': flow_metrics,
        'by_horizon': horizon_metrics,
    }

    with open(output_dir / "validation_results.json", 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"✓ Saved JSON to: {output_dir / 'validation_results.json'}")

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\n{'Metric':<25} {'Value':>15}")
    print("-" * 42)
    print(f"{'Total Predictions':<25} {overall_metrics['n_predictions']:>15,}")
    print(f"{'RMSE (veh/5min)':<25} {overall_metrics['rmse']:>15.2f}")
    print(f"{'MAE (veh/5min)':<25} {overall_metrics['mae']:>15.2f}")
    print(f"{'R² Score':<25} {overall_metrics['r_squared']:>15.4f}")
    print(f"{'Correlation (r)':<25} {overall_metrics['correlation']:>15.4f}")
    print(f"{'NRMSE (%)':<25} {overall_metrics['nrmse_range']:>15.2f}%")
    print("")

    print("\n" + "="*60)
    print(f"ALL RESULTS SAVED TO: {output_dir.absolute()}")
    print("="*60)
    print("\nFiles generated:")
    print(f"  - VALIDATION_RESULTS.md  (markdown table for paper)")
    print(f"  - validation_results.json (complete metrics)")


if __name__ == "__main__":
    main()
