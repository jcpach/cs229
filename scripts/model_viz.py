"""
Simple, useful visualizations for traffic prediction model.

Visualizations:
1. timeseries         - Actual vs Predicted line chart for specific sensors
2. error-map          - Errors on map as road network
3. error-stats        - Bar charts: error by freeway, sensor type, horizon
4. snapshot           - Traffic state: predicted vs actual side-by-side
5. embedding-map      - Learned spatial representations as road colors
6. gradient-map       - Which roads most influence predictions (saliency)
7. traffic            - Traffic snapshot visualization
8. attention-map      - Which sensors the model attends to for a target sensor
9. temporal-dynamics  - Rush hour patterns and seasonality analysis
10. traffic-animation - Animated heatmap of traffic over time

Usage:
    python model_viz.py --checkpoint model.safetensors --viz error-map
    python model_viz.py --checkpoint model.safetensors --viz attention-map --target-sensor 500
    python model_viz.py --checkpoint model.safetensors --viz temporal-dynamics --n-batches 100
"""

import torch
import numpy as np
import pandas as pd
import folium
from folium.plugins import DualMap, HeatMapWithTime
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib
from sklearn.decomposition import PCA
from pathlib import Path
import argparse
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "neural" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "geospacial" / "src"))

from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency
from config import TENSORS_DIR, ADJACENCY_DIR, DEFAULT_MODEL_CONFIG, HOUR_SIN_IDX, HOUR_COS_IDX

MAP_TILES = "cartodbpositron"


# ============================================================================
# Helper: Get predictions
# ============================================================================


@torch.no_grad()
def get_predictions(model, dataloader, edge_index, edge_weight, n_batches=10):
    """Get predictions for multiple batches."""
    model.eval()

    all_pred, all_true, all_mask = [], [], []

    for i, sample in enumerate(dataloader):
        if i >= n_batches:
            break

        x = sample["X"].to(edge_index.device)
        y_true = sample["y"].squeeze(-1).cpu().numpy()
        mask = sample["mask_out"].squeeze(-1).cpu().numpy()

        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
        y_pred = y_pred.squeeze(-1).cpu().numpy()

        all_pred.append(y_pred)
        all_true.append(y_true)
        all_mask.append(mask)

    return np.concatenate(all_pred), np.concatenate(all_true), np.concatenate(all_mask)


# ============================================================================
# 1. TIME SERIES - Actual vs Predicted for specific sensors
# ============================================================================


def visualize_timeseries(
    model,
    dataloader,
    edge_index,
    edge_weight,
    vertices,
    sensor_ids,
    n_batches=5,
    output_path=None,
):
    """Plot actual vs predicted time series for specific sensors."""
    print(f"\n[Time Series] Plotting sensors: {sensor_ids}")

    y_pred, y_true, mask = get_predictions(
        model, dataloader, edge_index, edge_weight, n_batches
    )

    n_sensors = len(sensor_ids)
    fig, axes = plt.subplots(n_sensors, 1, figsize=(14, 3 * n_sensors), sharex=True)
    if n_sensors == 1:
        axes = [axes]

    # Concatenate batches for continuous time series
    T_out = y_pred.shape[1]

    for ax, sensor_id in zip(axes, sensor_ids):
        # Extract time series for this sensor
        pred_series = y_pred[:, :, sensor_id].flatten()
        true_series = y_true[:, :, sensor_id].flatten()
        mask_series = mask[:, :, sensor_id].flatten()

        # Create time axis (in minutes)
        time_mins = np.arange(len(pred_series)) * 5

        # Mask invalid points
        pred_series = np.where(mask_series > 0.5, pred_series, np.nan)
        true_series = np.where(mask_series > 0.5, true_series, np.nan)

        # Plot
        ax.plot(time_mins, true_series, "b-", label="Actual", linewidth=1.5, alpha=0.8)
        ax.plot(
            time_mins, pred_series, "r--", label="Predicted", linewidth=1.5, alpha=0.8
        )

        # Compute error
        valid = mask_series > 0.5
        mae = np.nanmean(np.abs(pred_series - true_series))
        corr = (
            np.corrcoef(pred_series[valid], true_series[valid])[0, 1]
            if valid.sum() > 10
            else 0
        )

        # Get sensor info
        sensor_info = vertices.iloc[sensor_id]
        ax.set_ylabel("Normalized Flow")
        ax.set_title(
            f"Sensor {sensor_id} (Fwy {sensor_info['Fwy']}, {sensor_info['Type']}) — MAE: {mae:.4f}, Corr: {corr:.3f}"
        )
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (minutes)")
    plt.suptitle(
        "Actual vs Predicted Traffic Flow", fontsize=14, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    if output_path:
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        print(f"  Saved to {output_path}")

    plt.show()
    return fig


# ============================================================================
# 2. ERROR MAP - Errors on map as road lines
# ============================================================================


def visualize_error_map(
    model, dataloader, edge_index, edge_weight, vertices, n_batches=10, output_path=None
):
    """Map showing prediction errors as colored road segments."""
    print(f"\n[Error Map] Computing errors over {n_batches} batches...")

    y_pred, y_true, mask = get_predictions(
        model, dataloader, edge_index, edge_weight, n_batches
    )

    # Compute MAE per sensor
    errors = np.abs(y_pred - y_true)
    errors = np.where(mask > 0.5, errors, np.nan)
    mae_per_sensor = np.nanmean(errors, axis=(0, 1))
    mae_by_horizon = np.nanmean(errors, axis=0)

    # Normalize for coloring
    valid_mae = mae_per_sensor[~np.isnan(mae_per_sensor)]
    vmin, vmax = np.percentile(valid_mae, [5, 95])
    mae_norm = np.clip((mae_per_sensor - vmin) / (vmax - vmin + 1e-8), 0, 1)

    # Create map
    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles=MAP_TILES)

    # Get coordinates
    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    # Color scale: Green (good) -> Yellow -> Red (bad)
    cmap = matplotlib.colormaps.get_cmap("RdYlGn_r")

    # Draw edges as road segments, colored by average error of endpoints
    edge_idx_np = edge_index.cpu().numpy()

    print(f"  Drawing {edge_idx_np.shape[1]} road segments...")

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        # Average error of the two endpoints
        src_err = mae_norm[src] if not np.isnan(mae_per_sensor[src]) else 0.5
        dst_err = mae_norm[dst] if not np.isnan(mae_per_sensor[dst]) else 0.5
        avg_err = (src_err + dst_err) / 2

        rgba = cmap(float(avg_err))
        color = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        src_coord = coords[src]
        dst_coord = coords[dst]

        # Popup with info about both sensors
        src_mae = float(mae_per_sensor[src]) if not np.isnan(mae_per_sensor[src]) else 0
        dst_mae = float(mae_per_sensor[dst]) if not np.isnan(mae_per_sensor[dst]) else 0

        popup_html = f"""
        <div style="font-family:Arial;font-size:11px;">
            <b>Segment {src} → {dst}</b><br>
            Sensor {src}: MAE {src_mae:.4f}<br>
            Sensor {dst}: MAE {dst_mae:.4f}
        </div>
        """

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=4,
            color=color,
            opacity=0.9,
            popup=folium.Popup(popup_html, max_width=200),
        ).add_to(m)

    # Stats for legend
    overall_mae = float(np.nanmean(mae_per_sensor))

    vertices["mae"] = mae_per_sensor
    fwy_stats = (
        vertices.groupby("Fwy")["mae"].agg(["mean", "count"]).sort_values("mean")
    )
    best_fwy = fwy_stats.head(3)
    worst_fwy = fwy_stats.tail(3).iloc[::-1]

    legend_html = f"""
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:220px;border:1px solid #ddd;">
        <b style="font-size:13px;">Prediction Errors</b><br>
        <span style="font-size:10px;color:#666;">Click road segments for details</span><br><br>
        
        <div style="display:flex;align-items:center;margin-bottom:5px;">
            <div style="width:120px;height:12px;background:linear-gradient(to right,#1a9641,#ffffbf,#d7191c);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;width:120px;font-size:9px;color:#666;">
            <span>Low Error</span><span>High Error</span>
        </div>
        
        <hr style="margin:10px 0;border:none;border-top:1px solid #eee;">
        <b>Overall MAE: {overall_mae:.4f}</b><br><br>
        
        <b style="color:#1a9641;">✓ Best Freeways:</b><br>
        <span style="font-size:11px;color:#333;">
        {"<br>".join([f"Fwy {int(fwy)}: {row['mean']:.4f}" for fwy, row in best_fwy.iterrows()])}
        </span><br><br>
        
        <b style="color:#d7191c;">✗ Hardest Freeways:</b><br>
        <span style="font-size:11px;color:#333;">
        {"<br>".join([f"Fwy {int(fwy)}: {row['mean']:.4f}" for fwy, row in worst_fwy.iterrows()])}
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# 3. ERROR STATS - Bar charts breakdown
# ============================================================================


def visualize_error_stats(
    model, dataloader, edge_index, edge_weight, vertices, n_batches=10, output_path=None
):
    """Bar charts showing error breakdown by freeway, type, and horizon."""
    print(f"\n[Error Stats] Computing statistics...")

    y_pred, y_true, mask = get_predictions(
        model, dataloader, edge_index, edge_weight, n_batches
    )

    errors = np.abs(y_pred - y_true)
    errors = np.where(mask > 0.5, errors, np.nan)

    mae_per_sensor = np.nanmean(errors, axis=(0, 1))
    mae_by_horizon = np.nanmean(errors, axis=(0, 2))  # (T_out,)

    vertices["mae"] = mae_per_sensor

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Error by Horizon
    ax = axes[0]
    horizons = [(t + 1) * 5 for t in range(len(mae_by_horizon))]
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(horizons)))
    bars = ax.bar(horizons, mae_by_horizon, color=colors, edgecolor="white")
    ax.set_xlabel("Prediction Horizon (minutes)")
    ax.set_ylabel("MAE")
    ax.set_title("Error by Prediction Horizon", fontweight="bold")
    ax.set_xticks(horizons)
    # Add values on bars
    for bar, val in zip(bars, mae_by_horizon):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # 2. Error by Sensor Type
    ax = axes[1]
    type_mae = vertices.groupby("Type")["mae"].mean().sort_values()
    colors = ["#2ecc71" if t in ["ML", "HV"] else "#e74c3c" for t in type_mae.index]
    bars = ax.barh(type_mae.index, type_mae.values, color=colors, edgecolor="white")
    ax.set_xlabel("MAE")
    ax.set_title("Error by Sensor Type", fontweight="bold")
    for bar, val in zip(bars, type_mae.values):
        ax.text(
            val + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            ha="left",
            va="center",
            fontsize=9,
        )

    # 3. Error by Freeway (top 15)
    ax = axes[2]
    fwy_mae = (
        vertices.groupby("Fwy")["mae"].mean().sort_values(ascending=False).head(15)
    )
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(fwy_mae)))
    bars = ax.barh(
        [f"Fwy {int(f)}" for f in fwy_mae.index],
        fwy_mae.values,
        color=colors,
        edgecolor="white",
    )
    ax.set_xlabel("MAE")
    ax.set_title("Error by Freeway (Worst 15)", fontweight="bold")
    ax.invert_yaxis()

    plt.suptitle("Prediction Error Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if output_path:
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        print(f"  Saved to {output_path}")

    plt.show()

    # Print summary
    print("\n  Summary:")
    print(f"    Overall MAE: {np.nanmean(mae_per_sensor):.4f}")
    print(
        f"    MAE range: {np.nanmin(mae_per_sensor):.4f} - {np.nanmax(mae_per_sensor):.4f}"
    )
    print(f"    Best sensor type: {type_mae.index[0]} ({type_mae.values[0]:.4f})")
    print(f"    Worst sensor type: {type_mae.index[-1]} ({type_mae.values[-1]:.4f})")

    return fig


# ============================================================================
# 4. SNAPSHOT - Side-by-side actual vs predicted as road network
# ============================================================================


def visualize_snapshot(
    model, sample, edge_index, edge_weight, vertices, horizon=5, output_path=None
):
    """Dual map: actual (left) vs predicted (right) as road network lines."""
    print(f"\n[Snapshot] Creating comparison at +{(horizon + 1) * 5} minutes...")

    model.eval()
    x = sample["X"].to(edge_index.device)

    with torch.no_grad():
        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)

    y_pred = y_pred.squeeze(-1)[0, horizon].cpu().numpy()
    y_true = sample["y"].squeeze(-1)[0, horizon].cpu().numpy()
    mask = sample["mask_out"].squeeze(-1)[0, horizon].cpu().numpy()

    valid = mask > 0.5

    # Normalize to same scale
    all_vals = np.concatenate([y_pred[valid], y_true[valid]])
    vmin, vmax = np.percentile(all_vals, [2, 98])

    def normalize(x):
        return np.clip((x - vmin) / (vmax - vmin + 1e-8), 0, 1)

    pred_norm = normalize(y_pred)
    true_norm = normalize(y_true)

    # Create dual map
    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    m = DualMap(location=[center_lat, center_lon], zoom_start=10, tiles=MAP_TILES)

    # Get coordinates
    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    # Color: green (low traffic) -> yellow -> red (high traffic)
    cmap = matplotlib.colormaps.get_cmap("RdYlGn_r")

    # Draw road segments
    edge_idx_np = edge_index.cpu().numpy()

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        if not valid[src] or not valid[dst]:
            continue

        src_coord = coords[src]
        dst_coord = coords[dst]

        # Actual (left map) - average of endpoints
        true_avg = (float(true_norm[src]) + float(true_norm[dst])) / 2
        rgba = cmap(true_avg)
        color_true = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=4,
            color=color_true,
            opacity=0.9,
        ).add_to(m.m1)

        # Predicted (right map)
        pred_avg = (float(pred_norm[src]) + float(pred_norm[dst])) / 2
        rgba = cmap(pred_avg)
        color_pred = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=4,
            color=color_pred,
            opacity=0.9,
        ).add_to(m.m2)

    # Stats
    mae = float(np.mean(np.abs(y_pred[valid] - y_true[valid])))
    corr = float(np.corrcoef(y_pred[valid], y_true[valid])[0, 1])

    legend_html = f"""
    <div style="position:fixed;top:20px;left:50%;transform:translateX(-50%);z-index:1000;background:white;padding:12px 20px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);text-align:center;border:1px solid #ddd;">
        <b>Traffic Flow at +{(horizon + 1) * 5} minutes</b><br>
        <span style="font-size:12px;color:#666;">← Actual &nbsp;&nbsp;|&nbsp;&nbsp; Predicted →</span><br><br>
        <div style="display:flex;justify-content:center;align-items:center;gap:10px;">
            <div style="width:100px;height:10px;background:linear-gradient(to right,#1a9641,#ffffbf,#d7191c);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="font-size:9px;color:#666;">Low ←→ High Traffic</div>
        <br>
        <span style="font-size:11px;color:#333;">MAE: {mae:.4f} &nbsp;|&nbsp; Correlation: {corr:.3f}</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")
        print(f"  MAE: {mae:.4f}, Correlation: {corr:.3f}")

    return m


# ============================================================================
# 5. EMBEDDING MAP - Visualize learned spatial representations
# ============================================================================


@torch.no_grad()
def extract_embeddings(model, x, edge_index, edge_weight):
    """Extract learned sensor embeddings."""
    model.eval()
    B, T, S, F = x.shape

    edge_attr = edge_weight.unsqueeze(-1) if edge_weight.dim() == 1 else edge_weight

    h = model.input_norm(model.input_proj(x))
    h = h + model.spatial_emb.weight.view(1, 1, S, -1)
    h = h + model.temporal_emb.weight[:T].view(1, T, 1, -1)

    for layer in model.encoder:
        h = layer(h, edge_index, edge_attr)

    h = model.encoder_norm(h)
    embeddings = h[0].mean(dim=0).cpu().numpy()  # (S, D)
    return embeddings


def visualize_embedding_map(
    model, x, edge_index, edge_weight, vertices, output_path=None
):
    """Visualize learned embeddings as road colors using PCA to RGB."""
    print("\n[Embedding Map] Extracting learned representations...")

    embeddings = extract_embeddings(model, x, edge_index, edge_weight)

    # Use PCA to reduce to 3 components (RGB)
    pca = PCA(n_components=3)
    emb_3d = pca.fit_transform(embeddings)

    # Normalize each component to [0, 1] for RGB
    emb_rgb = np.zeros_like(emb_3d)
    for i in range(3):
        col = emb_3d[:, i]
        emb_rgb[:, i] = (col - col.min()) / (col.max() - col.min() + 1e-8)

    print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    # Create map
    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles=MAP_TILES)

    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    edge_idx_np = edge_index.cpu().numpy()

    print(f"  Drawing {edge_idx_np.shape[1]} road segments...")

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        # Average RGB of endpoints
        rgb = (emb_rgb[src] + emb_rgb[dst]) / 2
        r, g, b = int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
        color = f"#{r:02x}{g:02x}{b:02x}"

        src_coord = coords[src]
        dst_coord = coords[dst]

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=4,
            color=color,
            opacity=0.9,
        ).add_to(m)

    legend_html = f"""
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:250px;border:1px solid #ddd;">
        <b style="font-size:13px;">Learned Spatial Embeddings</b><br>
        <span style="font-size:10px;color:#666;">PCA projection to RGB colors</span><br><br>
        
        <div style="font-size:11px;color:#333;">
        Similar colors = similar learned representations<br><br>
        The model groups roads by:<br>
        • Traffic patterns<br>
        • Network position<br>
        • Flow characteristics
        </div>
        
        <hr style="margin:10px 0;border:none;border-top:1px solid #eee;">
        <span style="font-size:10px;color:#666;">
        Variance explained: {pca.explained_variance_ratio_.sum():.1%}
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# 6. GRADIENT MAP - Which roads influence predictions most?
# ============================================================================


def compute_gradient_importance(model, x, edge_index, edge_weight, target_sensor=None):
    """Compute gradient-based importance for all sensors."""
    model.eval()
    x_input = x.clone().requires_grad_(True)

    y_pred = model(x_input, edge_index=edge_index, edge_weight=edge_weight)

    if target_sensor is not None:
        # Gradient w.r.t. specific sensor prediction
        loss = y_pred[0, :, target_sensor, 0].sum()
    else:
        # Gradient w.r.t. all predictions
        loss = y_pred.sum()

    loss.backward()

    # Importance = gradient magnitude per sensor
    importance = x_input.grad[0].abs().sum(dim=(0, 2)).cpu().numpy()  # (S,)
    return importance


def compute_attention_importance(
    model, x, edge_index, edge_weight, target_sensor=None, max_hops=20
):
    """
    Compute attention-based importance for all sensors.
    Uses actual attention weights from the model (spatial, temporal, and cross-attention).
    For target_sensor, propagates attention backwards through the graph.

    Returns:
        importance: Combined importance scores
        spatial_importance: Spatial attention only
        temporal_importance: Temporal attention only
        cross_importance: Cross-attention only
    """
    model.eval()

    with torch.no_grad():
        _, attn_dict = model(
            x,
            edge_index=edge_index,
            edge_weight=edge_weight,
            return_attention_weights=True,
        )

    n_sensors = x.shape[2]
    T_in = x.shape[1]

    # We'll compute importance from multiple attention sources
    spatial_importance = np.zeros(n_sensors)
    temporal_importance = np.zeros(n_sensors)

    # Extract edge_index as numpy for easy lookup
    edge_idx_np = edge_index.cpu().numpy()

    # ========================================================================
    # 1. SPATIAL ATTENTION (GAT) - Aggregate from all encoder layers
    # ========================================================================
    all_spatial_attn = []
    for layer_attn in attn_dict["encoder"]:
        spatial_attn = layer_attn["spatial"]  # (B, T, E)
        # Average over batch and time: (E,)
        spatial_attn_avg = spatial_attn.mean(dim=(0, 1)).cpu().numpy()
        all_spatial_attn.append(spatial_attn_avg)

    # Average across layers
    spatial_attn_avg = np.mean(all_spatial_attn, axis=0)

    # ========================================================================
    # 2. TEMPORAL ATTENTION - Aggregate from all encoder layers
    # ========================================================================
    # Temporal attention shows which timesteps are important for each sensor
    # temporal_attn: (B, S, T, T) - for each sensor, attention from T->T timesteps
    for layer_attn in attn_dict["encoder"]:
        temporal_attn = layer_attn["temporal"]  # (B, S, T, T)
        # Average over batch: (S, T, T)
        temporal_attn_avg = temporal_attn.mean(dim=0).cpu().numpy()

        # For each sensor, compute how much it attends to information
        # We'll use the mean attention it gives to recent timesteps (last 25%)
        recent_timesteps = max(1, T_in // 4)
        for s in range(n_sensors):
            # How much does this sensor attend to recent history?
            # Higher attention to recent timesteps = more important for predictions
            recent_attn = temporal_attn_avg[s, :, -recent_timesteps:].mean()
            temporal_importance[s] += recent_attn

    # Normalize temporal importance
    temporal_importance = temporal_importance / len(attn_dict["encoder"])

    # ========================================================================
    # 3. CROSS-ATTENTION - From decoder (how decoder attends to encoder)
    # ========================================================================
    cross_importance = np.zeros(n_sensors)
    for layer_attn in attn_dict["decoder"]:
        cross_attn = layer_attn["cross"]  # (B, S, T_dec, T_enc)
        # Average over batch and decoder timesteps: (S, T_enc)
        cross_attn_avg = cross_attn.mean(dim=(0, 2)).cpu().numpy()

        # For each sensor, how much does the decoder attend to its encoder output?
        for s in range(n_sensors):
            # Mean attention to this sensor's encoder timesteps
            cross_importance[s] += cross_attn_avg[s].mean()

    # Normalize cross-attention importance
    if len(attn_dict["decoder"]) > 0:
        cross_importance = cross_importance / len(attn_dict["decoder"])

    # ========================================================================
    # Combine all attention types
    # ========================================================================
    if target_sensor is not None:
        # For target-specific analysis, propagate spatial attention backwards
        # and weight by temporal and cross-attention
        from collections import defaultdict

        incoming_edges = defaultdict(list)  # dst -> [(src, attn_weight, edge_idx)]

        for e in range(edge_idx_np.shape[1]):
            src, dst = edge_idx_np[0, e], edge_idx_np[1, e]
            incoming_edges[dst].append((src, spatial_attn_avg[e], e))

        # Propagate spatial attention backwards from target sensor
        visited = set()
        current_importance = {target_sensor: 1.0}

        for hop in range(max_hops):
            next_importance = {}

            for node, node_imp in current_importance.items():
                if node in visited:
                    continue
                visited.add(node)

                # Combine spatial propagation with temporal and cross-attention
                # Spatial importance (propagated) + temporal importance (sensor's own) + cross-attention
                combined = (
                    node_imp * 0.6 +  # Spatial (highest weight - shows graph structure)
                    temporal_importance[node] * 0.25 +  # Temporal (medium weight)
                    cross_importance[node] * 0.15  # Cross-attention (lower weight)
                )
                spatial_importance[node] += combined

                # Propagate backwards to incoming neighbors
                for src, attn_weight, _ in incoming_edges[node]:
                    # Importance flows backwards weighted by attention
                    src_imp = node_imp * attn_weight
                    if src in next_importance:
                        next_importance[src] += src_imp
                    else:
                        next_importance[src] = src_imp

            current_importance = next_importance

            if not current_importance:
                break

        importance = spatial_importance

    else:
        # Global importance: combine all attention types equally
        for e in range(edge_idx_np.shape[1]):
            src, dst = edge_idx_np[0, e], edge_idx_np[1, e]
            attn = spatial_attn_avg[e]
            spatial_importance[src] += attn
            spatial_importance[dst] += attn * 0.5

        # Combine with equal weighting
        importance = (
            spatial_importance * 0.5 +
            temporal_importance * 0.3 +
            cross_importance * 0.2
        )

    return importance, spatial_importance, temporal_importance, cross_importance


def visualize_gradient_map(
    model, x, edge_index, edge_weight, vertices, target_sensor=None, output_path=None
):
    """Visualize which roads most influence predictions using attention weights."""
    target_str = f"sensor {target_sensor}" if target_sensor else "all sensors"
    print(f"\n[Attention Map] Computing importance for {target_str}...")

    importance = compute_attention_importance(
        model, x, edge_index, edge_weight, target_sensor
    )

    # Normalize
    imp_norm = importance / (importance.max() + 1e-8)

    # Create map
    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    if target_sensor is not None:
        center_lat = float(vertices.iloc[target_sensor]["Latitude"])
        center_lon = float(vertices.iloc[target_sensor]["Longitude"])
        zoom = 12
    else:
        zoom = 10

    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles=MAP_TILES)

    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    # Color scale: white (low) -> orange -> red (high importance)
    cmap = matplotlib.colormaps.get_cmap("YlOrRd")

    edge_idx_np = edge_index.cpu().numpy()

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        avg_imp = (float(imp_norm[src]) + float(imp_norm[dst])) / 2

        rgba = cmap(avg_imp)
        color = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        src_coord = coords[src]
        dst_coord = coords[dst]

        # Thicker lines for more important roads
        weight = 2 + avg_imp * 4

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=weight,
            color=color,
            opacity=0.9,
        ).add_to(m)

    # Mark target sensor if specified
    if target_sensor is not None:
        target_coord = coords[target_sensor]
        folium.Marker(
            location=target_coord,
            popup=f"Target: Sensor {target_sensor}",
            icon=folium.Icon(color="red", icon="star"),
        ).add_to(m)

    title = (
        f"Input Importance for Sensor {target_sensor}"
        if target_sensor
        else "Overall Input Importance"
    )

    legend_html = f"""
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:220px;border:1px solid #ddd;">
        <b style="font-size:13px;">{title}</b><br>
        <span style="font-size:10px;color:#666;">Attention-based importance</span><br><br>

        <div style="display:flex;align-items:center;margin-bottom:5px;">
            <div style="width:120px;height:12px;background:linear-gradient(to right,#ffffcc,#fd8d3c,#bd0026);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;width:120px;font-size:9px;color:#666;">
            <span>Low</span><span>High Importance</span>
        </div>

        <hr style="margin:10px 0;border:none;border-top:1px solid #eee;">
        <span style="font-size:11px;color:#333;">
        Brighter/thicker roads contribute<br>more to predictions<br>
        (Based on GAT spatial attention)
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# 7. TRAFFIC SNAPSHOT - Show actual traffic state
# ============================================================================


def visualize_traffic_snapshot(
    sample, edge_index, vertices, horizon=0, which="input", output_path=None
):
    """Visualize traffic state (input or output) as road colors."""

    if which == "input":
        # Use input data (last timestep)
        data = (
            sample["X"].squeeze(0)[-1, :, 0].cpu().numpy()
        )  # Last input timestep, flow feature
        title = "Input Traffic (Last Timestep)"
    else:
        # Use target data
        data = sample["y"].squeeze(0).squeeze(-1)[horizon].cpu().numpy()
        title = f"Ground Truth Traffic (+{(horizon + 1) * 5} min)"

    print(f"\n[Traffic Snapshot] {title}")

    # Normalize
    data_norm = (data - data.min()) / (data.max() - data.min() + 1e-8)

    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles=MAP_TILES)

    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    cmap = matplotlib.colormaps.get_cmap("RdYlGn_r")  # Green=low, Red=high traffic

    edge_idx_np = edge_index.cpu().numpy()

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        avg_val = (float(data_norm[src]) + float(data_norm[dst])) / 2

        rgba = cmap(avg_val)
        color = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        folium.PolyLine(
            locations=[coords[src], coords[dst]],
            weight=4,
            color=color,
            opacity=0.9,
        ).add_to(m)

    legend_html = f"""
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:200px;border:1px solid #ddd;">
        <b style="font-size:13px;">{title}</b><br><br>
        
        <div style="display:flex;align-items:center;margin-bottom:5px;">
            <div style="width:120px;height:12px;background:linear-gradient(to right,#1a9641,#ffffbf,#d7191c);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;width:120px;font-size:9px;color:#666;">
            <span>Low Flow</span><span>High Flow</span>
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# 8. ATTENTION MAP - Which sensors influence predictions?
# ============================================================================


def get_multi_hop_neighbors(
    edge_index, target_sensor, max_hops=20, direction="backward"
):
    """
    Get neighbors at each hop distance from target sensor.

    Args:
        edge_index: Graph edges (2, E)
        target_sensor: Target sensor ID
        max_hops: Maximum number of hops
        direction: 'backward' (incoming edges, for influence) or 'forward' (outgoing edges)

    Returns:
        Dict mapping hop distance to set of sensor IDs at that distance
    """
    edge_idx_np = edge_index.cpu().numpy()

    # Build adjacency list based on direction
    adj = defaultdict(set)
    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])
        if direction == "backward":
            # For influence analysis, we want incoming edges (dst -> src)
            # i.e., which nodes point TO each node
            adj[dst].add(src)
        elif direction == "forward":
            # Normal direction (src -> dst)
            adj[src].add(dst)
        else:
            raise ValueError(f"Invalid direction: {direction}")

    hop_neighbors = {0: {target_sensor}}
    visited = {target_sensor}

    for hop in range(1, max_hops + 1):
        hop_neighbors[hop] = set()
        for node in hop_neighbors[hop - 1]:
            for neighbor in adj[node]:
                if neighbor not in visited:
                    hop_neighbors[hop].add(neighbor)
                    visited.add(neighbor)

    return hop_neighbors


def visualize_attention_map(
    model,
    x,
    edge_index,
    edge_weight,
    vertices,
    target_sensor,
    max_hops=20,
    output_path=None,
):
    """
    Visualize which sensors the model attends to when predicting a target sensor.
    Shows multi-hop influence with color-coded importance.
    """
    print(f"\n[Attention Map] Analyzing attention for sensor {target_sensor}...")

    # Compute importance scores via attention weights
    importance, spatial_imp, temporal_imp, cross_imp = compute_attention_importance(
        model, x, edge_index, edge_weight, target_sensor, max_hops=max_hops
    )

    # Normalize importance
    imp_norm = importance / (importance.max() + 1e-8)
    temporal_norm = temporal_imp / (temporal_imp.max() + 1e-8)
    cross_norm = cross_imp / (cross_imp.max() + 1e-8)

    # Get multi-hop neighbors (backward direction for influence analysis)
    hop_neighbors = get_multi_hop_neighbors(
        edge_index, target_sensor, max_hops, direction="backward"
    )

    # First, identify which sensors are in our neighborhood
    relevant_nodes = set()
    for hop in range(1, max_hops + 1):
        relevant_nodes.update(hop_neighbors[hop])
    relevant_nodes.add(target_sensor)

    # Print statistics
    non_zero_importance = np.sum(importance > 1e-6)
    print(f"  Sensors with non-zero attention: {non_zero_importance}")
    print(f"  Total attention sum: {importance.sum():.6f}")
    print(f"  Neighborhood size: {len(relevant_nodes)} sensors")

    # Print top influential sensors
    top_k = 15
    top_sensors = np.argsort(importance)[-top_k:][::-1]
    print(f"\n  Top {top_k} most influential sensors for sensor {target_sensor}:")
    for i, s in enumerate(top_sensors):
        sensor_info = vertices.iloc[s]
        # Find hop distance if in neighborhood
        hop_dist = "N/A"
        for hop, nodes in hop_neighbors.items():
            if s in nodes:
                hop_dist = hop
                break
        print(
            f"    {i + 1}. Sensor {s} (Fwy {sensor_info['Fwy']}, {sensor_info['Type']}) "
            f"- Importance: {importance[s]:.9f}, Hop: {hop_dist}"
        )

    # Create map centered on target
    target_lat = float(vertices.iloc[target_sensor]["Latitude"])
    target_lon = float(vertices.iloc[target_sensor]["Longitude"])

    # Adjust zoom based on neighborhood size
    zoom_level = 11 if len(relevant_nodes) > 50 else 12

    m = folium.Map(location=[target_lat, target_lon], zoom_start=zoom_level, tiles=MAP_TILES)

    coords = {
        int(i): (float(row["Latitude"]), float(row["Longitude"]))
        for i, row in vertices.iterrows()
    }

    # Color scheme for hops
    hop_colors = {
        1: "#e74c3c",  # Red - 1 hop
        2: "#f39c12",  # Orange - 2 hops
        3: "#3498db",  # Blue - 3 hops
    }

    # Draw edges, colored by hop distance
    edge_idx_np = edge_index.cpu().numpy()

    # Draw all edges in the neighborhood
    edges_drawn = 0
    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        # Draw edges that connect to the neighborhood
        if src not in relevant_nodes and dst not in relevant_nodes:
            continue

        src_coord = coords[src]
        dst_coord = coords[dst]

        # Determine hop distance and importance
        src_hop = None
        dst_hop = None
        for h in range(max_hops + 1):
            if src in hop_neighbors.get(h, set()):
                src_hop = h
            if dst in hop_neighbors.get(h, set()):
                dst_hop = h

        # Use the minimum hop distance for coloring
        hop_dist = min(src_hop if src_hop is not None else 999, dst_hop if dst_hop is not None else 999)

        if hop_dist == 999:
            continue

        # Weight by importance
        avg_imp = (float(imp_norm[src]) + float(imp_norm[dst])) / 2

        # Use hop colors, but show all edges with at least some transparency
        if hop_dist == 0:
            color = "#8b0000"  # Dark red for target sensor
            weight = 4
            opacity = 0.9
        else:
            color = hop_colors.get(hop_dist, "#95a5a6")
            # Make edges more visible even with low importance
            weight = 2 + avg_imp * 8
            opacity = max(0.2, 0.3 + avg_imp * 0.7)

        folium.PolyLine(
            locations=[src_coord, dst_coord],
            weight=weight,
            color=color,
            opacity=opacity,
        ).add_to(m)
        edges_drawn += 1

    print(f"  Drew {edges_drawn} edges in the neighborhood")

    # ========================================================================
    # Find and visualize DISCONNECTED sensors with high attention
    # ========================================================================
    # These are sensors with high importance but not in the spatial neighborhood
    # Focus on temporal and cross-attention specifically (non-spatial patterns)
    n_sensors = len(importance)
    disconnected_sensors = []
    for s in range(n_sensors):
        if s == target_sensor or s in relevant_nodes:
            continue  # Skip sensors already in neighborhood

        # Look for high temporal or cross-attention (non-spatial patterns)
        temp_attn = float(temporal_norm[s])
        cross_attn = float(cross_norm[s])

        # Sensor is "disconnected" if it has high temporal/cross-attention but low spatial
        if temp_attn > 0.3 or cross_attn > 0.3:
            disconnected_sensors.append((s, importance[s], imp_norm[s], temp_attn, cross_attn))

    # Sort by importance
    disconnected_sensors.sort(key=lambda x: x[1], reverse=True)

    print(f"  Found {len(disconnected_sensors)} disconnected sensors with high temporal/cross-attention")
    if len(disconnected_sensors) > 0:
        print(f"  Top disconnected sensors:")
        for s, imp_raw, imp_norm_val, temp_attn, cross_attn in disconnected_sensors[:5]:
            sensor_info = vertices.iloc[s]
            print(f"    - Sensor {s} (Fwy {sensor_info['Fwy']}, {sensor_info['Type']}): "
                  f"Importance={imp_raw:.6f}, Temporal={temp_attn:.3f}, Cross={cross_attn:.3f}")

    # Add markers for disconnected sensors (no lines, just circles)
    # Use same colormap as roads (light to bright red)
    cmap_disconnected = matplotlib.colormaps.get_cmap("YlOrRd")

    disconnected_drawn = 0
    for sensor_id, imp_raw, imp_norm_val, temp_attn, cross_attn in disconnected_sensors[:20]:  # Top 20
        sensor_coord = coords[sensor_id]

        sensor_info = vertices.iloc[sensor_id]
        popup = f"""
        <div style="font-family:Arial;font-size:11px;">
            <b>DISCONNECTED Sensor {sensor_id}</b><br>
            Fwy {sensor_info["Fwy"]}, {sensor_info["Type"]}<br>
            Combined Importance: {imp_raw:.6f}<br>
            Temporal Attention: {temp_attn:.3f}<br>
            Cross-Attention: {cross_attn:.3f}<br>
            <b style="color:#d7191c;">Not spatially connected!</b><br>
            (Strong temporal/decoder patterns)
        </div>
        """

        # Calculate size and color based on temporal and cross-attention strength
        attn_strength = max(temp_attn, cross_attn)

        # Map attention strength to color using same colormap as roads
        rgba = cmap_disconnected(attn_strength)
        color = "#{:02x}{:02x}{:02x}".format(
            int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
        )

        # Add marker at the disconnected sensor
        folium.CircleMarker(
            location=sensor_coord,
            radius=max(6, 7 + attn_strength * 8),
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.8,
            weight=2,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(m)
        disconnected_drawn += 1

    print(f"  Added {disconnected_drawn} disconnected sensor markers")

    # Add target sensor marker (star)
    folium.Marker(
        location=coords[target_sensor],
        popup=f"<b>TARGET: Sensor {target_sensor}</b>",
        icon=folium.Icon(color="red", icon="star"),
    ).add_to(m)

    # Calculate neighborhood statistics for legend
    hop_counts = {h: len(nodes) for h, nodes in hop_neighbors.items() if h > 0}
    hop_summary = ", ".join([f"{h}:{len(nodes)}" for h, nodes in sorted(hop_neighbors.items()) if h > 0 and len(nodes) > 0][:3])

    # Legend
    legend_html = f"""
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:300px;border:1px solid #ddd;">
        <b style="font-size:13px;">Multi-Attention Analysis</b><br>
        <span style="font-size:10px;color:#666;">Target: Sensor {target_sensor}</span><br>
        <span style="font-size:9px;color:#999;">Directed graph + temporal patterns</span><br><br>

        <b>Statistics:</b><br>
        <div style="font-size:10px;color:#333;">
        • Connected: {len(relevant_nodes)-1} sensors<br>
        • Disconnected: {len(disconnected_sensors)} sensors<br>
        • Edges: {edges_drawn}<br>
        • Non-zero attention: {non_zero_importance}<br>
        • Hops: {hop_summary}
        </div><br>

        <b>Spatial Neighborhood (lines):</b><br>
        <div style="font-size:11px;">
            <span style="color:#e74c3c;">━</span> 1 hop (direct predecessors)<br>
            <span style="color:#f39c12;">━</span> 2 hops upstream<br>
            <span style="color:#3498db;">━</span> 3+ hops upstream<br>
        </div><br>

        <b>Disconnected Sensors (circles):</b><br>
        <div style="font-size:11px;">
            Temporal/cross-attn only<br>
            (Same color scheme as lines)
        </div><br>

        <b>Attention Weight:</b><br>
        <div style="display:flex;align-items:center;margin-bottom:5px;">
            <div style="width:120px;height:10px;background:linear-gradient(to right,#ffffcc,#fd8d3c,#bd0026);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;width:120px;font-size:9px;color:#666;">
            <span>Low</span><span>High</span>
        </div>
        <div style="font-size:9px;color:#666;margin-top:3px;">
            Lines = spatial attention<br>
            Circles = temporal/cross attention
        </div>

        <hr style="margin:10px 0;border:none;border-top:1px solid #eee;">
        <span style="font-size:8px;color:#333;">
        Line thickness = attention strength<br>
        <b>Attention types combined:</b><br>
        • Spatial (GAT): 60%<br>
        • Temporal (self-attn): 25%<br>
        • Cross-attention: 15%
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# 9. TEMPORAL DYNAMICS - Rush hour and seasonality patterns
# ============================================================================


@torch.no_grad()
def collect_predictions_by_time(
    model, dataloader, edge_index, edge_weight, n_batches=50
):
    """
    Collect predictions grouped by hour of day.
    Returns predictions, actuals, and errors organized by hour.
    """
    model.eval()

    # Store results by hour
    by_hour = defaultdict(lambda: {"pred": [], "true": [], "mask": []})

    for i, sample in enumerate(dataloader):
        if i >= n_batches:
            break

        x = sample["X"].to(edge_index.device)
        y_true = sample["y"].squeeze(-1).cpu().numpy()
        mask = sample["mask_out"].squeeze(-1).cpu().numpy()

        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
        y_pred = y_pred.squeeze(-1).cpu().numpy()

        # Extract hour from input features
        # hour_sin and hour_cos are features 10 and 11 (0-indexed)
        # hour = arctan2(hour_sin, hour_cos) * 24 / (2*pi)
        x_np = x.cpu().numpy()
        hour_sin = x_np[0, -1, :, HOUR_SIN_IDX]  # Last timestep
        hour_cos = x_np[0, -1, :, HOUR_COS_IDX]
        hours = np.arctan2(hour_sin, hour_cos) * 24 / (2 * np.pi)
        hours = (hours + 24) % 24  # Ensure positive

        # Use median hour across sensors (should be same)
        hour = int(np.median(hours)) % 24

        by_hour[hour]["pred"].append(y_pred)
        by_hour[hour]["true"].append(y_true)
        by_hour[hour]["mask"].append(mask)

    # Aggregate
    results = {}
    for hour in range(24):
        if by_hour[hour]["pred"]:
            results[hour] = {
                "pred": np.concatenate(by_hour[hour]["pred"], axis=0),
                "true": np.concatenate(by_hour[hour]["true"], axis=0),
                "mask": np.concatenate(by_hour[hour]["mask"], axis=0),
            }

    return results


def visualize_temporal_dynamics(
    model,
    dataloader,
    edge_index,
    edge_weight,
    vertices,
    n_batches=100,
    output_path=None,
):
    """
    Visualize how the model captures temporal patterns:
    - Error by hour of day
    - Flow predictions vs actuals by hour
    - Rush hour vs off-peak comparison
    """
    print(f"\n[Temporal Dynamics] Analyzing patterns over {n_batches} batches...")

    results = collect_predictions_by_time(
        model, dataloader, edge_index, edge_weight, n_batches
    )

    if not results:
        print("  No data collected!")
        return None

    # Compute statistics by hour
    mae_by_hour = []
    flow_pred_by_hour = []
    flow_true_by_hour = []

    for hour in range(24):
        if hour in results:
            r = results[hour]
            mask = r["mask"] > 0.5
            errors = np.abs(r["pred"] - r["true"])
            errors = np.where(mask, errors, np.nan)
            mae_by_hour.append(np.nanmean(errors))
            flow_pred_by_hour.append(np.nanmean(np.where(mask, r["pred"], np.nan)))
            flow_true_by_hour.append(np.nanmean(np.where(mask, r["true"], np.nan)))
        else:
            mae_by_hour.append(np.nan)
            flow_pred_by_hour.append(np.nan)
            flow_true_by_hour.append(np.nan)

    mae_by_hour = np.array(mae_by_hour)
    flow_pred_by_hour = np.array(flow_pred_by_hour)
    flow_true_by_hour = np.array(flow_true_by_hour)

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. MAE by Hour of Day
    ax = axes[0, 0]
    hours_x = np.arange(24)
    colors = ["#e74c3c" if h in [7, 8, 9, 17, 18, 19] else "#3498db" for h in hours_x]
    ax.bar(hours_x, mae_by_hour, color=colors, edgecolor="white", alpha=0.8)
    ax.axhline(
        np.nanmean(mae_by_hour), color="#2c3e50", linestyle="--", label="Mean MAE"
    )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("MAE")
    ax.set_title("Prediction Error by Hour", fontweight="bold")
    ax.set_xticks(hours_x)
    ax.set_xticklabels([f"{h:02d}" for h in hours_x], fontsize=8)
    ax.legend()

    # Add rush hour annotations
    if not np.isnan(mae_by_hour[8]):
        ax.annotate(
            "Morning Rush",
            xy=(8, mae_by_hour[8]),
            xytext=(8, mae_by_hour[8] * 1.15),
            ha="center",
            fontsize=9,
            color="#e74c3c",
        )
    if not np.isnan(mae_by_hour[18]):
        ax.annotate(
            "Evening Rush",
            xy=(18, mae_by_hour[18]),
            xytext=(18, mae_by_hour[18] * 1.15),
            ha="center",
            fontsize=9,
            color="#e74c3c",
        )

    # 2. Predicted vs Actual Flow by Hour
    ax = axes[0, 1]
    ax.plot(
        hours_x, flow_true_by_hour, "b-o", label="Actual", linewidth=2, markersize=5
    )
    ax.plot(
        hours_x,
        flow_pred_by_hour,
        "r--s",
        label="Predicted",
        linewidth=2,
        markersize=5,
    )
    ax.fill_between(
        hours_x, flow_true_by_hour, flow_pred_by_hour, alpha=0.2, color="gray"
    )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Normalized Flow")
    ax.set_title("Flow: Predicted vs Actual by Hour", fontweight="bold")
    ax.set_xticks(hours_x)
    ax.set_xticklabels([f"{h:02d}" for h in hours_x], fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Shade rush hours
    for start, end in [(7, 10), (16, 20)]:
        ax.axvspan(start, end, alpha=0.1, color="red")

    # 3. Error by Prediction Horizon (using all data)
    ax = axes[1, 0]
    all_errors_by_horizon = []

    for hour in results:
        r = results[hour]
        errors = np.abs(r["pred"] - r["true"])
        mask = r["mask"] > 0.5
        errors = np.where(mask, errors, np.nan)
        mae_horizon = np.nanmean(errors, axis=(0, 2))  # (T_out,)
        all_errors_by_horizon.append(mae_horizon)

    if all_errors_by_horizon:
        mae_horizon_avg = np.nanmean(all_errors_by_horizon, axis=0)
        horizons = [(t + 1) * 5 for t in range(len(mae_horizon_avg))]

        colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(horizons)))
        ax.bar(horizons, mae_horizon_avg, color=colors, edgecolor="white", width=4)
        ax.set_xlabel("Prediction Horizon (minutes)")
        ax.set_ylabel("MAE")
        ax.set_title("Error Degradation with Horizon", fontweight="bold")
        ax.set_xticks(horizons)

        # Fit trend line
        z = np.polyfit(horizons, mae_horizon_avg, 1)
        p = np.poly1d(z)
        ax.plot(
            horizons,
            p(horizons),
            "k--",
            alpha=0.5,
            label=f"Trend (slope: {z[0]:.4f})",
        )
        ax.legend()

    # 4. Rush Hour vs Off-Peak Comparison
    ax = axes[1, 1]

    rush_hours = [7, 8, 9, 17, 18, 19]
    off_peak_hours = [0, 1, 2, 3, 10, 11, 12, 13, 14, 22, 23]

    rush_mae = np.nanmean([mae_by_hour[h] for h in rush_hours if h < len(mae_by_hour)])
    off_peak_mae = np.nanmean(
        [mae_by_hour[h] for h in off_peak_hours if h < len(mae_by_hour)]
    )

    rush_flow = np.nanmean(
        [flow_true_by_hour[h] for h in rush_hours if h < len(flow_true_by_hour)]
    )
    off_peak_flow = np.nanmean(
        [flow_true_by_hour[h] for h in off_peak_hours if h < len(flow_true_by_hour)]
    )

    x = np.arange(2)
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        [rush_mae, off_peak_mae],
        width,
        label="MAE",
        color="#e74c3c",
        alpha=0.8,
    )
    ax.set_ylabel("MAE", color="#e74c3c")
    ax.tick_params(axis="y", labelcolor="#e74c3c")

    ax2 = ax.twinx()
    bars2 = ax2.bar(
        x + width / 2,
        [rush_flow, off_peak_flow],
        width,
        label="Avg Flow",
        color="#3498db",
        alpha=0.8,
    )
    ax2.set_ylabel("Normalized Flow", color="#3498db")
    ax2.tick_params(axis="y", labelcolor="#3498db")

    ax.set_xticks(x)
    ax.set_xticklabels(["Rush Hour\n(7-10, 17-20)", "Off-Peak"])
    ax.set_title("Rush Hour vs Off-Peak", fontweight="bold")

    # Add values on bars
    for bar, val in zip(bars1, [rush_mae, off_peak_mae]):
        if not np.isnan(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    for bar, val in zip(bars2, [rush_flow, off_peak_flow]):
        if not np.isnan(val):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.suptitle("Temporal Dynamics Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if output_path:
        plt.savefig(str(output_path), dpi=150, bbox_inches="tight")
        print(f"  Saved to {output_path}")

    plt.show()

    # Print summary
    print("\n  Summary:")
    print(f"    Rush hour MAE: {rush_mae:.4f}")
    print(f"    Off-peak MAE: {off_peak_mae:.4f}")
    if off_peak_mae > 0:
        print(f"    Ratio: {rush_mae / off_peak_mae:.2f}x harder during rush hour")
    print(
        f"    Best hour: {np.nanargmin(mae_by_hour):02d}:00 (MAE: {np.nanmin(mae_by_hour):.4f})"
    )
    print(
        f"    Worst hour: {np.nanargmax(mae_by_hour):02d}:00 (MAE: {np.nanmax(mae_by_hour):.4f})"
    )

    return fig


# ============================================================================
# 10. ANIMATED TRAFFIC MAP - Traffic flow over time
# ============================================================================


@torch.no_grad()
def visualize_traffic_animation(
    model,
    dataloader,
    edge_index,
    edge_weight,
    vertices,
    n_samples=24,
    output_path=None,
):
    """
    Create an animated heatmap showing predicted traffic flow over time.
    """
    print(f"\n[Traffic Animation] Creating animation with {n_samples} frames...")

    model.eval()

    # Collect predictions
    frames = []
    times = []

    for i, sample in enumerate(dataloader):
        if i >= n_samples:
            break

        x = sample["X"].to(edge_index.device)
        y_pred = model(x, edge_index=edge_index, edge_weight=edge_weight)
        y_pred = y_pred.squeeze(-1)[0, 0].cpu().numpy()  # First horizon

        # Get hour
        x_np = x.cpu().numpy()
        hour_sin = x_np[0, -1, 0, HOUR_SIN_IDX]
        hour_cos = x_np[0, -1, 0, HOUR_COS_IDX]
        hour = (np.arctan2(hour_sin, hour_cos) * 24 / (2 * np.pi)) % 24
        times.append(f"{int(hour):02d}:00")

        # Create heatmap data for this frame
        frame_data = []
        for sensor_id, flow in enumerate(y_pred):
            lat = float(vertices.iloc[sensor_id]["Latitude"])
            lon = float(vertices.iloc[sensor_id]["Longitude"])
            # Normalize flow to [0, 1] for intensity
            intensity = float(
                (flow - y_pred.min()) / (y_pred.max() - y_pred.min() + 1e-8)
            )
            frame_data.append([lat, lon, intensity])

        frames.append(frame_data)

    # Create map
    center_lat = float(vertices["Latitude"].median())
    center_lon = float(vertices["Longitude"].median())

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles=MAP_TILES)

    # Add heatmap with time
    HeatMapWithTime(
        frames,
        index=times,
        auto_play=True,
        max_opacity=0.8,
        radius=15,
        gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1: "red"},
    ).add_to(m)

    legend_html = """
    <div style="position:fixed;top:20px;left:50px;z-index:1000;background:white;padding:15px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.15);max-width:200px;border:1px solid #ddd;">
        <b style="font-size:13px;">Predicted Traffic Flow</b><br>
        <span style="font-size:10px;color:#666;">Animated over time</span><br><br>
        
        <div style="display:flex;align-items:center;margin-bottom:5px;">
            <div style="width:100px;height:10px;background:linear-gradient(to right,blue,lime,yellow,orange,red);border-radius:3px;border:1px solid #ccc;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;width:100px;font-size:9px;color:#666;">
            <span>Low</span><span>High Flow</span>
        </div>
        
        <hr style="margin:10px 0;border:none;border-top:1px solid #eee;">
        <span style="font-size:10px;color:#333;">
        Use the time slider to<br>
        see flow predictions
        </span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Visualizations for ST-Transformer-GATv2 traffic prediction model"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--viz",
        type=str,
        required=True,
        choices=[
            "timeseries",
            "error-map",
            "error-stats",
            "snapshot",
            "embedding-map",
            "gradient-map",
            "traffic",
            "attention-map",
            "temporal-dynamics",
            "traffic-animation",
        ],
    )
    parser.add_argument("--data-dir", type=Path, default=TENSORS_DIR)
    parser.add_argument("--graph-dir", type=Path, default=ADJACENCY_DIR)
    parser.add_argument(
        "--sensors",
        type=str,
        default="100,500,1000",
        help="Comma-separated sensor IDs for timeseries",
    )
    parser.add_argument(
        "--target-sensor",
        type=int,
        default=500,
        help="Target sensor for gradient-map/attention-map",
    )
    parser.add_argument(
        "--horizon", type=int, default=5, help="Horizon for snapshot (0-11)"
    )
    parser.add_argument(
        "--n-batches", type=int, default=10, help="Number of batches to evaluate"
    )
    parser.add_argument(
        "--max-hops", type=int, default=3, help="Max hops for attention map"
    )
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print(f"Model Visualization: {args.viz}")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    A_w = load_adjacency(args.graph_dir)
    n_sensors = A_w.shape[0]
    edge_index = A_w.nonzero(as_tuple=False).T.to(device)
    edge_weight = A_w[edge_index[0].cpu(), edge_index[1].cpu()].to(device)

    vertices = pd.read_csv(args.graph_dir / "vertices.csv")

    cfg = DEFAULT_MODEL_CONFIG
    model = STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=cfg.n_features,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_encoder_layers=cfg.n_encoder_layers,
        n_decoder_layers=cfg.n_decoder_layers,
    ).to(device)

    if args.checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        model.load_state_dict(load_file(args.checkpoint))
    else:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    model.eval()
    print(f"  Loaded ({model.count_parameters():,} parameters)")

    # Load data
    print("\nLoading data...")
    loaders = create_dataloaders(
        dir=args.data_dir, batch_size=1, num_workers=0, mmap=True
    )

    # Default output
    if args.output is None:
        ext = (
            ".png"
            if args.viz in ["timeseries", "error-stats", "temporal-dynamics"]
            else ".html"
        )
        args.output = f"{args.viz.replace('-', '_')}_viz{ext}"

    # Run visualization
    if args.viz == "timeseries":
        sensor_ids = [int(s.strip()) for s in args.sensors.split(",")]
        visualize_timeseries(
            model,
            loaders["dev"],
            edge_index,
            edge_weight,
            vertices,
            sensor_ids,
            args.n_batches,
            Path(args.output),
        )

    elif args.viz == "error-map":
        visualize_error_map(
            model,
            loaders["dev"],
            edge_index,
            edge_weight,
            vertices,
            args.n_batches,
            Path(args.output),
        )

    elif args.viz == "error-stats":
        visualize_error_stats(
            model,
            loaders["dev"],
            edge_index,
            edge_weight,
            vertices,
            args.n_batches,
            Path(args.output),
        )

    elif args.viz == "snapshot":
        sample = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in next(iter(loaders["dev"])).items()
        }
        visualize_snapshot(
            model,
            sample,
            edge_index,
            edge_weight,
            vertices,
            args.horizon,
            Path(args.output),
        )

    elif args.viz == "embedding-map":
        sample = next(iter(loaders["dev"]))
        x = sample["X"].to(device)
        visualize_embedding_map(
            model, x, edge_index, edge_weight, vertices, Path(args.output)
        )

    elif args.viz == "gradient-map":
        sample = next(iter(loaders["dev"]))
        x = sample["X"].to(device)
        visualize_gradient_map(
            model,
            x,
            edge_index,
            edge_weight,
            vertices,
            args.target_sensor,
            Path(args.output),
        )

    elif args.viz == "traffic":
        sample = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in next(iter(loaders["dev"])).items()
        }
        visualize_traffic_snapshot(
            sample, edge_index, vertices, args.horizon, "input", Path(args.output)
        )

    elif args.viz == "attention-map":
        sample = next(iter(loaders["dev"]))
        x = sample["X"].to(device)
        visualize_attention_map(
            model,
            x,
            edge_index,
            edge_weight,
            vertices,
            args.target_sensor,
            args.max_hops,
            Path(args.output),
        )

    elif args.viz == "temporal-dynamics":
        visualize_temporal_dynamics(
            model,
            loaders["dev"],
            edge_index,
            edge_weight,
            vertices,
            args.n_batches,
            Path(args.output),
        )

    elif args.viz == "traffic-animation":
        visualize_traffic_animation(
            model,
            loaders["dev"],
            edge_index,
            edge_weight,
            vertices,
            n_samples=24,
            output_path=Path(args.output),
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
