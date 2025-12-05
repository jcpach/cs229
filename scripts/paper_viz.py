"""
Generate publication-quality attention visualization for academic papers.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
import torch
from pathlib import Path
import argparse

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "neural" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "packages" / "geospacial" / "src"))

from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency
from config import TENSORS_DIR, ADJACENCY_DIR, DEFAULT_MODEL_CONFIG


def create_paper_figure(
    model,
    dataloader,
    edge_index,
    edge_weight,
    vertices,
    target_sensor,
    output_path,
    max_hops=10,
):
    """
    Create a publication-quality static figure showing attention patterns.
    """
    from model_viz import compute_attention_importance, get_multi_hop_neighbors

    print(f"\n[Paper Figure] Generating for Sensor {target_sensor}...")

    # Get one sample
    sample = next(iter(dataloader))
    x = sample["X"].to(edge_index.device)

    # Compute attention importance
    importance, spatial_imp, temporal_imp, cross_imp = compute_attention_importance(
        model, x, edge_index, edge_weight, target_sensor, max_hops=max_hops
    )

    # Normalize
    imp_norm = importance / (importance.max() + 1e-8)
    temporal_norm = temporal_imp / (temporal_imp.max() + 1e-8)
    cross_norm = cross_imp / (cross_imp.max() + 1e-8)

    # Get spatial neighborhood
    hop_neighbors = get_multi_hop_neighbors(
        edge_index, target_sensor, max_hops, direction="backward"
    )

    relevant_nodes = set()
    for hop in range(1, max_hops + 1):
        relevant_nodes.update(hop_neighbors[hop])
    relevant_nodes.add(target_sensor)

    # Find disconnected sensors
    disconnected_sensors = []
    for s in range(len(importance)):
        if s == target_sensor or s in relevant_nodes:
            continue
        temp_attn = float(temporal_norm[s])
        cross_attn = float(cross_norm[s])
        if temp_attn > 0.3 or cross_attn > 0.3:
            disconnected_sensors.append((s, importance[s], temp_attn, cross_attn))

    disconnected_sensors.sort(key=lambda x: x[1], reverse=True)

    print(f"  Spatial neighborhood: {len(relevant_nodes)} sensors")
    print(f"  Disconnected sensors: {len(disconnected_sensors)}")

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=300)

    # Get coordinates
    lats = vertices['Latitude'].values
    lons = vertices['Longitude'].values

    # Set map bounds dynamically based on relevant nodes and top disconnected sensors
    relevant_lats = lats[list(relevant_nodes)]
    relevant_lons = lons[list(relevant_nodes)]

    # Include top disconnected sensors in bounds calculation
    disc_top_n = 20
    all_viz_sensors = list(relevant_nodes)
    for sensor_id, _, _, _ in disconnected_sensors[:disc_top_n]:
        all_viz_sensors.append(sensor_id)

    viz_lats = lats[all_viz_sensors]
    viz_lons = lons[all_viz_sensors]

    # Calculate bounds with padding
    lat_min, lat_max = viz_lats.min(), viz_lats.max()
    lon_min, lon_max = viz_lons.min(), viz_lons.max()

    lat_padding = (lat_max - lat_min) * 0.15
    lon_padding = (lon_max - lon_min) * 0.15

    ax.set_xlim(lon_min - lon_padding, lon_max + lon_padding)
    ax.set_ylim(lat_min - lat_padding, lat_max + lat_padding)

    # Plot edges (spatial connections)
    edge_idx_np = edge_index.cpu().numpy()
    edge_idx_np = edge_index.cpu().numpy()

    # Hop colors
    hop_colors = {
        0: '#8b0000',  # Dark red for target
        1: '#e74c3c',  # Red - 1 hop
        2: '#f39c12',  # Orange - 2 hops
        3: '#3498db',  # Blue - 3+ hops
    }

    for e in range(edge_idx_np.shape[1]):
        src, dst = int(edge_idx_np[0, e]), int(edge_idx_np[1, e])

        if src not in relevant_nodes and dst not in relevant_nodes:
            continue

        # Determine hop distance
        src_hop = None
        dst_hop = None
        for h in range(max_hops + 1):
            if src in hop_neighbors.get(h, set()):
                src_hop = h
            if dst in hop_neighbors.get(h, set()):
                dst_hop = h

        hop_dist = min(src_hop if src_hop is not None else 999,
                       dst_hop if dst_hop is not None else 999)

        if hop_dist == 999:
            continue

        # Get color
        if hop_dist == 0:
            color = hop_colors[0]
            linewidth = 2.0
            alpha = 0.9
        elif hop_dist == 1:
            color = hop_colors[1]
            linewidth = 1.5
            alpha = 0.7
        elif hop_dist == 2:
            color = hop_colors[2]
            linewidth = 1.2
            alpha = 0.6
        else:
            color = hop_colors[3]
            linewidth = 1.0
            alpha = 0.5

        x_coords = [lons[src], lons[dst]]
        y_coords = [lats[src], lats[dst]]

        ax.plot(x_coords, y_coords, color=color, linewidth=linewidth,
                alpha=alpha, zorder=1)

    # Plot disconnected sensors (circles)
    for sensor_id, imp_raw, temp_attn, cross_attn in disconnected_sensors[:disc_top_n]:
        attn_strength = max(temp_attn, cross_attn)

        # Color based on attention
        if attn_strength > 0.8:
            color = '#bd0026'  # Dark red
        elif attn_strength > 0.6:
            color = '#f03b20'  # Red
        elif attn_strength > 0.4:
            color = '#fd8d3c'  # Orange
        else:
            color = '#fecc5c'  # Yellow

        size = 60 + attn_strength * 120

        ax.scatter(lons[sensor_id], lats[sensor_id],
                  c=color, s=size, alpha=0.8,
                  edgecolors='white', linewidths=1.5, zorder=3)

    # Plot target sensor (star)
    ax.scatter(lons[target_sensor], lats[target_sensor],
              marker='*', s=600, c='#8b0000',
              edgecolors='white', linewidths=2.5, zorder=5)

    # Add sensor info
    sensor_info = vertices.iloc[target_sensor]

    # Style
    ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latitude', fontsize=12, fontweight='bold')
    ax.set_title(
        f'Multi-Head Attention Analysis: Sensor {target_sensor}\n'
        f'I-{int(sensor_info["Fwy"])} Sepulveda Pass, Los Angeles',
        fontsize=14, fontweight='bold', pad=15
    )

    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
    ax.set_aspect('equal')

    # Create legend
    legend_elements = [
        mpatches.Patch(color=hop_colors[1], label='1-hop (direct predecessors)'),
        mpatches.Patch(color=hop_colors[2], label='2-hop upstream'),
        mpatches.Patch(color=hop_colors[3], label='3+ hops upstream'),
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#bd0026', markersize=10,
                   label='Disconnected (temporal/cross-attn)'),
        plt.Line2D([0], [0], marker='*', color='w',
                   markerfacecolor='#8b0000', markersize=15,
                   label=f'Target sensor {target_sensor}'),
    ]

    ax.legend(handles=legend_elements, loc='upper right',
             fontsize=10, framealpha=0.95, edgecolor='black')

    # Add statistics box
    stats_text = (
        f'Statistics:\n'
        f'• Spatial neighbors: {len(relevant_nodes)-1}\n'
        f'• Disconnected sensors shown: {min(disc_top_n, len(disconnected_sensors))} (of {len(disconnected_sensors)} total)\n'
        f'• Max hops: {max_hops}\n'
        f'• Attention types: Spatial (60%), Temporal (25%), Cross (15%)'
    )

    ax.text(0.02, 0.02, stats_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.95, edgecolor='black'))

    plt.tight_layout()

    # Save
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  Saved publication figure to {output_path}")

    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=TENSORS_DIR, help="Path to tensor data")
    parser.add_argument("--graph-dir", type=Path, default=ADJACENCY_DIR, help="Path to adjacency matrix")
    parser.add_argument("--target-sensor", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-hops", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print(f"Publication Figure: Sensor {args.target_sensor}")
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

    from safetensors.torch import load_file
    model.load_state_dict(load_file(args.checkpoint))
    model.eval()
    print(f"  Loaded ({model.count_parameters():,} parameters)")

    # Load data
    print("\nLoading data...")
    loaders = create_dataloaders(dir=args.data_dir, batch_size=1, num_workers=0, mmap=True)

    # Generate figure
    create_paper_figure(
        model,
        loaders["dev"],
        edge_index,
        edge_weight,
        vertices,
        args.target_sensor,
        args.output,
        args.max_hops,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
