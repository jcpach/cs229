"""
Visualize learned spatial attention from trained GATv2 model.
Creates 3D-style bar visualization on a folium map.

Usage:
    python gatv2_attention_viz.py --checkpoint output/model.safetensors --center-sensor 100
"""

import torch
import numpy as np
import pandas as pd
import folium
from folium import DivIcon
from pathlib import Path
import argparse

from neural import STTransformerGATv2
from geospacial import create_dataloaders, load_adjacency


# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = Path("../dataset/tensors")
GRAPH_DIR = Path("../dataset/adjacency_matrix_v2_cleaned")


# ============================================================================
# Attention Extraction
# ============================================================================


def get_khop_neighbors(edge_index: torch.Tensor, center: int, k: int = 2) -> set[int]:
    """Get all nodes within k hops of center (both directions)."""
    neighbors = {center}
    current = {center}

    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()

    for _ in range(k):
        next_hop = set()
        for node in current:
            next_hop.update(dst[src == node].tolist())
            next_hop.update(src[dst == node].tolist())
        current = next_hop - neighbors
        neighbors.update(next_hop)

    neighbors.discard(center)
    return neighbors


@torch.no_grad()
def extract_multihop_attention(
    model: STTransformerGATv2,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    center_sensor: int,
    horizons: list[int] = [0, 1, 2, 3, 4],
    k_hops: int = 3,
) -> dict[int, dict[int, float]]:
    """Extract attention for multi-hop neighbors."""
    model.eval()
    B, T_in, S, F = x.shape
    device = x.device

    edge_attr = edge_weight.unsqueeze(-1) if edge_weight.dim() == 1 else edge_weight

    khop_neighbors = get_khop_neighbors(edge_index, center_sensor, k=k_hops)
    print(f"  {k_hops}-hop neighborhood: {len(khop_neighbors)} sensors")

    if not khop_neighbors:
        return {h: {} for h in horizons}

    # Forward pass
    h = model.input_norm(model.input_proj(x))
    h = h + model.spatial_emb.weight.view(1, 1, S, -1)
    h = h + model.temporal_emb.weight[:T_in].view(1, T_in, 1, -1)

    layer_attention = []

    for layer in model.encoder:
        st_layer = layer.st_layer
        h_t = st_layer.norm1(h)[:, -1, :, :]
        h_flat = h_t.reshape(S, -1)

        _, (_, attention) = st_layer.spatial(
            h_flat, edge_index, edge_attr=edge_attr, return_attention_weights=True
        )

        attn_avg = attention.mean(dim=-1)

        neighbor_attn = {}
        for n in khop_neighbors:
            mask_to = edge_index[1] == n
            mask_from = edge_index[0] == n

            attn_val = 0.0
            if mask_to.any():
                attn_val += attn_avg[mask_to].mean().item()
            if mask_from.any():
                attn_val += attn_avg[mask_from].mean().item()
            neighbor_attn[n] = attn_val

        layer_attention.append(neighbor_attn)
        h = layer(h, edge_index, edge_attr)

    # Map layers to horizons
    results = {}
    n_layers = len(layer_attention)

    for i, horizon in enumerate(horizons):
        blended = {}
        for n in khop_neighbors:
            weights = np.exp(
                -np.abs(np.arange(n_layers) - i * n_layers / len(horizons))
            )
            weights /= weights.sum()
            val = sum(w * layer_attention[l].get(n, 0) for l, w in enumerate(weights))
            blended[n] = val

        max_val = max(blended.values()) if blended else 1.0
        if max_val > 0:
            blended = {k: v / max_val for k, v in blended.items()}

        results[horizon] = blended

    return results


# ============================================================================
# Folium Visualization
# ============================================================================


def create_bar_html(
    attention_values: list[float], colors: list[str], max_height: int = 100
) -> str:
    """Create HTML for stacked horizontal bars (viewed from above, they look like 3D columns)."""
    bar_width = 8
    total_width = len(attention_values) * bar_width

    html = f'<div style="display: flex; align-items: flex-end; height: {max_height}px; transform: translateX(-50%);">'

    for val, color in zip(attention_values, colors):
        height = int(val * max_height)
        if height < 2:
            height = 2 if val > 0.01 else 0

        html += f"""
        <div style="
            width: {bar_width}px; 
            height: {height}px; 
            background: {color}; 
            margin: 0 1px;
            border: 1px solid rgba(255,255,255,0.5);
            box-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        "></div>"""

    html += "</div>"
    return html


def create_folium_map(
    attention: dict[int, dict[int, float]],
    vertices: pd.DataFrame,
    center_sensor: int,
    top_k: int = 15,
    output_path: Path = None,
):
    """Create folium map with bar chart markers."""

    # Horizon colors (matching paper)
    horizon_config = {
        0: {"color": "#2E7D32", "label": "05 mins"},  # Green
        1: {"color": "#FBC02D", "label": "10 mins"},  # Yellow
        2: {"color": "#E64A19", "label": "15 mins"},  # Red
        3: {"color": "#1976D2", "label": "20 mins"},  # Blue
        4: {"color": "#0D47A1", "label": "25 mins"},  # Dark blue
    }

    horizons = sorted(attention.keys())
    colors = [horizon_config[h]["color"] for h in horizons]

    # Get top-k sensors
    all_sensors = set()
    for h_attn in attention.values():
        all_sensors.update(h_attn.keys())

    sensor_max = {
        s: max(attention[h].get(s, 0) for h in attention) for s in all_sensors
    }
    top_sensors = sorted(sensor_max.keys(), key=lambda x: sensor_max[x], reverse=True)[
        :top_k
    ]

    print(f"  Visualizing top {len(top_sensors)} sensors")

    # Get coordinates
    idx_to_coords = {
        i: (row["Latitude"], row["Longitude"]) for i, row in vertices.iterrows()
    }

    center_lat, center_lon = idx_to_coords[center_sensor]

    # Create map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles="cartodbpositron",  # Light style like the paper
    )

    # Add center sensor marker
    folium.Marker(
        location=[center_lat, center_lon],
        popup=f"Center Sensor (idx={center_sensor})",
        icon=folium.Icon(color="red", icon="star"),
    ).add_to(m)

    # Add label for center
    folium.map.Marker(
        location=[center_lat, center_lon + 0.001],
        icon=DivIcon(
            icon_size=(100, 20),
            icon_anchor=(0, 10),
            html='<div style="font-size: 11px; font-weight: bold; color: #333;">Center Sensor</div>',
        ),
    ).add_to(m)

    # Add bar charts for each neighbor sensor
    for sensor_idx in top_sensors:
        if sensor_idx not in idx_to_coords:
            continue

        lat, lon = idx_to_coords[sensor_idx]

        # Get attention values for each horizon
        attn_values = [attention[h].get(sensor_idx, 0) for h in horizons]

        # Skip if all values are too small
        if max(attn_values) < 0.05:
            continue

        # Create bar chart HTML
        bar_html = create_bar_html(attn_values, colors, max_height=80)

        # Add as DivIcon marker
        folium.map.Marker(
            location=[lat, lon],
            icon=DivIcon(
                icon_size=(60, 100),
                icon_anchor=(30, 100),
                html=bar_html,
            ),
        ).add_to(m)

        # Add small dot at base
        folium.CircleMarker(
            location=[lat, lon],
            radius=3,
            color="#333",
            fill=True,
            fillColor="#333",
            fillOpacity=0.7,
            popup=f"Sensor {sensor_idx}<br>Max attention: {max(attn_values):.3f}",
        ).add_to(m)

    # Add legend
    legend_html = """
    <div style="position: fixed; top: 20px; left: 20px; z-index: 1000;
                background: white; padding: 15px; border-radius: 8px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.2); font-family: Arial, sans-serif;">
        <div style="font-weight: bold; margin-bottom: 10px; font-size: 14px; 
                    border-bottom: 1px solid #ccc; padding-bottom: 5px;">
            Forecasting Horizon
        </div>
    """

    for h in horizons:
        cfg = horizon_config[h]
        legend_html += f"""
        <div style="display: flex; align-items: center; margin: 5px 0;">
            <div style="width: 20px; height: 14px; background: {cfg["color"]}; 
                        margin-right: 8px; border-radius: 2px;"></div>
            <span style="font-size: 12px;">{cfg["label"]}</span>
        </div>
        """

    legend_html += "</div>"

    m.get_root().html.add_child(folium.Element(legend_html))

    # Save
    if output_path:
        m.save(str(output_path))
        print(f"  Saved to {output_path}")

    return m


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--graph-dir", type=Path, default=GRAPH_DIR)
    parser.add_argument("--center-sensor", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--k-hops", type=int, default=3)
    parser.add_argument("--output", type=str, default="attention_map.html")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("GATv2 Attention Visualization (Folium)")
    print("=" * 60)

    # Load graph
    print("\n[1/5] Loading graph...")
    A_w = load_adjacency(args.graph_dir)
    n_sensors = A_w.shape[0]
    edge_index = A_w.nonzero(as_tuple=False).T.to(device)
    edge_weight = A_w[edge_index[0].cpu(), edge_index[1].cpu()].to(device)
    print(f"  {n_sensors} sensors, {edge_index.shape[1]} edges")

    vertices = pd.read_csv(args.graph_dir / "vertices.csv")
    print(f"  Loaded {len(vertices)} sensor coordinates")

    # Create model
    print("\n[2/5] Creating model...")
    model = STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=14,
        d_model=256,
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=2,
    ).to(device)

    # Load checkpoint
    print(f"\n[3/5] Loading checkpoint...")
    if args.checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(args.checkpoint)
        model.load_state_dict(state_dict)
    else:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)

    model.eval()
    print(f"  Loaded ({model.count_parameters():,} parameters)")

    # Load sample data
    print("\n[4/5] Loading sample input...")
    loaders = create_dataloaders(
        dir=args.data_dir,
        batch_size=1,
        num_workers=0,
        mmap=True,
    )
    sample = next(iter(loaders["dev"]))
    x = sample["X"].to(device)
    print(f"  Input shape: {x.shape}")

    # Extract attention
    print(f"\n[5/5] Extracting attention for sensor {args.center_sensor}...")
    attention = extract_multihop_attention(
        model,
        x,
        edge_index,
        edge_weight,
        center_sensor=args.center_sensor,
        horizons=[0, 1, 2, 3, 4],
        k_hops=args.k_hops,
    )

    # Summary
    print("\n  Top attention weights:")
    first_horizon = list(attention.keys())[0]
    top_5 = sorted(attention[first_horizon].items(), key=lambda x: -x[1])[:5]
    for sensor, val in top_5:
        print(f"    Sensor {sensor}: {val:.3f}")

    # Create map
    print("\nCreating folium map...")
    create_folium_map(
        attention,
        vertices,
        args.center_sensor,
        top_k=args.top_k,
        output_path=Path(args.output),
    )

    print(f"\nDone! Open {args.output} in a browser.")


if __name__ == "__main__":
    main()
