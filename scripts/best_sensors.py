"""
Find the best sensors for visualization demos.

Criteria:
1. Located on major freeways (I-405, I-5, I-10, US-101, I-110, I-210, SR-134)
2. High average traffic flow
3. Good data quality (low missing %)
4. Interesting locations (interchanges, bottlenecks)
5. Mix of types (ML, HV, OR, FR)

Usage:
    python find_best_sensors.py --graph-dir ../../dataset/adjacency_matrix_v2_cleaned \
                                 --data-dir ../../dataset/tensors
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse


# Priority freeways (by importance for LA traffic)
PRIORITY_FREEWAYS = {
    405: {
        "name": "San Diego Fwy",
        "priority": 1,
        "description": "Busiest US freeway, LAX, Sepulveda Pass",
    },
    5: {
        "name": "Santa Ana/Golden State",
        "priority": 1,
        "description": "Most congested corridor",
    },
    10: {
        "name": "Santa Monica Fwy",
        "priority": 1,
        "description": "Major E-W through DTLA",
    },
    101: {"name": "Hollywood Fwy", "priority": 2, "description": "Valley to DTLA"},
    110: {"name": "Harbor Fwy", "priority": 2, "description": "DTLA to ports"},
    210: {"name": "Foothill Fwy", "priority": 2, "description": "Pasadena corridor"},
    134: {"name": "Ventura Fwy", "priority": 2, "description": "Hollywood Split"},
    105: {"name": "Century Fwy", "priority": 3, "description": "LAX connector"},
    710: {"name": "Long Beach Fwy", "priority": 3, "description": "Port connector"},
    605: {
        "name": "San Gabriel River Fwy",
        "priority": 3,
        "description": "N-S connector",
    },
    91: {"name": "Riverside Fwy", "priority": 3, "description": "OC to Riverside"},
    60: {"name": "Pomona Fwy", "priority": 3, "description": "East LA interchange"},
    170: {"name": "Hollywood Fwy", "priority": 3, "description": "Hollywood Split"},
    118: {"name": "Ronald Reagan Fwy", "priority": 4, "description": "Ventura County"},
    14: {
        "name": "Antelope Valley Fwy",
        "priority": 4,
        "description": "North LA County",
    },
    23: {"name": "Moorpark Fwy", "priority": 4, "description": "Ventura County"},
}

# Known bottleneck/interchange locations (approximate lat/lon boxes)
INTERESTING_LOCATIONS = {
    "East LA Interchange": {
        "lat": (34.02, 34.06),
        "lon": (-118.22, -118.18),
        "description": "I-5/I-10/US-101/SR-60",
    },
    "Four Level": {
        "lat": (34.055, 34.065),
        "lon": (-118.26, -118.24),
        "description": "I-110/US-101 DTLA",
    },
    "405/10 Junction": {
        "lat": (34.02, 34.04),
        "lon": (-118.45, -118.43),
        "description": "West LA bottleneck",
    },
    "Hollywood Split": {
        "lat": (34.14, 34.16),
        "lon": (-118.38, -118.35),
        "description": "US-101/SR-134/I-170",
    },
    "Sepulveda Pass": {
        "lat": (34.08, 34.12),
        "lon": (-118.48, -118.45),
        "description": "I-405 through mountains",
    },
    "LAX Area": {
        "lat": (33.92, 33.96),
        "lon": (-118.42, -118.38),
        "description": "I-405/I-105 near airport",
    },
    "DTLA": {
        "lat": (34.03, 34.07),
        "lon": (-118.28, -118.22),
        "description": "Downtown Los Angeles",
    },
    "Long Beach Port": {
        "lat": (33.75, 33.80),
        "lon": (-118.22, -118.18),
        "description": "I-710/I-405 port area",
    },
}


def load_data(graph_dir, data_dir=None):
    """Load vertices and optionally compute flow statistics."""
    vertices = pd.read_csv(graph_dir / "vertices.csv")

    stats = None
    if data_dir and (data_dir / "stats.npz").exists():
        stats = np.load(data_dir / "stats.npz")

    return vertices, stats


def find_location(lat, lon):
    """Check if a sensor is in an interesting location."""
    for name, box in INTERESTING_LOCATIONS.items():
        if (
            box["lat"][0] <= lat <= box["lat"][1]
            and box["lon"][0] <= lon <= box["lon"][1]
        ):
            return name
    return None


def analyze_sensors(vertices, stats=None):
    """Analyze and rank sensors."""

    # Add freeway info
    vertices["fwy_priority"] = vertices["Fwy"].map(
        lambda x: PRIORITY_FREEWAYS.get(x, {}).get("priority", 5)
    )
    vertices["fwy_name"] = vertices["Fwy"].map(
        lambda x: PRIORITY_FREEWAYS.get(x, {}).get("name", "Other")
    )

    # Check interesting locations
    vertices["location"] = vertices.apply(
        lambda row: find_location(row["Latitude"], row["Longitude"]), axis=1
    )

    # If we have stats, add flow info
    if stats is not None and "mean" in stats:
        # Assuming first feature is total_flow
        vertices["avg_flow"] = (
            stats["mean"][:, 0] if stats["mean"].ndim > 1 else stats["mean"]
        )
    else:
        vertices["avg_flow"] = 0

    return vertices


def get_recommendations(vertices, n_per_category=5):
    """Get recommended sensors by category."""

    recommendations = {}

    # 1. Top sensors on priority freeways
    for fwy in [405, 5, 10, 101, 110]:
        fwy_sensors = vertices[vertices["Fwy"] == fwy].copy()
        if len(fwy_sensors) > 0:
            # Prefer mainline sensors with high flow
            fwy_sensors["score"] = (
                (fwy_sensors["Type"] == "ML").astype(int) * 2
                + (fwy_sensors["Type"] == "HV").astype(int) * 1.5
                + fwy_sensors["avg_flow"] / (fwy_sensors["avg_flow"].max() + 1e-8)
            )
            top = fwy_sensors.nlargest(n_per_category, "score")
            recommendations[f"Fwy {fwy} ({PRIORITY_FREEWAYS[fwy]['name']})"] = (
                top.index.tolist()
            )

    # 2. Sensors at interesting locations
    for loc_name in INTERESTING_LOCATIONS:
        loc_sensors = vertices[vertices["location"] == loc_name]
        if len(loc_sensors) > 0:
            recommendations[f"Location: {loc_name}"] = loc_sensors.index.tolist()[
                :n_per_category
            ]

    # 3. By type (for diversity)
    for sensor_type in ["ML", "HV", "OR", "FR", "FF"]:
        type_sensors = vertices[vertices["Type"] == sensor_type]
        if len(type_sensors) > 0:
            # Prefer priority freeways
            type_sensors = type_sensors.sort_values(
                ["fwy_priority", "avg_flow"], ascending=[True, False]
            )
            recommendations[f"Type: {sensor_type}"] = type_sensors.head(
                n_per_category
            ).index.tolist()

    # 4. Highest flow overall
    if vertices["avg_flow"].sum() > 0:
        high_flow = vertices.nlargest(10, "avg_flow")
        recommendations["Highest Flow"] = high_flow.index.tolist()

    return recommendations


def print_sensor_details(vertices, sensor_ids, title=""):
    """Print detailed info about sensors."""
    if title:
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")

    for sid in sensor_ids:
        row = vertices.loc[sid]
        loc = row.get("location", "")
        loc_str = f" [{loc}]" if loc else ""
        print(
            f"  {sid:>5}: Fwy {int(row['Fwy']):>3} {row['fwy_name']:<20} "
            f"Type={row['Type']:<3} Dir={row['Dir']:<2}{loc_str}"
        )


def main():
    parser = argparse.ArgumentParser(description="Find best sensors for visualization")
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--output", type=str, default=None, help="Save recommendations to CSV"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Finding Best Sensors for Visualization")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    vertices, stats = load_data(args.graph_dir, args.data_dir)
    print(f"  Loaded {len(vertices)} sensors")

    # Analyze
    print("\nAnalyzing sensors...")
    vertices = analyze_sensors(vertices, stats)

    # Summary by freeway
    print("\n" + "=" * 60)
    print("  SENSORS BY FREEWAY")
    print("=" * 60)

    fwy_summary = (
        vertices.groupby("Fwy")
        .agg({"Type": "count", "avg_flow": "mean"})
        .rename(columns={"Type": "count"})
    )

    fwy_summary["priority"] = fwy_summary.index.map(
        lambda x: PRIORITY_FREEWAYS.get(x, {}).get("priority", 5)
    )
    fwy_summary["name"] = fwy_summary.index.map(
        lambda x: PRIORITY_FREEWAYS.get(x, {}).get("name", "Other")
    )
    fwy_summary = fwy_summary.sort_values(
        ["priority", "count"], ascending=[True, False]
    )

    print(f"\n{'Fwy':<6} {'Name':<22} {'Sensors':>8} {'Priority':>10}")
    print("-" * 50)
    for fwy, row in fwy_summary.iterrows():
        print(
            f"{int(fwy):<6} {row['name']:<22} {int(row['count']):>8} {int(row['priority']):>10}"
        )

    # Get recommendations
    print("\n" + "=" * 60)
    print("  RECOMMENDED SENSORS")
    print("=" * 60)

    recs = get_recommendations(vertices)

    for category, sensor_ids in recs.items():
        print_sensor_details(vertices, sensor_ids, category)

    # Top picks summary
    print("\n" + "=" * 60)
    print("  TOP PICKS FOR VISUALIZATIONS")
    print("=" * 60)

    # Collect best from each major freeway
    top_picks = []
    for fwy in [405, 5, 10, 101, 110]:
        key = f"Fwy {fwy} ({PRIORITY_FREEWAYS[fwy]['name']})"
        if key in recs and recs[key]:
            top_picks.append(recs[key][0])

    # Add one from each interesting location
    for loc in ["East LA Interchange", "Sepulveda Pass", "LAX Area", "DTLA"]:
        key = f"Location: {loc}"
        if key in recs and recs[key]:
            if recs[key][0] not in top_picks:
                top_picks.append(recs[key][0])

    print(f"\n  Suggested --sensors argument:")
    print(f"  --sensors {','.join(map(str, top_picks[:10]))}")

    print(f"\n  Individual sensor details:")
    for sid in top_picks[:10]:
        row = vertices.loc[sid]
        loc = row.get("location", "")
        loc_str = f" [{loc}]" if loc else ""
        print(
            f"    {sid}: Fwy {int(row['Fwy'])} ({row['fwy_name']}), "
            f"{row['Type']}, {row['Dir']}{loc_str}"
        )

    # Attention map suggestions
    print("\n" + "=" * 60)
    print("  SUGGESTIONS FOR --target-sensor")
    print("=" * 60)

    suggestions = {
        "I-405 Sepulveda Pass (rush hour bottleneck)": vertices[
            (vertices["Fwy"] == 405) & (vertices["Type"] == "ML")
        ]
        .head(3)
        .index.tolist(),
        "East LA Interchange (complex junction)": vertices[
            vertices["location"] == "East LA Interchange"
        ]
        .head(3)
        .index.tolist(),
        "I-10 near DTLA (high volume)": vertices[
            (vertices["Fwy"] == 10) & (vertices["Type"] == "ML")
        ]
        .head(3)
        .index.tolist(),
        "On-ramp (see how ramps affect mainline)": vertices[
            (vertices["Type"] == "OR") & (vertices["fwy_priority"] <= 2)
        ]
        .head(3)
        .index.tolist(),
    }

    for desc, ids in suggestions.items():
        if ids:
            print(f"\n  {desc}:")
            print(f"    --target-sensor {ids[0]}")

    # Save if requested
    if args.output:
        vertices.to_csv(args.output)
        print(f"\n  Saved analysis to {args.output}")

    print("\n" + "=" * 60)
    print("  QUICK COPY-PASTE COMMANDS")
    print("=" * 60)

    sensors_str = ",".join(map(str, top_picks[:5]))
    target = top_picks[0] if top_picks else 500

    print(f"""
  # Time series for top sensors
  python model_viz.py --checkpoint model.safetensors --viz timeseries --sensors {sensors_str}
  
  # Attention map for I-405 sensor
  python model_viz.py --checkpoint model.safetensors --viz attention-map --target-sensor {target}
  
  # Temporal dynamics (rush hour analysis)
  python model_viz.py --checkpoint model.safetensors --viz temporal-dynamics --n-batches 100
  
  # Error map (full network)
  python model_viz.py --checkpoint model.safetensors --viz error-map --n-batches 20
""")


if __name__ == "__main__":
    main()
