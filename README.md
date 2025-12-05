# Traffic Flow Prediction - CS229 Project

Spatio-temporal traffic flow prediction using PeMS-D7 California highway data. Compares traditional baselines (Linear, Poisson, XGBoost) with a spatial-temporal transformer using graph attention networks.

## Project Structure

```
train/
├── models/                    # Model architectures
│   ├── neural/               # ST-Transformer-GATv2, GraphWaveNet
│   └── linear_regression/    # PyTorch linear baseline
├── packages/                  # Shared utilities
│   ├── features/             # Feature extraction
│   ├── geospacial/           # Spatiotemporal dataset loaders
│   ├── metrics/              # Evaluation metrics
│   └── trainer/              # Training utilities
├── scripts/                   # Data processing & visualization
│   ├── config.py             # Shared configuration
│   ├── build_dataset.py      # Build tensor dataset
│   ├── build_pems_d7_osm_adjacency.py  # Build graph adjacency
│   └── *.py                  # Visualization scripts
├── linear_train.py           # Ridge regression baseline
├── poisson_train.py          # Poisson regression baseline
├── xgboost_train.py          # XGBoost baseline
├── poisson_hmm.py            # Poisson HMM baseline
├── neural_train.py           # ST-Transformer training
└── evaluate_all_models.py    # Unified evaluation
```

## Setup

````bash
# Install dependencies with uv
uv sync

## Building the Dataset

### 1. Build Graph Adjacency Matrix

First, construct the sensor network graph from PeMS metadata and OpenStreetMap data:

```bash
cd scripts

# Using default paths (../dataset/)
uv run build_pems_d7_osm_adjacency.py

# Or specify paths explicitly
uv run build_pems_d7_osm_adjacency.py \
    --pems-meta /path/to/d07_text_meta_2023_12_22.txt \
    --osm-path /path/to/export.osm \
    --output-dir /path/to/adjacency_matrix_v2
````

**Required input files:**

- PeMS metadata TSV (`d07_text_meta_2023_12_22.txt`) - Station locations and types
- OSM export (`export.osm`) - Highway geometry for motorway + motorway_link

**Outputs:**

- `adjacency_binary.npz` - Sparse adjacency matrix (CSR format)
- `vertices.csv` - Station metadata aligned with matrix indices
- `edge_index.npy` - Edge list [2, E] for PyTorch Geometric
- `edge_weight.npy` - Normalized edge weights [0, 1]
- `X.npy` - Node feature matrix

### 2. Build Tensor Dataset

Convert Parquet time series data into compressed tensors for efficient training:

```bash
cd scripts

# Build training set (computes normalization statistics)
python build_dataset.py \
    --parquet "../dataset/parquet/train/*.parquet" \
    --output ../dataset/tensors/train \
    --graph-dir ../dataset/adjacency_matrix_v2_cleaned

# Build dev set (uses train's normalization)
python build_dataset.py \
    --parquet "../dataset/parquet/dev/*.parquet" \
    --output ../dataset/tensors/dev \
    --graph-dir ../dataset/adjacency_matrix_v2_cleaned \
    --norm-from ../dataset/tensors/train

# Build test set
python build_dataset.py \
    --parquet "../dataset/parquet/test/*.parquet" \
    --output ../dataset/tensors/test \
    --graph-dir ../dataset/adjacency_matrix_v2_cleaned \
    --norm-from ../dataset/tensors/train

# Verify alignment with graph
python build_dataset.py \
    --parquet "../dataset/parquet/train/*.parquet" \
    --output ../dataset/tensors/train \
    --graph-dir ../dataset/adjacency_matrix_v2_cleaned \
    --verify
```

**Outputs per split:**

- `tensors.npz` - Compressed X (features), y (targets), mask
- `norm_stats.npz` - Normalization statistics (train only)
- `timestamps.npy` - Timestamp array
- `metadata.json` - Dataset metadata

**Tensor shapes:**

- X: `(T, S, 14)` - T timesteps, S sensors, 14 features
- y: `(T, S, 1)` - Target flow values
- mask: `(T, S, 1)` - Valid data mask (1=valid, 0=missing)

**Features (14 total):**

1. `total_flow` - Vehicle count per 5 minutes
2. `avg_occupancy` - Lane occupancy [0, 1]
3. `avg_speed` - Average speed (mph)
4. `temperature_2m` - Temperature (°C)
5. `precipitation` - Precipitation (mm)
6. `wind_speed_10m` - Wind speed (m/s)
7. `holiday` - Holiday indicator
8. `workday` - Workday indicator
9. `dow_sin`
10. `dow_cos` - Day of week (cyclical)
11. `hour_sin`
12. `hour_cos` - Hour of day (cyclical)
13. `month_sin`
14. `month_cos` - Month (cyclical)

## Training Models

### Linear Regression (Ridge)

Simple baseline using sklearn Ridge regression:

```bash
python linear_train.py
```

**Configuration** (in `linear_train.py`):

- `data_dir`: Path to tensor dataset
- `max_train_samples`: 20M (samples ~6% of data)
- `alpha`: L2 regularization (default: 0.25)

**Output:** `linear_model.pkl`

### Poisson Regression

Count-based regression appropriate for traffic flow:

```bash
python poisson_train.py
```

**Configuration:**

- `alpha`: L2 regularization (default: 1e-4)
- Trains 12 models (one per horizon: 5, 10, ..., 60 minutes)

**Output:** `poisson_model.pkl`

### XGBoost

Gradient boosted trees baseline:

```bash
python xgboost_train.py
```

**Configuration:**

- `n_estimators`: 100 trees per horizon
- `max_depth`: 6
- `learning_rate`: 0.1
- `horizons`: All 12 (5-60 min) or subset like (1, 3, 6, 12)
- `use_gpu`: Set True for CUDA acceleration

**Output:** `xgboost_model.pkl` + `xgboost_model_models/` directory

### ST-Transformer-GATv2 (Neural)

Spatio-temporal transformer with graph attention:

```bash
# Basic training
python neural_train.py \
    --data-dir ../dataset/tensors \
    --adjacency-path ../dataset/adjacency_matrix_v2_cleaned \
    --num-epochs 5 \
    --batch-size 2

# With W&B logging
python neural_train.py \
    --project-name cs229-traffic \
    --num-epochs 10

# Resume from checkpoint
python neural_train.py \
    --resume-from output/checkpoints/checkpoint_5 \
    --start-epoch 5
```

**Key arguments:**
| Argument | Default | Description |
|----------|---------|-------------|
| `--data-dir` | `../dataset/tensors` | Tensor dataset path |
| `--adjacency-path` | `../dataset/adjacency_matrix_v2_cleaned` | Graph directory |
| `--d-model` | 256 | Embedding dimension |
| `--n-heads` | 8 | Attention heads |
| `--n-encoder-layers` | 4 | Encoder layers |
| `--n-decoder-layers` | 2 | Decoder layers |
| `--batch-size` | 2 | Batch size |
| `--lr` | 1e-4 | Learning rate |
| `--num-epochs` | 5 | Training epochs |
| `--warmup-steps` | 800 | LR warmup steps |

**Hyperparameter sweep:**

```bash
# Initialize sweep
python neural_train.py --sweep-init

# Run sweep agent
python neural_train.py --sweep --sweep-id <SWEEP_ID>
```

**Output:** Checkpoints in `output/checkpoints/`

## Evaluation

Compare all models on the test set:

```bash
python evaluate_all_models.py \
    --data-dir ../dataset/tensors \
    --graph-dir ../dataset/adjacency_matrix_v2_cleaned \
    --linear-model linear_model.pkl \
    --poisson-model poisson_model.pkl \
    --xgboost-model xgboost_model.pkl \
    --transformer-model output/checkpoints/checkpoint_10/model.safetensors \
    --output-dir results
```

**Metrics computed:**

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score

**Breakdown by:**

- Prediction horizon (5, 10, ..., 60 minutes)
- Traffic flow range (free flow, moderate, heavy, severe)

## Visualization Scripts

Located in `scripts/`:

```bash
# Model attention visualization
python model_viz.py \
    --checkpoint ../output/checkpoints/model.safetensors \
    --viz attention-map \
    --target-sensor 500

# Model comparison figures
python model_comparison_viz.py \
    --transformer-checkpoint model.safetensors \
    --xgboost-checkpoint ../xgboost_model.pkl \
    --output-dir figures

# Time series comparison
python model_comparison_timeseries.py \
    --transformer-checkpoint model.safetensors \
    --sensor-id 780

# Paper-quality attention figure
python paper_viz.py \
    --checkpoint model.safetensors \
    --target-sensor 500 \
    --output attention_figure.png
```

## Model Architecture

### ST-Transformer-GATv2

```
Input: (B, T_in, S, F) → 12 timesteps × 3033 sensors × 14 features

Encoder:
  - Input projection: F → d_model (256)
  - Spatial embedding: sensor-specific learned embedding
  - Temporal embedding: positional encoding
  - 4× SpatialTemporalLayer:
      - GATv2Conv (spatial attention on graph)
      - Multi-head temporal attention
      - Feed-forward network

Decoder:
  - Future query embedding
  - 2× DecoderBlock:
      - Causal spatial-temporal attention
      - Cross-attention to encoder
      - Feed-forward network

Output: (B, T_out, S, 1) → 12 horizon predictions per sensor
```

### Baseline Features (23 total)

All baseline models (Linear, Poisson, XGBoost) use the same feature set:

1. Last timestep features (14)
2. Mean/std of flow, occupancy, speed over input window (6)
3. Flow trend (last - first) (1)
4. Flow min/max (2)
