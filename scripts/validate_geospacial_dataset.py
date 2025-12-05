#!/usr/bin/env python
import polars as pl
from pathlib import Path

# =========================
# CONFIG
# =========================

DST_DIR = Path("../../dataset/windowed_1_hour")  # where windowed parquet files live
VERTICES_CSV = Path("../../dataset/adjacency_matrix_v2_cleaned/vertices.csv")

# Must match your preprocessing script
T_PAST = 12
T_FUTURE = 12

FEATURE_COLS = [
    "total_flow",
    "avg_occupancy",
    "avg_speed",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "snowfall",
]

# Features that *depend on the physical sensor* and must be 0 if mask == 0
SENSOR_FEATURE_COLS = [
    "total_flow",
    "avg_occupancy",
    "avg_speed",
]

# =========================
# SETUP
# =========================


def load_node_order() -> list[str]:
    df = pl.read_csv(VERTICES_CSV)
    if "station_id" not in df.columns:
        raise ValueError(f"'station_id' column not found in {VERTICES_CSV}")
    return df["station_id"].cast(pl.Utf8).to_list()


NODE_ORDER = load_node_order()
S = len(NODE_ORDER)  # number of sensors
F = len(FEATURE_COLS)  # number of features

# indices of sensor-dependent features inside each feature vector X[i]
SENSOR_FEAT_IDXS = [FEATURE_COLS.index(c) for c in SENSOR_FEATURE_COLS]

# =========================
# VALIDATION HELPERS
# =========================


def check_row_shapes(row_idx: int, x, y, mask):
    """
    Expected shapes:

      X: list of length T_PAST * S,
         each element is a list[float] of length F.

      Y: flat list[float] of length T_FUTURE * S.

      mask: flat list[int] of length T_PAST * S.
    """
    errors = []

    # ----- X checks -----
    if not isinstance(x, list):
        errors.append(f"row {row_idx}: X is not a list (got {type(x)})")
        return errors  # other checks will likely fail too

    if not all(isinstance(v, list) for v in x):
        errors.append(
            f"row {row_idx}: X should be list[list[float]], but some elements are not lists"
        )
        return errors

    expected_x_outer = T_PAST * S
    if len(x) != expected_x_outer:
        errors.append(
            f"row {row_idx}: len(X)={len(x)}, expected {expected_x_outer} "
            f"(T_PAST={T_PAST} * S={S})"
        )
    else:
        # Check inner feature length (sample some vectors)
        for j, vec in enumerate(x[: min(len(x), 5 * S)]):
            if len(vec) != F:
                errors.append(f"row {row_idx}: len(X[{j}])={len(vec)}, expected F={F}")
                break

    # ----- Y checks -----
    if not isinstance(y, list):
        errors.append(f"row {row_idx}: Y is not a list (got {type(y)})")
    else:
        expected_y_len = T_FUTURE * S
        if len(y) != expected_y_len:
            errors.append(
                f"row {row_idx}: len(Y)={len(y)}, expected {expected_y_len} "
                f"(T_FUTURE={T_FUTURE} * S={S})"
            )

    # ----- mask checks -----
    if not isinstance(mask, list):
        errors.append(f"row {row_idx}: mask is not a list (got {type(mask)})")
    else:
        expected_mask_len = T_PAST * S
        if len(mask) != expected_mask_len:
            errors.append(
                f"row {row_idx}: len(mask)={len(mask)}, expected {expected_mask_len} "
                f"(T_PAST={T_PAST} * S={S})"
            )

    return errors


def check_mask_values(row_idx: int, mask):
    """
    Verify mask entries are 0 or 1.
    """
    errors = []
    bad_vals = [v for v in mask if v not in (0, 1)]
    if bad_vals:
        errors.append(
            f"row {row_idx}: mask contains values other than 0/1, e.g. {bad_vals[:10]}"
        )
    return errors


def check_zero_padding_for_missing_sensors(row_idx: int, x, mask):
    """
    For each index i in [0, T_PAST * S):

      - If mask[i] == 0, then all *sensor-dependent* features in X[i]
        (total_flow, avg_occupancy, avg_speed) must be 0.

      Weather features (temperature_2m, precipitation, wind_speed_10m, snowfall)
      are allowed to be non-zero even if the sensor is "missing".
    """
    errors = []

    if len(x) != T_PAST * S or len(mask) != T_PAST * S:
        # Shape errors are handled separately; skip consistency check here.
        return errors

    for i, m_val in enumerate(mask):
        if m_val == 0:
            vec = x[i]
            for f_idx in SENSOR_FEAT_IDXS:
                val = vec[f_idx]
                if val != 0:
                    errors.append(
                        f"row {row_idx}: mask=0 at index {i} but X[{i}][{f_idx}]={val} "
                        f"(feature={FEATURE_COLS[f_idx]}) != 0"
                    )
                    # No need to spam too many feature-level errors for this row
                    break

    return errors


# =========================
# MAIN VALIDATION LOOP
# =========================


def validate_file(path: Path, max_rows: int | None = 100):
    """
    Validate a single parquet file.
    max_rows: limit rows per file for speed (None = all rows).
    """
    print(f"\nValidating {path} ...")
    df = pl.read_parquet(path)

    required_cols = {"start_timestamp", "X", "Y", "mask"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"  ERROR: missing required columns: {missing}")
        return False

    # Sample rows to validate
    if max_rows is not None and len(df) > max_rows:
        df_sample = df.head(max_rows)
        print(f"  Using first {max_rows} rows out of {len(df)} for validation")
    else:
        df_sample = df

    all_errors = []
    for i, row in enumerate(df_sample.iter_rows(named=True)):
        x = row["X"]
        y = row["Y"]
        mask = row["mask"]

        errs = []
        errs.extend(check_row_shapes(i, x, y, mask))
        if not errs:  # only run deeper checks if basic shape is OK
            errs.extend(check_mask_values(i, mask))
            errs.extend(check_zero_padding_for_missing_sensors(i, x, mask))

        all_errors.extend(errs)

        # Stop early if there are many issues
        if len(all_errors) > 50:
            all_errors.append("... too many errors, stopping early for this file")
            break

    if all_errors:
        print("  ❌ Validation FAILED. Errors:")
        for e in all_errors[:50]:
            print("   -", e)
        return False
    else:
        print("  ✅ Validation passed for this file.")
        return True


def main():
    if not DST_DIR.exists():
        raise FileNotFoundError(f"{DST_DIR} does not exist")

    files = sorted(DST_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {DST_DIR}")

    print(f"Detected {len(files)} parquet files in {DST_DIR}")
    print(
        f"S (sensors) = {S}, F (features) = {F}, "
        f"T_PAST = {T_PAST}, T_FUTURE = {T_FUTURE}"
    )
    print(f"Sensor-dependent features: {SENSOR_FEATURE_COLS}")

    ok_count = 0
    for f in files:
        ok = validate_file(f, max_rows=200)  # tweak max_rows if you want
        if ok:
            ok_count += 1

    print("\n============================")
    print(f"Validation OK for {ok_count}/{len(files)} files.")
    if ok_count == len(files):
        print("🎉 All files passed the validation checks.")
    else:
        print("⚠️ Some files failed. See logs above for details.")


if __name__ == "__main__":
    main()
