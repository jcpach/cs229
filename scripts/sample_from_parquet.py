import polars as pl
from pathlib import Path
from tqdm import tqdm
import argparse


def sample_single_file(
    file_path: Path, sample_rate: float, block_days: int
) -> pl.DataFrame:
    """Sample from a single parquet file"""
    # Load one file
    df = pl.read_parquet(file_path)

    # Sort by station and timestamp
    df = df.sort(["station", "timestamp"])

    # Sample using dense block strategy
    df_sampled = dense_block_sample_per_sensor(df, sample_rate, block_days)

    return df_sampled


def dense_block_sample_per_sensor(
    df: pl.DataFrame, sample_rate=0.01, block_days=7
) -> pl.DataFrame:
    """
    Dense block sampling per sensor using Polars
    Assumes df is already sorted by station, timestamp

    Args:
        df: Polars DataFrame (sorted by station, timestamp)
        sample_rate: Fraction of data to keep
        block_days: Minimum days per block (7 for weekly lags)

    Returns:
        Sampled Polars DataFrame with temporal continuity
    """
    # Calculate samples per block (5-min intervals)
    samples_per_block_period = block_days * 24 * 12

    # Add row number within each station
    df = df.with_columns([pl.int_range(pl.len()).over("station").alias("row_num")])

    # Build sampling mask for each station
    def sample_station_blocks(station_group):
        station_size = len(station_group)
        target_samples = int(station_size * sample_rate)

        if target_samples == 0:
            return station_group.head(0)  # Empty

        if target_samples < samples_per_block_period:
            # Small stations: take first N
            return station_group.head(target_samples)

        # Calculate blocks
        num_blocks = max(1, target_samples // samples_per_block_period)
        block_spacing = station_size // num_blocks

        # Generate indices
        indices = []
        for i in range(num_blocks):
            block_start = i * block_spacing
            block_end = min(block_start + samples_per_block_period, station_size)
            indices.extend(range(block_start, block_end))

        indices = indices[:target_samples]

        # Filter by row numbers
        return station_group.filter(pl.col("row_num").is_in(indices))

    # Apply sampling per station
    df_sampled = df.group_by("station", maintain_order=True).map_groups(
        sample_station_blocks
    )

    # Drop temporary column
    df_sampled = df_sampled.drop("row_num")

    return df_sampled


def create_train_dev_test_splits(
    df: pl.DataFrame, train_ratio=0.8, dev_ratio=0.1, test_ratio=0.1
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Create temporal splits per sensor using Polars

    Ensures each sensor appears in all splits with proper temporal ordering
    """
    assert abs(train_ratio + dev_ratio + test_ratio - 1.0) < 1e-6, (
        "Ratios must sum to 1"
    )

    print("\nCreating train/dev/test splits per sensor...")

    # Add row numbers within each station
    df = df.with_columns(
        [
            pl.int_range(pl.len()).over("station").alias("row_num"),
            pl.len().over("station").alias("total_rows"),
        ]
    )

    # Calculate split points
    df = df.with_columns(
        [
            (pl.col("total_rows") * train_ratio).cast(pl.Int64).alias("train_end"),
            (pl.col("total_rows") * (train_ratio + dev_ratio))
            .cast(pl.Int64)
            .alias("dev_end"),
        ]
    )

    # Split using row numbers
    train_df = df.filter(pl.col("row_num") < pl.col("train_end"))
    dev_df = df.filter(
        (pl.col("row_num") >= pl.col("train_end"))
        & (pl.col("row_num") < pl.col("dev_end"))
    )
    test_df = df.filter(pl.col("row_num") >= pl.col("dev_end"))

    # Drop temporary columns (Polars returns new DataFrames)
    train_df = train_df.drop(["row_num", "total_rows", "train_end", "dev_end"])
    dev_df = dev_df.drop(["row_num", "total_rows", "train_end", "dev_end"])
    test_df = test_df.drop(["row_num", "total_rows", "train_end", "dev_end"])

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_df):,} ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"  Dev:   {len(dev_df):,} ({len(dev_df) / len(df) * 100:.1f}%)")
    print(f"  Test:  {len(test_df):,} ({len(test_df) / len(df) * 100:.1f}%)")

    return train_df, dev_df, test_df


def save_as_parquet(train_df, dev_df, test_df, output_path):
    """Save splits as parquet files"""
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving parquet files to: {output_path}")

    train_df.write_parquet(output_path / "train.parquet")
    dev_df.write_parquet(output_path / "dev.parquet")
    test_df.write_parquet(output_path / "test.parquet")

    print("✅ Parquet files saved successfully!")


def main():
    parser = argparse.ArgumentParser(
        description="Sample from parquet files with dense block sampling (file-by-file for low memory)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Default paths relative to the project structure
    dataset_dir = Path(__file__).parent.parent.parent / "dataset"

    parser.add_argument(
        "--input",
        type=Path,
        default=dataset_dir / "final",
        help="Directory containing date-partitioned parquet files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=dataset_dir / "sampled_1pct_raw",
        help="Output directory for sampled dataset",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=0.01,
        help="Fraction of data to keep per file (0.01 = 1%%)",
    )
    parser.add_argument(
        "--block-days",
        type=int,
        default=7,
        help="Minimum days per block (7 enables weekly lags)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of FILES for training set",
    )
    parser.add_argument(
        "--dev-ratio", type=float, default=0.1, help="Fraction of FILES for dev set"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.1, help="Fraction of FILES for test set"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("=" * 60)
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Sample rate per file: {args.sample_rate * 100:.1f}%")
    print(f"Block size: {args.block_days} days")
    print(
        f"File splits: {args.train_ratio:.1%} / {args.dev_ratio:.1%} / {args.test_ratio:.1%}"
    )
    print("=" * 60)
    print()

    # Get all parquet files (sorted chronologically)
    parquet_files = sorted(args.input.glob("*.parquet"))

    if not parquet_files:
        print(f"❌ No parquet files found in {args.input}")
        return

    print(f"Found {len(parquet_files)} parquet files")
    print(f"\nProcessing files and sampling per sensor...")

    # Create output directory
    output_path = args.output
    output_path.mkdir(parents=True, exist_ok=True)

    # Process all files and accumulate sampled data
    sampled_chunks = []

    for file in tqdm(parquet_files, desc="Sampling files"):
        # Sample from this file
        df_sampled = sample_single_file(file, args.sample_rate, args.block_days)

        if len(df_sampled) > 0:
            sampled_chunks.append(df_sampled)

        # Free memory
        del df_sampled

    # Concatenate all sampled data
    print(f"\nConcatenating {len(sampled_chunks)} chunks...")
    df_sampled = pl.concat(sampled_chunks)
    del sampled_chunks

    print(f"Total sampled: {len(df_sampled):,} samples")

    # CRITICAL: Sort by station and timestamp after concatenation
    # This ensures temporal order is preserved within each sensor
    print(f"Sorting by station, timestamp...")
    df_sampled = df_sampled.sort(["station", "timestamp"])

    # Now split per sensor temporally
    print(
        f"\nSplitting per sensor temporally ({args.train_ratio:.0%}/{args.dev_ratio:.0%}/{args.test_ratio:.0%})..."
    )
    train_df, dev_df, test_df = create_train_dev_test_splits(
        df_sampled,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
    )

    # Free memory
    del df_sampled

    # Save splits
    print(f"\nSaving splits to: {output_path}")

    train_file = output_path / "train.parquet"
    print(f"  Saving train ({len(train_df):,} samples)...")
    train_df.write_parquet(train_file)
    del train_df

    dev_file = output_path / "dev.parquet"
    print(f"  Saving dev ({len(dev_df):,} samples)...")
    dev_df.write_parquet(dev_file)
    del dev_df

    test_file = output_path / "test.parquet"
    print(f"  Saving test ({len(test_df):,} samples)...")
    test_df.write_parquet(test_file)
    del test_df

    print("\n" + "=" * 60)
    print("✅ Sampling complete!")
    print("=" * 60)
    print(f"\nOutput saved to: {output_path}")


if __name__ == "__main__":
    main()
