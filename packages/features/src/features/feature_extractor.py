import abc
from typing import NamedTuple, cast
import numpy as np
from datasets import Dataset
from tqdm import tqdm
import polars as pl
import numbers

Feature = float | int | np.ndarray


class FeatureExtractor(abc.ABC):
    @abc.abstractmethod
    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]: ...

    @abc.abstractmethod
    def num_features(self, columns: list[str]) -> int: ...


class DiscreteFeatureStatistic(NamedTuple):
    categories: list[str]


class ContinuousFeatureStatistic(NamedTuple):
    mean: float
    std: float
    min: float
    max: float


class Statistics(NamedTuple):
    discrete: dict[str, DiscreteFeatureStatistic]
    continuous: dict[str, ContinuousFeatureStatistic]


def calculate_statistics(data: Dataset) -> Statistics:
    discrete: dict[str, DiscreteFeatureStatistic] = {}
    continuous: dict[str, ContinuousFeatureStatistic] = {}
    df = cast(pl.DataFrame, data.to_polars())
    for col in tqdm(df.schema.names()):
        col_series = df[col]
        if col_series.dtype.is_numeric():
            # You might also want to drop nulls here explicitly:
            # s = col_series.drop_nulls()
            s = col_series
            continuous[col] = ContinuousFeatureStatistic(
                mean=cast(float, s.mean()),
                std=cast(float, s.std()),
                min=cast(float, s.min()),
                max=cast(float, s.max()),
            )
        elif col_series.dtype == pl.Utf8:
            categories = list(col_series.unique().to_list())
            discrete[col] = DiscreteFeatureStatistic(categories=categories)

    return Statistics(discrete=discrete, continuous=continuous)


# ---------- DEBUG HELPER ----------


def _assert_all_finite(arr: np.ndarray, where: str, col: str):
    if not np.isfinite(arr).all():
        bad = ~np.isfinite(arr)
        bad_vals = arr[bad]
        raise ValueError(
            f"Non-finite values detected in {where} for column '{col}'. "
            f"Example values: {bad_vals[:10]}"
        )


class MinMaxFeatureExtractor(FeatureExtractor):
    """Extract features by scaling data to a given range using min-max scaling"""

    def __init__(
        self,
        statistics: dict[str, ContinuousFeatureStatistic],
    ):
        self.statistics = statistics

    def extract_features(self, columns, data) -> dict[str, Feature]:
        ret: dict[str, Feature] = {}
        for col in columns:
            # BUGFIX: use the correct column key
            statistic = self.statistics.get(col)
            if not statistic:
                raise ValueError(f"Statistics for column {col} not provided.")

            max_ = statistic.max
            min_ = statistic.min
            val = data[col]

            if isinstance(val, list):
                if not isinstance(val[0], numbers.Number):
                    raise ValueError(
                        f"MinMaxFeatureExtractor expects numeric values for column {col}."
                    )
            else:
                raise ValueError(
                    f"MinMaxFeatureExtractor expects list of numeric values for column {col}."
                )

            arr = np.asarray(val, dtype=np.float32)
            _assert_all_finite(arr, "MinMaxFeatureExtractor input", col)

            if max_ - min_ == 0:
                # degenerate: no scaling
                scaled = arr
            else:
                scaled = (arr - min_) / (max_ - min_)

            _assert_all_finite(scaled, "MinMaxFeatureExtractor output", col)
            # (nbatch, 1)
            ret[col] = scaled.reshape(-1, 1)

        return ret

    def num_features(self, columns: list[str]) -> int:
        return len(columns)


class SdtdFeatureExtractor(FeatureExtractor):
    """Extract features by standardizing data using z-score normalization"""

    def __init__(
        self,
        statistics: dict[str, ContinuousFeatureStatistic],
    ):
        self.statistics = statistics

    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]:
        ret: dict[str, Feature] = {}
        for col in columns:
            statistic = self.statistics.get(col)
            if not statistic:
                raise ValueError(f"Statistics for column {col} not provided.")

            mean = statistic.mean
            std = statistic.std
            val = data[col]

            if isinstance(val, list):
                if not isinstance(val[0], numbers.Number):
                    raise ValueError(
                        f"SdtdFeatureExtractor expects numeric values for column {col}."
                    )
            else:
                raise ValueError(
                    f"SdtdFeatureExtractor expects list of numeric values for column {col}."
                )

            arr = np.asarray(val, dtype=np.float32)
            _assert_all_finite(arr, "SdtdFeatureExtractor input", col)

            if std == 0:
                raise ValueError(
                    f"Standard deviation is zero for column {col}, cannot standardize."
                )

            scaled = (arr - mean) / std
            _assert_all_finite(scaled, "SdtdFeatureExtractor output", col)

            # (nbatch, 1) array
            ret[col] = scaled.reshape(-1, 1)

        return ret

    def num_features(self, columns: list[str]) -> int:
        return len(columns)


class IdentityFeatureExtractor(FeatureExtractor):
    """A feature extractor that returns the data unchanged."""

    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]:
        # You might want to assert here too:
        for col in columns:
            arr = np.asarray(data[col])
            _assert_all_finite(arr, "IdentityFeatureExtractor", col)
        return data

    def num_features(self, columns: list[str]) -> int:
        return len(columns)


class OneHotFeatureExtractor(FeatureExtractor):
    """Extract features using one-hot encoding for categorical variables"""

    def __init__(self, categories: list[str]):
        self.categories = categories

    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]:
        ret: dict[str, Feature] = {}
        for column in columns:
            val = data[column]

            if isinstance(val, list):
                if not isinstance(val[0], str):
                    raise ValueError(
                        f"OneHotFeatureExtractor expects string values for column {column}."
                    )
            else:
                raise ValueError(
                    f"OneHotFeatureExtractor expects list of string values for column {column}."
                )

            encoded = np.zeros((len(val), len(self.categories)), dtype=np.uint8)
            for i, v in enumerate(val):
                index = self.categories.index(v)
                encoded[i, index] = 1
            ret[column] = encoded

        return ret

    def num_features(self, columns: list[str]) -> int:
        return len(self.categories)
