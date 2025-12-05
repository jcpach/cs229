from typing import List, cast
import numpy as np
from datetime import datetime
from sklearn.preprocessing import SplineTransformer
import holidays
import abc

from .feature_extractor import Feature, FeatureExtractor


class CyclicalFeatureExtractor(FeatureExtractor, abc.ABC):
    """Abstract base class for extracting cyclical features from timestamps (batched)."""

    @abc.abstractmethod
    def get_hour_features(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Args:
            timestamp: list of datetimes of length B

        Returns:
            np.ndarray of shape (B, H) with hour-related features
        """
        ...

    @abc.abstractmethod
    def get_day_of_week_features(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Args:
            timestamp: list of datetimes of length B

        Returns:
            np.ndarray of shape (B, D) with day-of-week-related features
        """
        ...

    @abc.abstractmethod
    def get_month_features(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Args:
            timestamp: list of datetimes of length B

        Returns:
            np.ndarray of shape (B, M) with month-related features
        """
        ...

    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]:
        if len(columns) != 1:
            raise ValueError(
                "CyclicalFeatureExtractor expects a single timestamp column."
            )

        timestamp = data[columns[0]]

        if not isinstance(timestamp, list) or not timestamp:
            raise ValueError(
                f"CyclicalFeatureExtractor expects a non-empty list of datetimes. Got: {type(timestamp)}"
            )
        if not isinstance(timestamp[0], datetime):
            raise ValueError(
                f"Timestamp list must contain datetime objects. Got {type(timestamp[0])}"
            )

        ts_list = cast(List[datetime], timestamp)

        return {
            "hour_features": self.get_hour_features(ts_list),  # (B, H)
            "day_of_week_features": self.get_day_of_week_features(ts_list),  # (B, D)
            "month_features": self.get_month_features(ts_list),  # (B, M)
        }

    def num_features(self, columns: list[str]) -> int:
        """
        Per-sample feature count (independent of batch size).
        """
        dummy = [datetime.now()]
        hour_features = self.get_hour_features(dummy).shape[1]
        day_features = self.get_day_of_week_features(dummy).shape[1]
        month_features = self.get_month_features(dummy).shape[1]
        return hour_features + day_features + month_features


class TrignometricCyclicalFeatureExtractor(CyclicalFeatureExtractor):
    """Extract cyclical features using sine and cosine transformations (batched)."""

    def get_hour_features(self, timestamp: list[datetime]) -> np.ndarray:
        # B-length array of hours
        hours = np.fromiter((ts.hour for ts in timestamp), dtype=np.float32)
        hour_rad = 2.0 * np.pi * hours / 24.0
        # (B, 2): sin, cos
        return np.stack([np.sin(hour_rad), np.cos(hour_rad)], axis=1)

    def get_day_of_week_features(self, timestamp: list[datetime]) -> np.ndarray:
        days = np.fromiter((ts.weekday() for ts in timestamp), dtype=np.float32)
        day_rad = 2.0 * np.pi * days / 7.0
        # (B, 2): sin, cos
        return np.stack([np.sin(day_rad), np.cos(day_rad)], axis=1)

    def get_month_features(self, timestamp: list[datetime]) -> np.ndarray:
        months = np.fromiter((ts.month for ts in timestamp), dtype=np.float32)
        month_rad = 2.0 * np.pi * months / 12.0
        # (B, 2): sin, cos
        return np.stack([np.sin(month_rad), np.cos(month_rad)], axis=1)


class SplineCyclicalFeatureExtractor(CyclicalFeatureExtractor):
    """Extract cyclical features using spline transformations (batched)."""

    def __init__(self):
        self.hour_spline_transformer = self._periodic_spline_transformer(
            24, n_splines=12
        )
        self.day_spline_transformer = self._periodic_spline_transformer(7, n_splines=3)
        self.month_spline_transformer = self._periodic_spline_transformer(
            24, n_splines=12
        )

    @staticmethod
    def _periodic_spline_transformer(
        period: int, n_splines: int | None = None, degree: int = 3
    ) -> SplineTransformer:
        if n_splines is None:
            n_splines = period
        n_knots = n_splines + 1  # periodic and include_bias is True
        return SplineTransformer(
            degree=degree,
            n_knots=n_knots,
            knots=np.linspace(0, period, n_knots).reshape(n_knots, 1),
            extrapolation="periodic",
            include_bias=True,
        )

    def get_hour_features(self, timestamp: list[datetime]) -> np.ndarray:
        # (B, 1)
        hour = np.array([[ts.hour] for ts in timestamp], dtype=np.float32)
        hour_spline = self.hour_spline_transformer.fit_transform(hour)
        # (B, H)
        return hour_spline

    def get_day_of_week_features(self, timestamp: list[datetime]) -> np.ndarray:
        day = np.array([[ts.weekday()] for ts in timestamp], dtype=np.float32)
        day_spline = self.day_spline_transformer.fit_transform(day)
        # (B, D)
        return day_spline

    def get_month_features(self, timestamp: list[datetime]) -> np.ndarray:
        month = np.array([[ts.month] for ts in timestamp], dtype=np.float32)
        # Example: using a non-periodic spline here as in your original code
        month_spline = SplineTransformer(
            n_knots=5, degree=3, include_bias=False
        ).fit_transform(month)
        # (B, M)
        return month_spline


class TemporalFeatureExtractor(FeatureExtractor):
    """
    Extract temporal features from timestamps including holidays, time-of-day, and day-of-week.

    Only supports batched timestamps: data[column] must be a list[datetime].
    """

    def __init__(
        self,
        holiday_subdiv="CA",
        holiday_years=range(2024, 2025),
        cyclical_features_mode: CyclicalFeatureExtractor = TrignometricCyclicalFeatureExtractor(),
    ):
        self.cyclical_features_mode = cyclical_features_mode
        self.us_holidays = holidays.US(
            subdiv=holiday_subdiv,
            years=holiday_years,
        )

    def get_hour_features(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Extract cyclical hour-of-day features (0-23).
        Returns shape (B, H).
        """
        return self.cyclical_features_mode.get_hour_features(timestamp)

    def get_day_of_week_features(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Extract cyclical day-of-week features (0=Monday, 6=Sunday).
        Returns shape (B, D).
        """
        return self.cyclical_features_mode.get_day_of_week_features(timestamp)

    def get_workday_feature(self, timestamp: list[datetime]) -> np.ndarray:
        """
        Get whether the day is a weekday (1) or weekend (0).

        Args:
            timestamp: list[datetime] of length B

        Returns:
            np.ndarray of shape (B,) with 0/1
        """
        return np.fromiter(
            (1 if ts.weekday() < 5 else 0 for ts in timestamp),
            dtype=np.float32,
            count=len(timestamp),
        )

    def extract_features(
        self, columns: list[str], data: dict[str, Feature]
    ) -> dict[str, Feature]:
        if len(columns) != 1:
            raise ValueError(
                "TemporalFeatureExtractor expects a single timestamp column."
            )

        timestamp = data[columns[0]]

        if not isinstance(timestamp, list) or not timestamp:
            raise ValueError(
                f"TemporalFeatureExtractor expects a non-empty list of datetimes. Got: {type(timestamp)}"
            )
        if not isinstance(timestamp[0], datetime):
            raise ValueError(
                f"Timestamp list must contain datetime objects. Got {type(timestamp[0])}"
            )

        ts_list = cast(List[datetime], timestamp)
        B = len(ts_list)

        features: dict[str, Feature] = {}

        # Cyclical features (batched)
        # shapes: (B, H), (B, D)
        features["hour_features"] = self.get_hour_features(ts_list)
        features["day_of_week_features"] = self.get_day_of_week_features(ts_list)
        features["month_features"] = self.cyclical_features_mode.get_month_features(
            ts_list
        )

        # Workday feature: (B,)
        features["is_workday"] = self.get_workday_feature(ts_list)

        # Holiday feature: (B,)
        is_holiday = np.fromiter(
            (1 if ts.date() in self.us_holidays else 0 for ts in ts_list),
            dtype=np.float32,
            count=B,
        )
        features["is_holiday"] = is_holiday

        return features

    def num_features(self, columns: list[str]) -> int:
        # Cyclical features + is_workday + is_holiday (per sample)
        cyclical_count = (
            self.cyclical_features_mode.num_features(columns)
            if len(columns) == 1
            else 0
        )
        return cyclical_count + 2
