from typing import NamedTuple
import numpy as np

from .feature_extractor import Feature, FeatureExtractor


class FeatureSpec(NamedTuple):
    extractor: FeatureExtractor
    feature_names: list[str]


class FeatureSelector:
    __slots__ = (
        "columns",
        "feature_specs",
        "remaining_features",
        "used_columns",
        "not_used_columns",
        "_remaining_feature_names",
        "_spec_offsets",
        "_spec_lengths",
        "_main_length",
        "_remaining_length",
        "_total_features",
    )

    def __init__(
        self,
        columns: list[str],
        feature_specs: list[FeatureSpec],
        remaining_features: FeatureExtractor,
    ):
        self.columns = columns
        self.feature_specs = feature_specs
        self.remaining_features = remaining_features

        # Validate and compute used / unused columns
        unique_columns = {field: None for field in columns}
        used_columns = set()

        for spec in feature_specs:
            for name in spec.feature_names:
                if name not in unique_columns:
                    raise ValueError(f"Feature {name} not in schema.")
                if name in used_columns:
                    raise ValueError(f"Feature {name} used multiple times.")
                used_columns.add(name)

        self.used_columns = used_columns

        # Keep remaining feature names ordered as in the original schema
        remaining_feature_names: list[str] = [
            c for c in columns if c not in used_columns
        ]
        self._remaining_feature_names = remaining_feature_names
        self.not_used_columns = set(remaining_feature_names)

        # Precompute per-spec feature lengths and offsets for fast packing
        spec_lengths: list[int] = []
        spec_offsets: list[int] = []
        offset = 0

        for spec in feature_specs:
            n = spec.extractor.num_features(spec.feature_names)  # per-sample length
            spec_lengths.append(n)
            spec_offsets.append(offset)
            offset += n

        self._spec_lengths = spec_lengths
        self._spec_offsets = spec_offsets
        self._main_length = offset

        # Remaining features total length (per sample)
        if remaining_feature_names:
            self._remaining_length = remaining_features.num_features(
                remaining_feature_names
            )
        else:
            self._remaining_length = 0

        self._total_features = self._main_length + self._remaining_length

    def select(self, data: dict[str, "Feature"]) -> np.ndarray:
        """
        Build a 2D array of shape (batch_size, num_features).

        Assumes that each entry in `data` is batched along axis 0:
          - scalar features: shape (batch_size,)
          - vector features: shape (batch_size, d)
          - etc.

        Returns:
            np.ndarray of shape (batch_size, self.num_features()), dtype float32.
        """
        total_features = self._total_features
        if total_features == 0:
            # No features at all: empty (0, 0) matrix
            return np.empty((0, 0), dtype=np.float32)

        feature_specs = self.feature_specs
        spec_offsets = self._spec_offsets
        spec_lengths = self._spec_lengths

        batch_size = None

        # --- First pass: infer batch_size from the first extracted feature ---
        # We do this in a tiny loop without allocating the big output yet.
        for spec in feature_specs:
            extracted = spec.extractor.extract_features(spec.feature_names, data)
            for v in extracted.values():
                arr = np.asarray(v)
                if arr.ndim == 0:
                    # Single scalar for the whole batch (degenerate case)
                    batch_size = 1
                else:
                    batch_size = arr.shape[0]
                break
            if batch_size is not None:
                break

        if batch_size is None and self._remaining_length:
            remaining_extracted = self.remaining_features.extract_features(
                self._remaining_feature_names, data
            )
            for v in remaining_extracted.values():
                arr = np.asarray(v)
                if arr.ndim == 0:
                    batch_size = 1
                else:
                    batch_size = arr.shape[0]
                break

        if batch_size is None:
            # No data in any feature: treat as empty batch
            return np.empty((0, total_features), dtype=np.float32)

        # Allocate output: (batch_size, num_features)
        out = np.empty((batch_size, total_features), dtype=np.float32)

        # --- Second pass: actually fill `out` ---

        # 1) Main specs
        for i, spec in enumerate(feature_specs):
            try:
                extracted = spec.extractor.extract_features(spec.feature_names, data)
            except Exception as e:
                raise RuntimeError(
                    f"Error extracting features for {spec.feature_names}"
                ) from e

            pos = spec_offsets[i]
            end_pos = pos + spec_lengths[i]

            for v in extracted.values():
                arr = np.asarray(v, dtype=np.float32)

                # Ensure batch dimension is first
                if arr.ndim == 0:
                    # scalar -> broadcast to (batch_size, 1)
                    arr2d = np.full((batch_size, 1), float(arr), dtype=np.float32)
                elif arr.ndim == 1:
                    # (batch_size,) -> (batch_size, 1)
                    if arr.shape[0] != batch_size:
                        raise ValueError(
                            f"Inconsistent batch size in feature: "
                            f"expected {batch_size}, got {arr.shape[0]}"
                        )
                    arr2d = arr.reshape(batch_size, 1)
                else:
                    # (batch_size, d1, d2, ...) -> (batch_size, d1 * d2 * ...)
                    if arr.shape[0] != batch_size:
                        raise ValueError(
                            f"Inconsistent batch size in feature: "
                            f"expected {batch_size}, got {arr.shape[0]}"
                        )
                    arr2d = arr.reshape(batch_size, -1)

                width = arr2d.shape[1]
                next_pos = pos + width
                out[:, pos:next_pos] = arr2d
                pos = next_pos

            # Optional correctness check; comment out for max speed
            # if pos != end_pos:
            #     raise RuntimeError(
            #         f"Extractor for spec {spec.feature_names} produced "
            #         f"{pos - spec_offsets[i]} features per sample, "
            #         f"expected {spec_lengths[i]}"
            #     )

        # 2) Remaining features (if any)
        if self._remaining_length:
            try:
                remaining_extracted = self.remaining_features.extract_features(
                    self._remaining_feature_names, data
                )
            except Exception as e:
                raise RuntimeError(
                    f"Error extracting remaining features for {self._remaining_feature_names}"
                ) from e

            pos = self._main_length
            end_pos = pos + self._remaining_length

            for v in remaining_extracted.values():
                arr = np.asarray(v, dtype=np.float32)

                if arr.ndim == 0:
                    arr2d = np.full((batch_size, 1), float(arr), dtype=np.float32)
                elif arr.ndim == 1:
                    if arr.shape[0] != batch_size:
                        raise ValueError(
                            f"Inconsistent batch size in remaining feature: "
                            f"expected {batch_size}, got {arr.shape[0]}"
                        )
                    arr2d = arr.reshape(batch_size, 1)
                else:
                    if arr.shape[0] != batch_size:
                        raise ValueError(
                            f"Inconsistent batch size in remaining feature: "
                            f"expected {batch_size}, got {arr.shape[0]}"
                        )
                    arr2d = arr.reshape(batch_size, -1)

                width = arr2d.shape[1]
                next_pos = pos + width
                out[:, pos:next_pos] = arr2d
                pos = next_pos

            # Optional correctness check; comment out for max speed
            # if pos != end_pos:
            #     raise RuntimeError(
            #         f"Remaining extractor produced {pos - self._main_length} "
            #         f"features per sample, expected {self._remaining_length}"
            #     )

        return out

    def num_features(self) -> int:
        # O(1) thanks to precomputation in __init__
        return self._total_features
