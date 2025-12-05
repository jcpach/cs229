from dataclasses import dataclass
import numpy as np


@dataclass
class MetricsResult:
    mean_absolute_error: float
    mean_squared_error: float
    r2_score: float
    loss: float
    residuals: np.ndarray

    def __repr__(self) -> str:
        return (
            f"mae={self.mean_absolute_error:.4f}, "
            f"mse={self.mean_squared_error:.4f}, "
            f"r2_score={self.r2_score:.4f}, "
            f"loss={self.loss:.4f}"
        )


class Metrics:
    __slots__ = (
        "_count",
        "_sum_abs_res",
        "_sum_sq_res",
        "_sum_y",
        "_sum_y2",
        "_loss_sum",
        "_loss_count",
        "_resid_batches",
    )

    def __init__(self):
        # online aggregates
        self._count: int = 0
        self._sum_abs_res: float = 0.0
        self._sum_sq_res: float = 0.0
        self._sum_y: float = 0.0
        self._sum_y2: float = 0.0
        self._loss_sum: float = 0.0
        self._loss_count: int = 0

        # only needed to return residuals; cheap to append per batch
        self._resid_batches: list[np.ndarray] = []

    def observe_result(self, predicted: np.ndarray, actual: np.ndarray, loss: float):
        """
        Observe a batch of predictions and actual values.

        predicted / actual can be (B,), (B, 1), etc.
        We normalize to 1D float32 views and update running sums.
        """
        pred = np.asarray(predicted)
        act = np.asarray(actual)

        # Fast-ish normalization: 1D float32
        if pred.ndim == 1 and pred.dtype == np.float32:
            pred_1d = pred
        else:
            pred_1d = pred.astype(np.float32, copy=False).ravel()

        if act.ndim == 1 and act.dtype == np.float32:
            act_1d = act
        else:
            act_1d = act.astype(np.float32, copy=False).ravel()

        if pred_1d.shape != act_1d.shape:
            raise ValueError(
                f"Shape mismatch in Metrics.observe_result: "
                f"predicted {pred_1d.shape}, actual {act_1d.shape}"
            )

        # Residuals for this batch
        resid = act_1d - pred_1d

        # Online aggregates
        n = resid.size
        self._count += n
        self._sum_abs_res += float(np.abs(resid).sum())
        self._sum_sq_res += float((resid * resid).sum())
        self._sum_y += float(act_1d.sum())
        self._sum_y2 += float((act_1d * act_1d).sum())

        self._loss_sum += float(loss)
        self._loss_count += 1

        # Store residuals only for optional detailed analysis
        self._resid_batches.append(resid)

    def gather_metrics(self) -> MetricsResult:
        """Gather regression metrics over all observed batches (O(1) except for residuals concatenation)."""
        if self._count == 0:
            empty = np.array([], dtype=np.float32)
            return MetricsResult(
                mean_absolute_error=0.0,
                mean_squared_error=0.0,
                r2_score=0.0,
                loss=float("nan"),
                residuals=empty,
            )

        n = self._count

        # Core metrics from aggregates
        mae = self._sum_abs_res / n
        mse = self._sum_sq_res / n

        # R² = 1 - SS_res / SS_tot
        y_mean = self._sum_y / n
        ss_tot = self._sum_y2 - n * (y_mean * y_mean)
        if ss_tot <= 0:
            # Degenerate case: all y are equal or numerically weird
            r2 = 0.0
        else:
            r2 = 1.0 - (self._sum_sq_res / ss_tot)

        avg_loss = (
            self._loss_sum / self._loss_count if self._loss_count > 0 else float("nan")
        )

        # Concatenate residuals once; this is the only O(N) part
        residuals = np.concatenate(self._resid_batches, axis=0).astype(
            np.float32, copy=False
        )

        return MetricsResult(
            mean_absolute_error=float(mae),
            mean_squared_error=float(mse),
            r2_score=float(r2),
            loss=float(avg_loss),
            residuals=residuals,
        )
