import torch
from datasets import DatasetDict
import accelerate
from features import FeatureSelector, ContinuousFeatureStatistic
from metrics import Metrics
from tqdm import tqdm
import numpy as np
from typing import Any
from functools import partial


def transform_batch(
    batch: dict[str, Any],
    feature_selector: FeatureSelector,
    target_statistic: ContinuousFeatureStatistic,
    target_name: str,
) -> dict[str, Any]:
    features = feature_selector.select(batch)  # (B, F)

    # (B,1)
    target = np.array(batch[target_name], dtype=np.float32).reshape(-1, 1)
    target_scaled = (target - target_statistic.mean) / target_statistic.std
    return {"features": features, "target": target, "target_scaled": target_scaled}


class TorchTrainer:
    __slots__ = (
        "feature_selector",
        "target",
        "validate_every",
        "model",
        "optimizer",
        "train_dataloader",
        "val_dataloader",
        "scheduler",
        "loss",
        "batch_size",
        "accelerator",
        "target_stats",
    )

    def __init__(
        self,
        feature_selector: FeatureSelector,
        target: str,
        target_statistic: ContinuousFeatureStatistic,
        model: torch.nn.Module,
        dataset: DatasetDict,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        loss: torch.nn.Module,
        validate_every: int = 5_000,
        batch_size: int = 1024,
        num_workers: int = 4,
    ):
        self.loss = loss
        self.batch_size = batch_size
        self.accelerator = accelerate.Accelerator()
        self.target_stats = target_statistic

        # Store these BEFORE using them in transforms
        self.feature_selector = feature_selector
        self.target = target
        self.validate_every = validate_every

        # HuggingFace: transform is applied on *batches* (dict[str, list])
        train_ds = dataset["train"].with_transform(
            partial(
                transform_batch,
                target_statistic=target_statistic,
                feature_selector=feature_selector,
                target_name=target,
            )
        )
        val_ds = dataset["dev"].with_transform(
            partial(
                transform_batch,
                target_statistic=target_statistic,
                feature_selector=feature_selector,
                target_name=target,
            )
        )

        train_dl = torch.utils.data.DataLoader(
            train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )
        val_dl = torch.utils.data.DataLoader(
            val_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
        )

        (
            self.model,
            self.optimizer,
            self.train_dataloader,
            self.val_dataloader,
            self.scheduler,
        ) = self.accelerator.prepare(model, optimizer, train_dl, val_dl, scheduler)

    # ---------- Dataset transform (HF with_transform) ----------

    def _transform_batch(self, batch):
        features = self.feature_selector.select(batch)  # (B, F)
        target = np.array(batch[self.target])  # (B,)
        return {"features": features, "target": target}

    # ---------- Training loop ----------

    def train_epoch(self):
        self.model.train()
        train_metrics = Metrics()
        progress_bar = tqdm(
            self.train_dataloader,
            unit="batch",
            disable=not self.accelerator.is_local_main_process,
            desc="Training",
        )
        loss_value = float("inf")

        for i, batch in enumerate(progress_bar):
            self.optimizer.zero_grad()

            # DataLoader + default collate will have converted:
            #   batch["features"] -> torch.Tensor (B, F)
            #   batch["target"]   -> torch.Tensor (B,) or (B, 1)
            inputs = batch["features"]
            target = batch["target_scaled"]

            with self.accelerator.autocast():
                outputs = self.model(inputs)  # shape (B, output_dim)
                loss = self.loss(outputs, target)

            loss_value = loss.item()

            self.accelerator.backward(loss)

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0, error_if_nonfinite=True
            )

            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss:.4f}",
                    }
                )

                if (i + 1) % self.validate_every == 0:
                    progress_bar.set_description("Paused")
                    self.evaluate()
                    progress_bar.set_description("Training")

        return loss_value

    def evaluate(self):
        self.model.eval()
        metrics = Metrics()
        mean = self.target_stats.mean
        std = self.target_stats.std if self.target_stats.std > 0 else 1.0

        with torch.no_grad():
            for batch in tqdm(
                self.val_dataloader,
                desc="Validating",
                disable=not self.accelerator.is_local_main_process,
            ):
                inputs = batch["features"]  # already on device via accelerator
                target_scaled = batch["target_scaled"]  # tensor, scaled
                target_raw = batch["target"]  # tensor, original units

                with self.accelerator.autocast():
                    outputs_scaled = self.model(inputs)  # model predicts SCALED target
                    loss = self.loss(outputs_scaled, target_scaled)

                # ---- convert predictions back to ORIGINAL units for metrics ----
                outputs_scaled_np = outputs_scaled.detach().cpu().numpy().ravel()
                outputs_raw_np = outputs_scaled_np * std + mean

                target_raw_np = target_raw.detach().cpu().numpy().ravel()

                metrics.observe_result(
                    outputs_raw_np,  # predicted in original units
                    target_raw_np,  # true in original units
                    loss.item(),
                )

        metrics_result = metrics.gather_metrics()
        if self.accelerator.is_local_main_process:
            print("Validation Metrics:\n")
            print(metrics_result)

        return metrics_result
