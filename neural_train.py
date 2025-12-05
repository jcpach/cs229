"""
Spatio-Temporal Traffic Prediction Training Script
With W&B Sweep Support for Hyperparameter Search
"""

import argparse
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import torch
import accelerate
from accelerate.utils import ProjectConfiguration
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm
from geospacial import create_dataloaders, load_adjacency
from neural import STTransformerGATv2
from torch.optim.lr_scheduler import LambdaLR
import math


# ============================================================================
# Configuration
# ============================================================================
@dataclass
class TrainConfig:
    # Data
    data_dir: Path = Path("../dataset/tensors")
    adjacency_path: Path = Path("../dataset/adjacency_matrix_v2_cleaned")

    # Model architecture
    n_features: int = 14
    d_model: int = 256
    n_heads: int = 8
    n_encoder_layers: int = 4
    n_decoder_layers: int = 2
    d_ff: int = 1024
    seq_in: int = 12
    seq_out: int = 12
    dropout: float = 0.1

    # Training
    batch_size: int = 2
    num_epochs: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # Scheduler
    warmup_steps: int = 1000

    # Loss
    important_steps: list[int] = field(default_factory=lambda: [])  # No boosting
    base_weight: float = 1.0
    important_weight: float = 1.0  # Equal weight for all horizons (fair comparison)

    # Logging & checkpoints
    project_name: str = "cs229-traffic-rnn"
    project_dir: Path = Path("output")
    log_every: int = 10
    val_every: int = 200
    save_every: int = 200
    num_workers: int = 0

    # Resume
    resume_from: Optional[Path] = None
    start_epoch: Optional[int] = None
    start_batch: Optional[int] = None
    start_step: Optional[int] = None

    # Sweep mode
    sweep_mode: bool = False
    sweep_id: Optional[str] = None
    sweep_count: Optional[int] = None
    sweep_epochs: int = 2  # Reduced epochs for sweep runs


# ============================================================================
# Sweep Configuration
# ============================================================================
SWEEP_CONFIG = {
    "method": "random",
    "metric": {"name": "val/loss", "goal": "minimize"},
    "early_terminate": {"type": "hyperband", "min_iter": 1, "eta": 2},
    "run_cap": 12,
    "parameters": {
        "lr": {"values": [3e-5, 1e-4, 3e-4]},
        "dropout": {"values": [0.0, 0.1, 0.2]},
        "d_model": {"values": [128, 256]},
        "n_encoder_layers": {"values": [2, 4]},
    },
}


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train ST-Transformer for traffic prediction"
    )

    # Data
    parser.add_argument("--data-dir", type=Path, default=Path("../dataset/tensors"))
    parser.add_argument(
        "--adjacency-path",
        type=Path,
        default=Path("../dataset/adjacency_matrix_v2_cleaned"),
    )

    # Model
    parser.add_argument("--n-features", type=int, default=14)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--n-encoder-layers", type=int, default=4)
    parser.add_argument("--n-decoder-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--seq-in", type=int, default=12)
    parser.add_argument("--seq-out", type=int, default=12)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    # Scheduler
    parser.add_argument("--warmup-steps", type=int, default=800)

    # Loss
    parser.add_argument("--important-steps", type=int, nargs="+", default=[0, 2, 5, 11])
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--important-weight", type=float, default=2.0)

    # Logging & checkpoints
    parser.add_argument("--project-name", type=str, default="cs229-traffic-rnn")
    parser.add_argument("--project-dir", type=Path, default=Path("output"))
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=0)

    # Resume
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--start-epoch", type=int, default=None)
    parser.add_argument("--start-batch", type=int, default=None)
    parser.add_argument("--start-step", type=int, default=None)

    # Sweep arguments
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run in sweep agent mode (requires --sweep-id or creates new sweep)",
    )
    parser.add_argument(
        "--sweep-init",
        action="store_true",
        help="Initialize a new sweep and print sweep ID (then exit)",
    )
    parser.add_argument(
        "--sweep-id",
        type=str,
        default=None,
        help="Existing sweep ID to join as agent",
    )
    parser.add_argument(
        "--sweep-count",
        type=int,
        default=None,
        help="Number of sweep runs for this agent (None = unlimited)",
    )
    parser.add_argument(
        "--sweep-epochs",
        type=int,
        default=2,
        help="Epochs per sweep run (fewer = faster search)",
    )

    args = parser.parse_args()

    # Handle sweep-init mode
    if args.sweep_init:
        sweep_id = wandb.sweep(SWEEP_CONFIG, project=args.project_name)
        print(
            f"Sweep initialized! Run agents with:\n  python train.py --sweep --sweep-id {sweep_id}"
        )
        exit(0)

    sweep_epochs = getattr(args, "sweep_epochs", 2)

    config = TrainConfig(
        data_dir=args.data_dir,
        adjacency_path=args.adjacency_path,
        n_features=args.n_features,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        d_ff=args.d_ff,
        seq_in=args.seq_in,
        seq_out=args.seq_out,
        dropout=args.dropout,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        important_steps=args.important_steps,
        base_weight=args.base_weight,
        important_weight=args.important_weight,
        project_name=args.project_name,
        project_dir=args.project_dir,
        log_every=args.log_every,
        val_every=args.val_every,
        save_every=args.save_every,
        num_workers=args.num_workers,
        resume_from=args.resume_from,
        start_epoch=args.start_epoch,
        start_batch=args.start_batch,
        start_step=args.start_step,
        sweep_mode=args.sweep,
        sweep_id=args.sweep_id,
        sweep_count=args.sweep_count,
        sweep_epochs=sweep_epochs,
    )
    return config


# ============================================================================
# Loss Function
# ============================================================================
def multi_horizon_weighted_huber(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    mask: torch.Tensor,
    important_steps: list[int],
    base_weight: float = 1.0,
    important_weight: float = 2.0,
    delta: float = 1.0,  # Huber delta: quadratic for |error| < delta, linear otherwise
) -> torch.Tensor:
    """
    Huber loss is more robust to outliers than MSE.
    - For small errors (|e| < delta): behaves like MSE (quadratic)
    - For large errors (|e| >= delta): behaves like MAE (linear)
    """
    B, T, S = y_pred.shape
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_pred {y_pred.shape} vs y_true {y_true.shape}"
        )
    if mask.shape != (B, T, S):
        raise ValueError(f"Mask shape must be {(B, T, S)}, got {mask.shape}")

    # Huber loss (element-wise)
    loss = torch.nn.functional.huber_loss(y_pred, y_true, reduction='none', delta=delta)

    w_t = torch.full((T,), base_weight, device=y_pred.device, dtype=y_pred.dtype)
    for idx in important_steps:
        if 0 <= idx < T:
            w_t[idx] = important_weight
    w_t = w_t.view(1, T, 1)
    w = w_t * mask.to(y_pred.dtype)
    weighted_loss = loss * w
    return weighted_loss.sum() / w.sum().clamp(min=1e-8)


# ============================================================================
# Model Factory
# ============================================================================
def create_model(cfg: TrainConfig, n_sensors: int) -> torch.nn.Module:
    return STTransformerGATv2(
        n_sensors=n_sensors,
        n_features=cfg.n_features,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_encoder_layers=cfg.n_encoder_layers,
        n_decoder_layers=cfg.n_decoder_layers,
        d_ff=cfg.d_ff,
        seq_in=cfg.seq_in,
        seq_out=cfg.seq_out,
        dropout=cfg.dropout,
    )


def create_optimizer(cfg: TrainConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )


def create_scheduler(
    cfg: TrainConfig, total_steps: int, optimizer: torch.optim.Optimizer
):
    def lr_lambda(step):
        if step < cfg.warmup_steps:
            return step / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / (total_steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


# ============================================================================
# Validation
# ============================================================================
@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    accelerator: accelerate.Accelerator,
    cfg: TrainConfig,
    global_step: Optional[int] = None,
) -> dict:
    model.eval()
    total_loss, n_batches = 0.0, 0
    mse_sum = {k: 0.0 for k in cfg.important_steps}
    mse_count = {k: 0.0 for k in cfg.important_steps}

    for sample in tqdm(
        loader, desc="Validating", disable=not accelerator.is_local_main_process
    ):
        X, Y = sample["X"], sample["y"].squeeze(-1)
        mask = sample["mask_out"].squeeze(-1)

        with accelerator.autocast():
            y_pred = model(X, edge_index=edge_index, edge_weight=edge_weight).squeeze(
                -1
            )

        loss = multi_horizon_weighted_huber(
            y_pred, Y, mask, cfg.important_steps, cfg.base_weight, cfg.important_weight
        )
        total_loss += loss.item()
        n_batches += 1

        for t_idx in cfg.important_steps:
            if t_idx >= Y.shape[1]:
                continue
            valid = mask[:, t_idx, :]
            diff = (y_pred[:, t_idx, :] - Y[:, t_idx, :]) ** 2 * valid
            mse_sum[t_idx] += diff.sum().item()
            mse_count[t_idx] += valid.sum().item()

    metrics = {"val_loss": total_loss / max(1, n_batches)}
    for t_idx in cfg.important_steps:
        mse = (
            mse_sum[t_idx] / mse_count[t_idx] if mse_count[t_idx] > 0 else float("nan")
        )
        metrics[f"mse_t{t_idx + 1}"] = mse
        metrics[f"rmse_t{t_idx + 1}"] = mse**0.5 if mse == mse else float("nan")

    if accelerator.is_local_main_process:
        wandb.log(
            {
                "val/loss": metrics["val_loss"],
                "val/rmse_t1": metrics.get("rmse_t1", float("nan")),
                "val/rmse_t3": metrics.get("rmse_t3", float("nan")),
                "val/rmse_t6": metrics.get("rmse_t6", float("nan")),
                "val/rmse_t12": metrics.get("rmse_t12", float("nan")),
            },
            step=global_step,
        )

    model.train()
    return metrics


# ============================================================================
# Trainer
# ============================================================================
class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.global_step = 0
        self.start_epoch = 0
        self.resume_batch = 0

        project_config = ProjectConfiguration(
            project_dir=str(cfg.project_dir),
            automatic_checkpoint_naming=True,
            total_limit=10,
        )
        self.accelerator = accelerate.Accelerator(project_config=project_config)
        self._setup()

    def _setup(self):
        cfg = self.cfg
        self.A_w = load_adjacency(cfg.adjacency_path)
        n_sensors = self.A_w.shape[0]

        edge_index = self.A_w.nonzero(as_tuple=False).T
        self.edge_weight = self.A_w[edge_index[0], edge_index[1]].to(
            self.accelerator.device
        )
        self.edge_index = edge_index.to(self.accelerator.device)

        loaders = create_dataloaders(
            dir=cfg.data_dir,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            mmap=True,
        )
        self.train_loader = loaders["train"]
        self.val_loader = loaders["dev"]

        self.model = create_model(cfg, n_sensors)
        self.optimizer = create_optimizer(cfg, self.model)
        total_steps = len(self.train_loader) * cfg.num_epochs
        self.scheduler = create_scheduler(cfg, total_steps, self.optimizer)

        self.model, self.optimizer, self.train_loader, self.val_loader = (
            self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.val_loader
            )
        )
        self.accelerator.register_for_checkpointing(self.scheduler)

        if cfg.resume_from is not None:
            self._load_checkpoint(cfg.resume_from)
        self._apply_manual_overrides()

        # Only init wandb here if NOT in sweep mode (sweep handles its own init)
        if not cfg.sweep_mode and self.accelerator.is_local_main_process:
            wandb.init(project=cfg.project_name, config=asdict(cfg), resume="allow")
            wandb.watch(self.model)

    def _load_checkpoint(self, path: Path):
        self.accelerator.print(f"Resuming from checkpoint: {path}")
        self.accelerator.load_state(str(path))
        custom_state_path = path / "custom_state.pt"
        if custom_state_path.exists():
            state = torch.load(custom_state_path, map_location="cpu", weights_only=True)
            self.global_step = state["global_step"]
            self.start_epoch = state["epoch"]
            self.resume_batch = state["batch_in_epoch"]

    def _apply_manual_overrides(self):
        cfg = self.cfg
        batches_per_epoch = len(self.train_loader)
        if cfg.start_epoch is not None:
            self.start_epoch = cfg.start_epoch
        if cfg.start_batch is not None:
            self.resume_batch = cfg.start_batch
        if cfg.start_step is not None:
            self.global_step = cfg.start_step
        elif cfg.start_epoch is not None or cfg.start_batch is not None:
            self.global_step = self.start_epoch * batches_per_epoch + self.resume_batch

    def _save_checkpoint(self, epoch: int, batch_in_epoch: int = 0):
        output_dir: str = self.accelerator.save_state()
        if self.accelerator.is_local_main_process:
            torch.save(
                {
                    "global_step": self.global_step,
                    "epoch": epoch,
                    "batch_in_epoch": batch_in_epoch,
                },
                str(Path(output_dir) / "custom_state.pt"),
            )

    def train_epoch(self, epoch: int):
        cfg = self.cfg
        self.model.train()

        if epoch == self.start_epoch and self.resume_batch > 0:
            active_loader = self.accelerator.skip_first_batches(
                self.train_loader, self.resume_batch
            )
            start_batch = self.resume_batch
        else:
            active_loader = self.train_loader
            start_batch = 0

        pbar = tqdm(
            active_loader,
            desc=f"Epoch {epoch}",
            disable=not self.accelerator.is_local_main_process,
            initial=start_batch,
            total=len(self.train_loader),
        )

        for batch_idx, sample in enumerate(pbar, start=start_batch):
            self.optimizer.zero_grad()
            self.global_step += 1

            X, Y = sample["X"], sample["y"].squeeze(-1)
            mask = sample["mask_out"].squeeze(-1)

            with self.accelerator.autocast():
                y_pred = self.model(
                    X, edge_index=self.edge_index, edge_weight=self.edge_weight
                ).squeeze(-1)

            loss = multi_horizon_weighted_huber(
                y_pred,
                Y,
                mask,
                cfg.important_steps,
                cfg.base_weight,
                cfg.important_weight,
            )

            self.accelerator.backward(loss)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=cfg.grad_clip, error_if_nonfinite=True
            )
            self.optimizer.step()
            self.scheduler.step()

            if self.accelerator.is_local_main_process:
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                if self.global_step % cfg.log_every == 0:
                    wandb.log(
                        {
                            "train/loss": loss.item(),
                            "train/epoch": epoch,
                            "train/lr": self.scheduler.get_last_lr()[0],
                        },
                        step=self.global_step,
                    )

                if self.global_step % cfg.val_every == 0:
                    validate(
                        self.model,
                        self.val_loader,
                        self.edge_index,
                        self.edge_weight,
                        self.accelerator,
                        cfg,
                        self.global_step,
                    )

                # Skip checkpointing in sweep mode to save time/space
                if not cfg.sweep_mode and self.global_step % cfg.save_every == 0:
                    self._save_checkpoint(epoch, batch_idx + 1)

    def train(self) -> float:
        """Run training and return final validation loss."""
        best_val_loss = float("inf")

        for epoch in range(self.start_epoch, self.cfg.num_epochs):
            self.train_epoch(epoch)

            # End-of-epoch validation
            metrics = validate(
                self.model,
                self.val_loader,
                self.edge_index,
                self.edge_weight,
                self.accelerator,
                self.cfg,
                self.global_step,
            )
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]

            if not self.cfg.sweep_mode:
                self._save_checkpoint(epoch + 1, batch_in_epoch=0)

        if self.accelerator.is_local_main_process and not self.cfg.sweep_mode:
            wandb.finish()

        return best_val_loss


# ============================================================================
# Sweep Training Function
# ============================================================================
def train_sweep(base_cfg: TrainConfig):
    """Training function for W&B sweep agent."""
    with wandb.init() as run:
        sweep_params = dict(wandb.config)

        cfg = TrainConfig(
            data_dir=base_cfg.data_dir,
            adjacency_path=base_cfg.adjacency_path,
            n_features=base_cfg.n_features,
            seq_in=base_cfg.seq_in,
            seq_out=base_cfg.seq_out,
            project_name=base_cfg.project_name,
            project_dir=base_cfg.project_dir,
            log_every=base_cfg.log_every,
            val_every=base_cfg.val_every,
            save_every=base_cfg.save_every,
            num_workers=base_cfg.num_workers,
            important_steps=base_cfg.important_steps,
            base_weight=base_cfg.base_weight,
            num_epochs=base_cfg.sweep_epochs or base_cfg.num_epochs,
            grad_clip=base_cfg.grad_clip,
            warmup_steps=base_cfg.warmup_steps,
            sweep_mode=True,
            lr=sweep_params.get("lr", base_cfg.lr),
            weight_decay=sweep_params.get("weight_decay", base_cfg.weight_decay),
            d_model=sweep_params.get("d_model", base_cfg.d_model),
            d_ff=sweep_params.get("d_ff", base_cfg.d_ff),
            n_heads=sweep_params.get("n_heads", base_cfg.n_heads),
            n_encoder_layers=sweep_params.get(
                "n_encoder_layers", base_cfg.n_encoder_layers
            ),
            n_decoder_layers=sweep_params.get(
                "n_decoder_layers", base_cfg.n_decoder_layers
            ),
            dropout=sweep_params.get("dropout", base_cfg.dropout),
            important_weight=sweep_params.get(
                "important_weight", base_cfg.important_weight
            ),
            batch_size=sweep_params.get("batch_size", base_cfg.batch_size),
        )

        # Validate n_heads divides d_model
        if cfg.d_model % cfg.n_heads != 0:
            wandb.log({"error": "d_model not divisible by n_heads"})
            return

        print(
            f"Sweep run config: lr={cfg.lr:.2e}, d_model={cfg.d_model}, "
            f"n_heads={cfg.n_heads}, dropout={cfg.dropout:.3f}"
        )

        try:
            trainer = Trainer(cfg)
            trainer.train()
        except Exception as e:
            print(f"Run failed: {e}")
            wandb.log({"error": str(e)})
            run.finish()
            raise


# ============================================================================
# Entry Point
# ============================================================================
def main():
    cfg = parse_args()

    if cfg.sweep_mode:
        # Running as sweep agent
        if cfg.sweep_id is None:
            # Create new sweep if no ID provided
            sweep_id = wandb.sweep(SWEEP_CONFIG, project=cfg.project_name)
            print(f"Created sweep: {sweep_id}")
        else:
            sweep_id = cfg.sweep_id

        wandb.agent(
            sweep_id,
            function=lambda: train_sweep(cfg),
            project=cfg.project_name,
            count=cfg.sweep_count,
        )
    else:
        # Normal training
        trainer = Trainer(cfg)
        trainer.train()


if __name__ == "__main__":
    main()
