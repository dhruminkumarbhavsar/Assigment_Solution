"""Phase 2: Custom from-scratch CNN, manual training loop, and TensorBoard tracking.

Implements:
- PCBResidualUNet: Custom Residual Encoder-Decoder CNN with multi-scale skip
  connections and dilated context bottleneck (zero off-the-shelf backbones).
- CombinedDiceFocalLoss: Custom class-weighted Focal Cross-Entropy + Soft Dice loss.
- Manual PyTorch training & validation loop with explicit device placement,
  gradient clipping, CosineAnnealingLR scheduler, and EarlyStopping.
- TensorBoard scalar curves + per-epoch augmented sample image logging, plus
  structured JSONL training metrics exported for Phase 3 RAG auditing.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import (
    ANNOTATIONS_PATH,
    CHECKPOINTS_DIR,
    DEBUG_VIS_DIR,
    DEFAULT_SEED,
    TASK_CONFIG,
    TENSORBOARD_DIR,
    TRAINING_METRICS_PATH,
    ensure_directories,
    get_device,
    seed_everything,
)
from dataset import create_dataloaders, render_sample_overlay


class ResidualConvBlock(nn.Module):
    """Two-layer 3x3 residual block with BatchNorm, SiLU, and projection skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dilation: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class DilatedContextBridge(nn.Module):
    """Multi-scale dilated convolution bottleneck capturing small & large context."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        branch_ch = channels // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(
                channels, branch_ch, kernel_size=3, padding=2, dilation=2, bias=False
            ),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(
                channels, branch_ch, kernel_size=3, padding=4, dilation=4, bias=False
            ),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch_ch, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(branch_ch * 4, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        pooled = F.interpolate(
            self.b4(x), size=(h, w), mode="bilinear", align_corners=False
        )
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x), pooled], dim=1)
        return self.fuse(cat) + x


class DecoderStage(nn.Module):
    """Bilinear upsampling + encoder skip concatenation + ResidualConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.up_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.res_block = ResidualConvBlock(
            out_channels + skip_channels,
            out_channels,
            stride=1,
            dropout_p=dropout_p,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        up = self.up_proj(up)
        merged = torch.cat([up, skip], dim=1)
        return self.res_block(merged)


class PCBResidualUNet(nn.Module):
    """Custom from-scratch Residual Encoder-Decoder CNN for PCB segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = TASK_CONFIG.num_classes,
        base_channels: int = 24,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
        )

        # Encoder stages with strided residual downsampling
        self.enc1 = ResidualConvBlock(c1, c1, stride=1)
        self.enc2 = ResidualConvBlock(c1, c2, stride=2, dropout_p=dropout_p * 0.5)
        self.enc3 = ResidualConvBlock(c2, c3, stride=2, dropout_p=dropout_p)
        self.enc4 = ResidualConvBlock(c3, c4, stride=2, dropout_p=dropout_p)

        # Multi-scale dilated context bridge at 1/8 resolution
        self.bridge = DilatedContextBridge(c4)

        # Decoder stages with skip connections back to encoder scales
        self.dec3 = DecoderStage(c4, c3, c3, dropout_p=dropout_p)
        self.dec2 = DecoderStage(c3, c2, c2, dropout_p=dropout_p * 0.5)
        self.dec1 = DecoderStage(c2, c1, c1, dropout_p=0.0)

        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, num_classes, kernel_size=1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        s1 = self.enc1(x0)  # H, W
        s2 = self.enc2(s1)  # H/2, W/2
        s3 = self.enc3(s2)  # H/4, W/4
        s4 = self.enc4(s3)  # H/8, W/8

        b = self.bridge(s4)

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.head(d1)


class CombinedDiceFocalLoss(nn.Module):
    """Custom loss combining class-weighted Focal CE and Multi-Class Soft Dice."""

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: float = 1.5,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.focal_gamma = focal_gamma
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.smooth = smooth
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 1. Class-weighted Focal Cross-Entropy
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        targets_clamped = targets.clamp(0, self.num_classes - 1)
        pt = probs.gather(1, targets_clamped.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets_clamped.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - pt).pow(self.focal_gamma)
        focal_loss = -focal_factor * log_pt
        if self.class_weights is not None:
            pixel_weights = self.class_weights[targets_clamped]
            focal_loss = (
                focal_loss * pixel_weights
            ).sum() / pixel_weights.sum().clamp_min(1.0)
        else:
            focal_loss = focal_loss.mean()

        # 2. Multi-Class Soft Dice Loss (computed per class, ignoring absent classes safely)
        one_hot = F.one_hot(targets_clamped, num_classes=self.num_classes)
        one_hot = one_hot.permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.focal_weight * focal_loss + self.dice_weight * dice_loss


class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with current validation loss; return True if new best."""
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def compute_class_weights(train_loader: DataLoader, num_classes: int) -> torch.Tensor:
    """Compute bounded inverse-sqrt class weights from training masks."""
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for batch in train_loader:
        masks = batch["mask"]
        binc = torch.bincount(masks.view(-1), minlength=num_classes).double()
        counts += binc[:num_classes]

    counts = counts.clamp_min(1.0)
    freqs = counts / counts.sum()
    weights = 1.0 / torch.sqrt(freqs)
    weights = weights / weights.mean()
    return weights.clamp(0.25, 4.0).float()


def update_confusion_matrix(
    conf_mat: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> None:
    """Accumulate pixel-level confusion matrix in-place on CPU."""
    mask = (targets >= 0) & (targets < num_classes)
    encoded = num_classes * targets[mask].view(-1) + preds[mask].view(-1)
    hist = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    conf_mat += hist.cpu()


def metrics_from_confusion_matrix(
    conf_mat: torch.Tensor,
) -> Tuple[float, float, Dict[str, float]]:
    """Return pixel accuracy, mean IoU, and per-class IoU dict."""
    diag = torch.diag(conf_mat).double()
    total = conf_mat.sum().double().clamp_min(1.0)
    pixel_acc = float((diag.sum() / total).item())

    union = (conf_mat.sum(dim=1) + conf_mat.sum(dim=0) - diag).double()
    valid = union > 0
    iou_per_class = torch.zeros_like(diag)
    iou_per_class[valid] = diag[valid] / union[valid]

    class_names = ["background"] + [
        TASK_CONFIG.id_to_name[i] for i in range(1, TASK_CONFIG.num_classes)
    ]
    per_class_dict = {
        name: round(float(iou_per_class[idx].item()), 4)
        for idx, name in enumerate(class_names)
    }
    miou = float(iou_per_class[valid].mean().item()) if valid.any() else 0.0
    return pixel_acc, miou, per_class_dict


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    max_grad_norm: float = 2.0,
) -> float:
    """Run one manual training epoch with explicit zero_grad, backward, clip, step."""
    model.train()
    running_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        num_samples += batch_size

    return running_loss / max(num_samples, 1)


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Run manual validation pass and compute loss, pixel accuracy, and mIoU."""
    model.eval()
    running_loss = 0.0
    num_samples = 0
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, masks)
            preds = torch.argmax(logits, dim=1)

            batch_size = images.size(0)
            running_loss += float(loss.item()) * batch_size
            num_samples += batch_size
            update_confusion_matrix(conf_mat, preds.cpu(), masks.cpu(), num_classes)

    val_loss = running_loss / max(num_samples, 1)
    pixel_acc, miou, per_class_iou = metrics_from_confusion_matrix(conf_mat)
    return val_loss, pixel_acc, miou, per_class_iou


def log_epoch_sample_images(
    writer: SummaryWriter,
    model: nn.Module,
    sample_batch: Dict[str, Any],
    device: torch.device,
    epoch: int,
    save_png_path: Optional[Path] = None,
    max_items: int = 3,
) -> None:
    """Log augmented GT vs predicted mask overlays to TensorBoard (and optional PNG)."""
    model.eval()
    images = sample_batch["image"][:max_items].to(device)
    gt_masks = sample_batch["mask"][:max_items]
    gt_boxes = sample_batch["boxes"][:max_items]
    gt_labels = sample_batch["labels"][:max_items]

    with torch.no_grad():
        pred_masks = torch.argmax(model(images), dim=1).cpu()

    rows: List[np.ndarray] = []
    for i in range(images.size(0)):
        gt_vis = render_sample_overlay(
            images[i].cpu(), gt_masks[i], gt_boxes[i], gt_labels[i]
        )
        pred_vis = render_sample_overlay(images[i].cpu(), pred_masks[i])
        pair = np.concatenate([gt_vis, pred_vis], axis=1)
        rows.append(pair)

    grid_rgb = np.concatenate(rows, axis=0)
    grid_chw = torch.from_numpy(grid_rgb.transpose(2, 0, 1))
    writer.add_image("Samples/Augmented_GT_vs_Prediction", grid_chw, global_step=epoch)

    if save_png_path is not None:
        cv2.imwrite(str(save_png_path), cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR))


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in the custom CNN."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_pipeline(
    epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    base_channels: int = 16,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """Execute end-to-end training, checkpointing, and TensorBoard/JSONL logging."""
    ensure_directories()
    seed_everything(seed)

    if not ANNOTATIONS_PATH.exists():
        raise FileNotFoundError(
            f"COCO annotations not found at {ANNOTATIONS_PATH}. Run collect_and_annotate.py first."
        )

    device = torch.device(get_device())
    train_loader, val_loader = create_dataloaders(batch_size=batch_size, seed=seed)

    model = PCBResidualUNet(
        in_channels=3,
        num_classes=TASK_CONFIG.num_classes,
        base_channels=base_channels,
        dropout_p=0.1,
    ).to(device)
    param_count = count_parameters(model)

    class_weights = compute_class_weights(train_loader, TASK_CONFIG.num_classes).to(
        device
    )
    criterion = CombinedDiceFocalLoss(
        num_classes=TASK_CONFIG.num_classes,
        class_weights=class_weights,
        focal_gamma=1.5,
        dice_weight=0.5,
        focal_weight=0.5,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-5
    )
    early_stopper = EarlyStopping(patience=patience, min_delta=1e-4)

    run_dir = TENSORBOARD_DIR / f"pcb_unet_{time.strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=str(run_dir))
    best_ckpt_path = CHECKPOINTS_DIR / "best_model.pt"

    print(
        f"[Train] Device={device} | Params={param_count:,} | "
        f"Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | "
        f"Epochs={epochs}",
        flush=True,
    )
    print(
        f"[Train] Class loss weights: {[round(float(w), 3) for w in class_weights]}",
        flush=True,
    )
    print(f"[Train] TensorBoard logdir: {run_dir}", flush=True)

    history: List[Dict[str, Any]] = []
    # Clear previous run metrics log so Phase 3 audits the latest run cleanly
    TRAINING_METRICS_PATH.write_text("", encoding="utf-8")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_miou, per_class_iou = validate(
            model, val_loader, criterion, device, TASK_CONFIG.num_classes
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        elapsed = time.time() - t0

        is_best = early_stopper.step(val_loss)
        if is_best:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_miou": val_miou,
                    "val_pixel_acc": val_acc,
                    "num_classes": TASK_CONFIG.num_classes,
                    "base_channels": base_channels,
                },
                best_ckpt_path,
            )

        # Log scalars to TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Metrics/val_mIoU", val_miou, epoch)
        writer.add_scalar("Metrics/val_pixel_acc", val_acc, epoch)
        writer.add_scalar("Metrics/learning_rate", current_lr, epoch)
        for cls_name, cls_iou in per_class_iou.items():
            writer.add_scalar(f"ClassIoU/{cls_name}", cls_iou, epoch)

        # Log augmented training samples (GT vs prediction) at every epoch checkpoint
        aug_sample_batch = next(iter(train_loader))
        log_epoch_sample_images(
            writer=writer,
            model=model,
            sample_batch=aug_sample_batch,
            device=device,
            epoch=epoch,
            save_png_path=(
                DEBUG_VIS_DIR / "epoch_latest_gt_vs_pred.png"
                if (is_best or epoch == epochs)
                else None
            ),
        )

        record: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_miou": round(val_miou, 5),
            "val_pixel_acc": round(val_acc, 5),
            "per_class_iou": per_class_iou,
            "learning_rate": round(current_lr, 7),
            "epoch_time_sec": round(elapsed, 2),
            "is_best_checkpoint": is_best,
            "early_stop_counter": early_stopper.counter,
            "model_params": param_count,
        }
        history.append(record)
        with TRAINING_METRICS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        best_tag = " [BEST]" if is_best else ""
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mIoU={val_miou:.4f} | val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6f} | time={elapsed:.1f}s{best_tag}",
            flush=True,
        )

        if early_stopper.should_stop:
            print(
                f"[Train] Early stopping triggered at epoch {epoch} "
                f"(patience={patience}). Best val_loss={early_stopper.best_loss:.4f}",
                flush=True,
            )
            break

    writer.close()
    print(
        f"[Train] Complete. Best checkpoint: {best_ckpt_path} | "
        f"Metrics log: {TRAINING_METRICS_PATH}",
        flush=True,
    )
    return history


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 2 training."""
    parser = argparse.ArgumentParser(
        description="Phase 2: Train custom Residual U-Net from scratch."
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    """Entry point for Phase 2 training pipeline."""
    args = parse_args()
    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        base_channels=args.base_channels,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
