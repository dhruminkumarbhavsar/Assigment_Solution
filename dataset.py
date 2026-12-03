"""Phase 1 & 2: OpenCV geometry pipeline and custom PyTorch COCO Dataset.

Implements:
- Exact letterbox resizing, normalization, and unified 2x3 affine augmentations
  (rotation, scaling, translation, shear, horizontal flip) applied consistently
  to RGB images, discrete segmentation masks, and bounding boxes.
- Custom PyTorch Dataset and DataLoader built from scratch over COCO JSON.
- Overlay rendering helper for visual QA and TensorBoard epoch logging.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import (
    ANNOTATIONS_PATH,
    DEBUG_VIS_DIR,
    DEFAULT_SEED,
    RAW_IMAGES_DIR,
    TASK_CONFIG,
    ensure_directories,
    seed_everything,
)


def rasterize_coco_mask(
    height: int,
    width: int,
    annotations: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Rasterize COCO annotations into an integer class mask of shape (H, W).

    Annotations are painted from largest to smallest area so smaller foreground
    components (e.g., capacitors, microchips) remain visible over large boards.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    sorted_anns = sorted(
        annotations,
        key=lambda ann: float(ann.get("area", 0.0)),
        reverse=True,
    )

    for ann in sorted_anns:
        cat_id = int(ann["category_id"])
        segmentation = ann.get("segmentation") or []
        if isinstance(segmentation, list) and len(segmentation) > 0:
            for poly in segmentation:
                if len(poly) >= 6:
                    pts = np.round(
                        np.array(poly, dtype=np.float32).reshape(-1, 2)
                    ).astype(np.int32)
                    cv2.fillPoly(mask, [pts], color=cat_id)
        else:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0, min(width, int(round(x))))
            y1 = max(0, min(height, int(round(y))))
            x2 = max(0, min(width, int(round(x + w))))
            y2 = max(0, min(height, int(round(y + h))))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = cat_id

    return mask


def compute_letterbox_params(
    in_height: int,
    in_width: int,
    out_height: int,
    out_width: int,
) -> Tuple[float, int, int, int, int]:
    """Compute uniform resize scale, resized dims, and padding offsets."""
    scale = min(out_width / max(in_width, 1), out_height / max(in_height, 1))
    resized_w = max(1, int(round(in_width * scale)))
    resized_h = max(1, int(round(in_height * scale)))
    pad_left = (out_width - resized_w) // 2
    pad_top = (out_height - resized_h) // 2
    return scale, resized_w, resized_h, pad_left, pad_top


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    shear_deg: float = 0.0,
    horizontal_flip: bool = False,
) -> np.ndarray:
    """Build a unified 2x3 OpenCV affine matrix composed around image center."""
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    # Optional reflection across pixel centers x' = (width - 1) - x (matches cv2.flip)
    if horizontal_flip:
        m_flip = np.array(
            [[-1.0, 0.0, float(width - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    else:
        m_flip = np.eye(3, dtype=np.float64)

    t_to_origin = np.array(
        [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    shear_rad = math.radians(shear_deg)
    m_shear = np.array(
        [[1.0, math.tan(shear_rad), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    m_scale = np.array(
        [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    m_rot = np.array(
        [[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_back = np.array(
        [[1.0, 0.0, cx + shift_x], [0.0, 1.0, cy + shift_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    m_full = t_back @ m_rot @ m_scale @ m_shear @ t_to_origin @ m_flip
    return m_full[:2, :]


def transform_boxes_affine(
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    affine_matrix: np.ndarray,
    out_width: int,
    out_height: int,
    min_area: float = TASK_CONFIG.min_box_area_after_aug,
    min_visibility: float = TASK_CONFIG.min_box_visibility_ratio,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project [x1, y1, x2, y2] boxes through a 2x3 affine matrix and clip to bounds."""
    if len(boxes_xyxy) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    kept_boxes: List[List[float]] = []
    kept_labels: List[int] = []

    for box, label in zip(boxes_xyxy, labels):
        x1, y1, x2, y2 = [float(v) for v in box]
        orig_area = max((x2 - x1) * (y2 - y1), 1e-6)

        # Homogeneous corner matrix of shape (3, 4)
        corners = np.array(
            [
                [x1, x2, x2, x1],
                [y1, y1, y2, y2],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        warped = affine_matrix @ corners  # shape (2, 4)

        nx1 = float(np.clip(np.min(warped[0]), 0.0, float(out_width)))
        ny1 = float(np.clip(np.min(warped[1]), 0.0, float(out_height)))
        nx2 = float(np.clip(np.max(warped[0]), 0.0, float(out_width)))
        ny2 = float(np.clip(np.max(warped[1]), 0.0, float(out_height)))

        nw = nx2 - nx1
        nh = ny2 - ny1
        new_area = nw * nh
        if nw < 2.0 or nh < 2.0 or new_area < min_area:
            continue
        if (new_area / orig_area) < min_visibility:
            continue

        kept_boxes.append([nx1, ny1, nx2, ny2])
        kept_labels.append(int(label))

    if not kept_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.array(kept_boxes, dtype=np.float32),
        np.array(kept_labels, dtype=np.int64),
    )


class OpenCVTransformPipeline:
    """Deterministic or augmented OpenCV preprocessing for images, masks, and boxes."""

    def __init__(
        self,
        image_size: Tuple[int, int] = TASK_CONFIG.image_size,
        augment: bool = False,
        mean: Tuple[float, float, float] = TASK_CONFIG.imagenet_mean,
        std: Tuple[float, float, float] = TASK_CONFIG.imagenet_std,
        max_rotation_deg: float = 15.0,
        scale_range: Tuple[float, float] = (0.85, 1.15),
        max_translate_frac: float = 0.08,
        max_shear_deg: float = 5.0,
        hflip_prob: float = 0.5,
        color_jitter_prob: float = 0.5,
    ) -> None:
        self.out_height, self.out_width = image_size
        self.augment = augment
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.max_rotation_deg = max_rotation_deg
        self.scale_range = scale_range
        self.max_translate_frac = max_translate_frac
        self.max_shear_deg = max_shear_deg
        self.hflip_prob = hflip_prob
        self.color_jitter_prob = color_jitter_prob

    def _apply_letterbox(
        self,
        bgr_image: np.ndarray,
        mask: np.ndarray,
        boxes_xyxy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resize preserving aspect ratio and pad to target dimensions."""
        in_h, in_w = bgr_image.shape[:2]
        scale, res_w, res_h, pad_left, pad_top = compute_letterbox_params(
            in_h, in_w, self.out_height, self.out_width
        )

        resized_img = cv2.resize(
            bgr_image, (res_w, res_h), interpolation=cv2.INTER_LINEAR
        )
        resized_mask = cv2.resize(mask, (res_w, res_h), interpolation=cv2.INTER_NEAREST)

        pad_right = self.out_width - res_w - pad_left
        pad_bottom = self.out_height - res_h - pad_top

        canvas_img = cv2.copyMakeBorder(
            resized_img,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        canvas_mask = cv2.copyMakeBorder(
            resized_mask,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )

        scaled_boxes = boxes_xyxy.copy()
        if len(scaled_boxes) > 0:
            scaled_boxes[:, [0, 2]] = scaled_boxes[:, [0, 2]] * scale + pad_left
            scaled_boxes[:, [1, 3]] = scaled_boxes[:, [1, 3]] * scale + pad_top

        return canvas_img, canvas_mask, scaled_boxes

    def _apply_photometric_jitter(self, bgr_image: np.ndarray) -> np.ndarray:
        """Apply mild brightness/contrast jitter to BGR uint8 image."""
        if random.random() >= self.color_jitter_prob:
            return bgr_image
        alpha = random.uniform(0.85, 1.15)  # contrast
        beta = random.uniform(-18.0, 18.0)  # brightness
        return cv2.convertScaleAbs(bgr_image, alpha=alpha, beta=beta)

    def normalize(self, bgr_image: np.ndarray) -> torch.Tensor:
        """Convert BGR uint8 image to normalized CHW float32 PyTorch tensor."""
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normed = (rgb - self.mean) / self.std
        chw = np.transpose(normed, (2, 0, 1)).astype(np.float32)
        return torch.from_numpy(chw)

    def __call__(
        self,
        bgr_image: np.ndarray,
        mask: np.ndarray,
        boxes_xyxy: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full resize, optional affine augmentation, and normalization."""
        img_lb, mask_lb, boxes_lb = self._apply_letterbox(bgr_image, mask, boxes_xyxy)

        if self.augment:
            angle = random.uniform(-self.max_rotation_deg, self.max_rotation_deg)
            scale_x = random.uniform(*self.scale_range)
            scale_y = scale_x * random.uniform(0.95, 1.05)
            shift_x = random.uniform(
                -self.max_translate_frac * self.out_width,
                self.max_translate_frac * self.out_width,
            )
            shift_y = random.uniform(
                -self.max_translate_frac * self.out_height,
                self.max_translate_frac * self.out_height,
            )
            shear = random.uniform(-self.max_shear_deg, self.max_shear_deg)
            hflip = random.random() < self.hflip_prob

            affine_m = build_affine_matrix(
                width=self.out_width,
                height=self.out_height,
                angle_deg=angle,
                scale_x=scale_x,
                scale_y=scale_y,
                shift_x=shift_x,
                shift_y=shift_y,
                shear_deg=shear,
                horizontal_flip=hflip,
            )

            img_warped = cv2.warpAffine(
                img_lb,
                affine_m,
                (self.out_width, self.out_height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(114, 114, 114),
            )
            mask_warped = cv2.warpAffine(
                mask_lb,
                affine_m,
                (self.out_width, self.out_height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            boxes_out, labels_out = transform_boxes_affine(
                boxes_lb,
                labels,
                affine_m,
                self.out_width,
                self.out_height,
            )
            img_warped = self._apply_photometric_jitter(img_warped)
        else:
            img_warped = img_lb
            mask_warped = mask_lb
            boxes_out = boxes_lb.astype(np.float32)
            labels_out = labels.astype(np.int64)

        image_tensor = self.normalize(img_warped)
        mask_tensor = torch.from_numpy(mask_warped.astype(np.int64))
        boxes_tensor = torch.from_numpy(boxes_out)
        labels_tensor = torch.from_numpy(labels_out)
        return image_tensor, mask_tensor, boxes_tensor, labels_tensor


def denormalize_to_bgr(
    image_tensor: torch.Tensor,
    mean: Tuple[float, float, float] = TASK_CONFIG.imagenet_mean,
    std: Tuple[float, float, float] = TASK_CONFIG.imagenet_std,
) -> np.ndarray:
    """Convert normalized CHW float tensor back to BGR uint8 numpy image."""
    img = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((img * std_arr + mean_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def render_sample_overlay(
    image_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    boxes_tensor: Optional[torch.Tensor] = None,
    labels_tensor: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Render an RGB image with semi-transparent mask and bounding boxes (RGB uint8)."""
    bgr = denormalize_to_bgr(image_tensor)
    mask_np = mask_tensor.detach().cpu().numpy()

    palette_bgr = {
        1: (113, 204, 46),  # circuit_board - green
        2: (219, 152, 52),  # microchip - blue
        3: (15, 196, 241),  # capacitor - yellow
        4: (60, 76, 231),  # connector - red
    }

    overlay = bgr.copy()
    for cat_id, color in palette_bgr.items():
        overlay[mask_np == cat_id] = color
    blended = cv2.addWeighted(overlay, 0.35, bgr, 0.65, 0.0)

    if boxes_tensor is not None and labels_tensor is not None:
        for box, label in zip(
            boxes_tensor.detach().cpu().tolist(),
            labels_tensor.detach().cpu().tolist(),
        ):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            color = palette_bgr.get(int(label), (255, 255, 255))
            name = TASK_CONFIG.id_to_name.get(int(label), str(label))
            cv2.rectangle(blended, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                blended,
                name,
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


class COCOCustomDataset(Dataset):
    """Custom PyTorch Dataset parsing COCO JSON directly with OpenCV transforms."""

    def __init__(
        self,
        annotations_path: Path = ANNOTATIONS_PATH,
        images_dir: Path = RAW_IMAGES_DIR,
        split: str = "train",
        train_ratio: float = TASK_CONFIG.train_split_ratio,
        seed: int = DEFAULT_SEED,
        transform: Optional[OpenCVTransformPipeline] = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "all"):
            raise ValueError(
                f"Unsupported split '{split}'. Expected 'train', 'val', or 'all'."
            )

        self.annotations_path = Path(annotations_path)
        self.images_dir = Path(images_dir)
        self.split = split

        coco_data = json.loads(self.annotations_path.read_text(encoding="utf-8"))
        self.categories: List[Dict[str, Any]] = coco_data["categories"]
        self.img_to_anns: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco_data["annotations"]:
            self.img_to_anns.setdefault(int(ann["image_id"]), []).append(ann)

        all_images: List[Dict[str, Any]] = sorted(
            coco_data["images"], key=lambda item: int(item["id"])
        )
        rng = random.Random(seed)
        shuffled = list(all_images)
        rng.shuffle(shuffled)

        split_idx = int(round(len(shuffled) * train_ratio))
        if split == "train":
            self.images = shuffled[:split_idx]
        elif split == "val":
            self.images = shuffled[split_idx:]
        else:
            self.images = shuffled

        if transform is not None:
            self.transform = transform
        else:
            self.transform = OpenCVTransformPipeline(
                image_size=TASK_CONFIG.image_size,
                augment=(split == "train"),
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        img_record = self.images[index]
        img_id = int(img_record["id"])
        file_name = str(img_record["file_name"])
        img_path = self.images_dir / file_name

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")

        height, width = bgr.shape[:2]
        anns = self.img_to_anns.get(img_id, [])

        mask = rasterize_coco_mask(height, width, anns)
        boxes_xyxy: List[List[float]] = []
        labels: List[int] = []
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w > 0.0 and h > 0.0:
                boxes_xyxy.append([x, y, x + w, y + h])
                labels.append(int(ann["category_id"]))

        boxes_arr = (
            np.array(boxes_xyxy, dtype=np.float32)
            if boxes_xyxy
            else np.zeros((0, 4), dtype=np.float32)
        )
        labels_arr = (
            np.array(labels, dtype=np.int64)
            if labels
            else np.zeros((0,), dtype=np.int64)
        )

        image_t, mask_t, boxes_t, labels_t = self.transform(
            bgr, mask, boxes_arr, labels_arr
        )
        return {
            "image": image_t,
            "mask": mask_t,
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": img_id,
            "file_name": file_name,
        }


def coco_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate fixed-shape image/mask tensors and variable-length box lists."""
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "image_id": [item["image_id"] for item in batch],
        "file_name": [item["file_name"] for item in batch],
    }


def create_dataloaders(
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
) -> Tuple[DataLoader, DataLoader]:
    """Create deterministic train and validation DataLoaders."""
    train_dataset = COCOCustomDataset(split="train", seed=seed)
    val_dataset = COCOCustomDataset(split="val", seed=seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_collate_fn,
    )
    return train_loader, val_loader


def run_geometry_and_loader_verification() -> None:
    """Verify affine box/mask geometry math and save augmented visual overlays."""
    ensure_directories()
    seed_everything(DEFAULT_SEED)

    # 1. Analytical geometry unit checks on synthetic square (W=200, H=200)
    synth_mask = np.zeros((200, 200), dtype=np.uint8)
    synth_mask[40:80, 20:100] = 2  # x1=20, y1=40, x2=100, y2=80
    synth_box = np.array([[20.0, 40.0, 100.0, 80.0]], dtype=np.float32)
    synth_lbl = np.array([2], dtype=np.int64)

    # Horizontal flip: x' = (200 - 1) - x maps [20, 100] -> [99, 179], pixels [20..99] -> [100..179]
    m_flip = build_affine_matrix(200, 200, horizontal_flip=True)
    warped_mask_flip = cv2.warpAffine(
        synth_mask, m_flip, (200, 200), flags=cv2.INTER_NEAREST
    )
    wb_flip, _ = transform_boxes_affine(synth_box, synth_lbl, m_flip, 200, 200)
    assert np.allclose(wb_flip[0], [99.0, 40.0, 179.0, 80.0], atol=1e-3), wb_flip
    ys, xs = np.where(warped_mask_flip == 2)
    assert xs.min() == 100 and xs.max() == 179 and ys.min() == 40 and ys.max() == 79

    # 90-degree CCW rotation around center (100, 100):
    # OpenCV positive angle rotates CCW: (x, y) -> (100 - (y - 100), 100 + (x - 100))?
    # Let's verify transformed box matches warped mask bounding rectangle exactly!
    m_rot = build_affine_matrix(200, 200, angle_deg=25.0, scale_x=0.9, scale_y=0.9)
    warped_mask_rot = cv2.warpAffine(
        synth_mask, m_rot, (200, 200), flags=cv2.INTER_NEAREST
    )
    wb_rot, _ = transform_boxes_affine(synth_box, synth_lbl, m_rot, 200, 200)
    ys_r, xs_r = np.where(warped_mask_rot == 2)
    # Warped mask pixels must sit strictly inside the tight axis-aligned box envelope
    assert xs_r.min() >= wb_rot[0][0] - 1.5 and xs_r.max() <= wb_rot[0][2] + 1.5
    assert ys_r.min() >= wb_rot[0][1] - 1.5 and ys_r.max() <= wb_rot[0][3] + 1.5
    print("[Verify] Analytical affine box/mask geometry checks PASSED.", flush=True)

    # 2. DataLoader & visual overlay verification on real COCO annotations
    train_loader, val_loader = create_dataloaders(batch_size=8)
    print(
        f"[Verify] Train samples: {len(train_loader.dataset)} | "
        f"Val samples: {len(val_loader.dataset)}",
        flush=True,
    )

    first_batch = next(iter(train_loader))
    print(
        f"[Verify] Batch image shape: {tuple(first_batch['image'].shape)} "
        f"dtype={first_batch['image'].dtype} | "
        f"mask shape: {tuple(first_batch['mask'].shape)} "
        f"unique_classes={torch.unique(first_batch['mask']).tolist()}",
        flush=True,
    )

    for i in range(min(6, len(first_batch["image"]))):
        overlay_rgb = render_sample_overlay(
            first_batch["image"][i],
            first_batch["mask"][i],
            first_batch["boxes"][i],
            first_batch["labels"][i],
        )
        out_path = DEBUG_VIS_DIR / f"aug_sample_{i + 1}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    print(
        f"[Verify] Saved 6 augmented sample overlays to {DEBUG_VIS_DIR}.",
        flush=True,
    )


if __name__ == "__main__":
    run_geometry_and_loader_verification()
