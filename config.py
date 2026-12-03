"""Centralized project configuration, task specification, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_IMAGES_DIR: Path = DATA_DIR / "raw"
DEBUG_VIS_DIR: Path = DATA_DIR / "debug_visualizations"
ANNOTATIONS_PATH: Path = DATA_DIR / "annotations.json"

CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
TRAINING_METRICS_PATH: Path = LOGS_DIR / "training_metrics.jsonl"
TENSORBOARD_DIR: Path = PROJECT_ROOT / "runs"

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class CategorySpec:
    """Definition of a COCO object category and its zero-shot text prompt."""

    id: int
    name: str
    supercategory: str
    prompt: str


# Multi-scale PCB/electronics categories chosen to provide varied object sizes
# and natural class imbalance for Phase 3 RAG + area auditing.
TARGET_CATEGORIES: Tuple[CategorySpec, ...] = (
    CategorySpec(
        id=1,
        name="circuit_board",
        supercategory="electronics",
        prompt="circuit board",
    ),
    CategorySpec(
        id=2,
        name="microchip",
        supercategory="electronic_component",
        prompt="microchip",
    ),
    CategorySpec(
        id=3,
        name="capacitor",
        supercategory="electronic_component",
        prompt="capacitor",
    ),
    CategorySpec(
        id=4,
        name="connector",
        supercategory="electronic_component",
        prompt="electronic connector",
    ),
)

SEARCH_QUERIES: Tuple[str, ...] = (
    "printed circuit board macro",
    "motherboard electronic components closeup",
    "pcb microcontroller capacitor",
    "electronic circuit board high resolution",
    "embedded electronics hardware board",
)


@dataclass(frozen=True)
class VisionTaskConfig:
    """Configuration for Phase 1 annotation and Phase 2 training."""

    domain: str = "circuit_boards"
    categories: Tuple[CategorySpec, ...] = TARGET_CATEGORIES
    search_queries: Tuple[str, ...] = SEARCH_QUERIES

    # Phase 1 scraping & filtering thresholds
    min_raw_resolution: int = 512
    target_annotated_images: int = 150
    max_raw_images: int = 190

    # Zero-shot foundation models (CPU-friendly defaults)
    detector_model_id: str = "IDEA-Research/grounding-dino-tiny"
    segmenter_model_id: str = "Zigeng/SlimSAM-uniform-50"
    box_threshold: float = 0.28
    text_threshold: float = 0.25
    nms_iou_threshold: float = 0.50

    # Phase 2 OpenCV preprocessing & Custom Residual U-Net setup
    image_size: Tuple[int, int] = (256, 256)  # (height, width)
    train_split_ratio: float = 0.8
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    min_box_area_after_aug: float = 16.0
    min_box_visibility_ratio: float = 0.15

    # Derived lookup maps
    id_to_name: Dict[int, str] = field(init=False)
    name_to_id: Dict[str, int] = field(init=False)
    prompt_to_id: Dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "id_to_name",
            {cat.id: cat.name for cat in self.categories},
        )
        object.__setattr__(
            self,
            "name_to_id",
            {cat.name: cat.id for cat in self.categories},
        )
        object.__setattr__(
            self,
            "prompt_to_id",
            {cat.prompt.lower(): cat.id for cat in self.categories},
        )

    @property
    def num_classes(self) -> int:
        """Total segmentation classes including background (index 0)."""
        return len(self.categories) + 1

    @property
    def grounding_text_prompts(self) -> List[str]:
        """List of zero-shot detection prompts in category order."""
        return [cat.prompt for cat in self.categories]


TASK_CONFIG = VisionTaskConfig()


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATA_DIR,
        RAW_IMAGES_DIR,
        DEBUG_VIS_DIR,
        CHECKPOINTS_DIR,
        LOGS_DIR,
        TENSORBOARD_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except ImportError:
        pass


def get_device() -> str:
    """Return the best available compute device string ('cuda' or 'cpu')."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
