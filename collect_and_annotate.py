"""Phase 1: Automated high-resolution image collection and zero-shot COCO annotation.

Step 2 implements Playwright-based browser automation to scrape, validate,
deduplicate, and store high-resolution images in ``data/raw/``.
Step 3 implements zero-shot foundation-model annotation (Grounding DINO with
optional SlimSAM masks), strict COCO JSON export, and schema validation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote, urlparse

import cv2
import imagehash
import numpy as np
import requests
import torch
from PIL import Image
from playwright.sync_api import Page, sync_playwright
from pycocotools.coco import COCO
from torchvision.ops import batched_nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from config import (
    ANNOTATIONS_PATH,
    DATA_DIR,
    DEBUG_VIS_DIR,
    DEFAULT_SEED,
    RAW_IMAGES_DIR,
    TASK_CONFIG,
    ensure_directories,
    get_device,
    seed_everything,
)

VALID_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
USER_AGENT: str = (
    "AugleAIAssignmentScraper/1.0 "
    "(AI/ML Engineering Pipeline; educational dataset curation)"
)

EXTRA_FALLBACK_QUERIES: Tuple[str, ...] = (
    "printed circuit board",
    "motherboard",
    "integrated circuit microchip",
    "electrolytic capacitor pcb",
    "arduino circuit board",
    "raspberry pi board",
    "electronic circuit soldering",
    "computer motherboard closeup",
)


def _is_valid_candidate_href(href: str) -> bool:
    """Return True if a Wikimedia File: URL points to a supported raster extension."""
    parsed = urlparse(href)
    path_lower = unquote(parsed.path).lower()
    if "file:" not in path_lower:
        return False
    return any(path_lower.endswith(ext) for ext in VALID_EXTENSIONS)


def _wikimedia_filepath_url(file_page_href: str, target_width: int = 1280) -> str:
    """Convert a Wikimedia File page URL into a direct high-res Special:FilePath URL."""
    parsed = urlparse(file_page_href)
    filename = parsed.path.split("/wiki/File:", maxsplit=1)[-1]
    return (
        f"https://commons.wikimedia.org/wiki/Special:FilePath/{filename}"
        f"?width={target_width}"
    )


def _collect_candidates_for_query(
    page: Page,
    query: str,
    max_scrolls: int = 6,
    per_query_limit: int = 80,
) -> List[Dict[str, str]]:
    """Use Playwright to load Wikimedia MediaSearch and extract candidate image URLs."""
    encoded_query = query.replace(" ", "+")
    search_url = (
        "https://commons.wikimedia.org/w/index.php"
        f"?search={encoded_query}&title=Special:MediaSearch&type=image"
    )
    page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
    try:
        page.wait_for_selector("a.sdms-image-result", timeout=15000)
    except Exception:
        return []

    for _ in range(max_scrolls):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(1200)
        load_more = page.query_selector("button.sdms-load-more")
        if load_more and load_more.is_visible():
            try:
                load_more.click()
                page.wait_for_timeout(1500)
            except Exception:
                pass
        current_count = len(page.query_selector_all("a.sdms-image-result"))
        if current_count >= per_query_limit:
            break

    raw_items: List[Dict[str, str]] = page.eval_on_selector_all(
        "a.sdms-image-result",
        """els => els.map(el => ({
            href: el.href || "",
            title: el.title || ""
        }))""",
    )

    candidates: List[Dict[str, str]] = []
    for item in raw_items:
        href = item.get("href", "")
        if not _is_valid_candidate_href(href):
            continue
        candidates.append(
            {
                "query": query,
                "source_page": href,
                "image_url": _wikimedia_filepath_url(href, target_width=1280),
                "title": item.get("title", ""),
            }
        )
    return candidates[:per_query_limit]


def _download_and_validate_image(
    session: requests.Session,
    candidate: Dict[str, str],
    min_resolution: int,
    seen_sha256: Set[str],
    seen_phashes: List[imagehash.ImageHash],
    phash_threshold: int = 6,
) -> Optional[Tuple[np.ndarray, int, int, str, imagehash.ImageHash]]:
    """Download an image and verify resolution, integrity, and uniqueness."""
    try:
        resp = session.get(
            candidate["image_url"],
            timeout=20,
            allow_redirects=True,
        )
        if resp.status_code != 200 or not resp.content:
            return None
        content_type = resp.headers.get("Content-Type", "").lower()
        if "image" not in content_type:
            return None

        raw_bytes = resp.content
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if sha256 in seen_sha256:
            return None

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            return None

        height, width = bgr_img.shape[:2]
        if min(width, height) < min_resolution:
            return None

        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        phash = imagehash.phash(pil_img)
        if any((phash - existing) <= phash_threshold for existing in seen_phashes):
            return None

        return bgr_img, width, height, sha256, phash
    except Exception:
        return None


def scrape_images(
    queries: Sequence[str],
    output_dir: Path = RAW_IMAGES_DIR,
    target_count: int = TASK_CONFIG.max_raw_images,
    min_resolution: int = TASK_CONFIG.min_raw_resolution,
    headless: bool = True,
) -> List[Dict[str, Any]]:
    """Scrape high-resolution images with Playwright, validate, and save to disk."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_queries = list(dict.fromkeys([*queries, *EXTRA_FALLBACK_QUERIES]))
    candidates: List[Dict[str, str]] = []
    seen_pages: Set[str] = set()

    print(
        f"[Scrape] Launching Playwright Chromium (headless={headless})...", flush=True
    )
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1440, "height": 900},
        )
        page = context.new_page()

        for query in all_queries:
            found = _collect_candidates_for_query(page, query)
            new_count = 0
            for item in found:
                if item["source_page"] not in seen_pages:
                    seen_pages.add(item["source_page"])
                    candidates.append(item)
                    new_count += 1
            print(
                f"[Scrape] Query '{query}': +{new_count} unique candidates "
                f"(total={len(candidates)})",
                flush=True,
            )
            if len(candidates) >= target_count * 2:
                break

        browser.close()

    print(
        f"[Scrape] Downloading & validating up to {target_count} images "
        f"(min side >= {min_resolution}px)...",
        flush=True,
    )
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    seen_sha256: Set[str] = set()
    seen_phashes: List[imagehash.ImageHash] = []
    manifest: List[Dict[str, Any]] = []

    existing_files = sorted(output_dir.glob("img_*.jpg"))
    next_idx = len(existing_files) + 1
    for existing in existing_files:
        img = cv2.imread(str(existing))
        if img is not None:
            pil_existing = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            seen_phashes.append(imagehash.phash(pil_existing))
            seen_sha256.add(hashlib.sha256(existing.read_bytes()).hexdigest())
            h, w = img.shape[:2]
            manifest.append(
                {
                    "file_name": existing.name,
                    "width": w,
                    "height": h,
                    "source_page": "cached",
                    "image_url": "cached",
                }
            )

    for candidate in candidates:
        if len(manifest) >= target_count:
            break

        result = _download_and_validate_image(
            session=session,
            candidate=candidate,
            min_resolution=min_resolution,
            seen_sha256=seen_sha256,
            seen_phashes=seen_phashes,
        )
        if result is None:
            continue

        bgr_img, width, height, sha256, phash = result
        file_name = f"img_{next_idx:04d}.jpg"
        save_path = output_dir / file_name
        cv2.imwrite(str(save_path), bgr_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        seen_sha256.add(sha256)
        seen_phashes.append(phash)
        manifest.append(
            {
                "file_name": file_name,
                "width": width,
                "height": height,
                "query": candidate["query"],
                "source_page": candidate["source_page"],
                "image_url": candidate["image_url"],
            }
        )
        next_idx += 1

        if len(manifest) % 25 == 0 or len(manifest) == target_count:
            print(
                f"[Scrape] Saved {len(manifest)}/{target_count} high-res images.",
                flush=True,
            )

        time.sleep(0.15)

    manifest_path = DATA_DIR / "raw_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[Scrape] Done. Total valid high-res images in {output_dir}: {len(manifest)}",
        flush=True,
    )
    return manifest


def _resolve_category_id(raw_label: str) -> Optional[int]:
    """Map a Grounding DINO text label string back to a configured COCO category ID."""
    normalized = raw_label.strip().lower()
    if normalized in TASK_CONFIG.prompt_to_id:
        return TASK_CONFIG.prompt_to_id[normalized]

    # Grounding DINO can occasionally merge or truncate prompt tokens; prefer more
    # specific component prompts before the broader 'circuit board' label.
    priority_prompts = sorted(
        TASK_CONFIG.prompt_to_id.keys(),
        key=lambda p: (p == "circuit board", -len(p)),
    )
    for prompt in priority_prompts:
        if prompt in normalized:
            return TASK_CONFIG.prompt_to_id[prompt]

    # Handle rare subword truncation (e.g. 'microchi' -> 'microchip')
    for prompt, cat_id in TASK_CONFIG.prompt_to_id.items():
        if len(normalized) >= 5 and prompt.startswith(normalized):
            return cat_id
    return None


def _binary_mask_to_polygons(
    mask: np.ndarray,
    min_contour_area: float = 12.0,
) -> Tuple[List[List[float]], float]:
    """Convert a 2D boolean/uint8 mask into COCO polygon format and pixel area."""
    mask_u8 = (mask > 0).astype(np.uint8)
    pixel_area = float(mask_u8.sum())
    if pixel_area <= 0.0:
        return [], 0.0

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_contour_area:
            continue
        epsilon = 0.005 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            continue
        flat = [round(float(coord), 2) for pt in pts for coord in pt]
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons, pixel_area


def _save_annotation_preview(
    image_path: Path,
    image_annotations: Sequence[Dict[str, Any]],
    save_path: Path,
) -> None:
    """Render bounding boxes and labels onto a sample image for visual QA."""
    img = cv2.imread(str(image_path))
    if img is None:
        return

    palette = {
        1: (46, 204, 113),
        2: (52, 152, 219),
        3: (241, 196, 15),
        4: (231, 76, 60),
    }

    for ann in image_annotations:
        x, y, w, h = [int(round(v)) for v in ann["bbox"]]
        cat_id = int(ann["category_id"])
        color = palette.get(cat_id, (255, 255, 255))
        label_name = TASK_CONFIG.id_to_name.get(cat_id, str(cat_id))

        if ann.get("segmentation"):
            overlay = img.copy()
            for poly in ann["segmentation"]:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                cv2.fillPoly(overlay, [pts], color)
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)

        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            img,
            label_name,
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(save_path), img)


def annotate_images(
    raw_dir: Path = RAW_IMAGES_DIR,
    output_path: Path = ANNOTATIONS_PATH,
    with_sam: bool = False,
    box_threshold: float = TASK_CONFIG.box_threshold,
    text_threshold: float = TASK_CONFIG.text_threshold,
    nms_iou_threshold: float = TASK_CONFIG.nms_iou_threshold,
    detector_shortest_edge: int = 384,
    max_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Run zero-shot Grounding DINO (+ optional SlimSAM) and save COCO JSON."""
    ensure_directories()
    device = get_device()
    image_paths = sorted(
        p for p in raw_dir.iterdir() if p.suffix.lower() in VALID_EXTENSIONS
    )
    if max_images is not None:
        image_paths = image_paths[:max_images]

    if not image_paths:
        raise FileNotFoundError(f"No valid images found in {raw_dir}")

    print(
        f"[Annotate] Loading detector '{TASK_CONFIG.detector_model_id}' on {device}...",
        flush=True,
    )
    det_processor = AutoProcessor.from_pretrained(TASK_CONFIG.detector_model_id)
    det_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        TASK_CONFIG.detector_model_id
    ).to(device)
    det_model.eval()

    sam_processor: Optional[SamProcessor] = None
    sam_model: Optional[SamModel] = None
    if with_sam:
        print(
            f"[Annotate] Loading segmenter '{TASK_CONFIG.segmenter_model_id}' "
            f"on {device}...",
            flush=True,
        )
        sam_processor = SamProcessor.from_pretrained(TASK_CONFIG.segmenter_model_id)
        sam_model = SamModel.from_pretrained(TASK_CONFIG.segmenter_model_id).to(device)
        sam_model.eval()

    categories = [
        {
            "id": cat.id,
            "name": cat.name,
            "supercategory": cat.supercategory,
        }
        for cat in TASK_CONFIG.categories
    ]
    coco_images: List[Dict[str, Any]] = []
    coco_annotations: List[Dict[str, Any]] = []

    text_prompts = [TASK_CONFIG.grounding_text_prompts]
    next_image_id = 1
    next_ann_id = 1
    skipped_no_detections = 0
    vis_saved = 0
    start_time = time.time()

    for idx, img_path in enumerate(image_paths, start=1):
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        width, height = pil_img.size
        inputs = det_processor(
            images=pil_img,
            text=text_prompts,
            size={
                "shortest_edge": detector_shortest_edge,
                "longest_edge": 512,
            },
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        with torch.no_grad():
            outputs = det_model(**inputs)

        results = det_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(height, width)],
        )
        result = results[0]

        raw_boxes = result["boxes"].cpu()
        raw_scores = result["scores"].cpu()
        raw_labels = result.get("text_labels", result.get("labels", []))

        valid_boxes: List[List[float]] = []
        valid_scores: List[float] = []
        valid_cat_ids: List[int] = []

        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            cat_id = _resolve_category_id(str(label))
            if cat_id is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            x1 = max(0.0, min(x1, float(width)))
            y1 = max(0.0, min(y1, float(height)))
            x2 = max(0.0, min(x2, float(width)))
            y2 = max(0.0, min(y2, float(height)))
            if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                continue
            box_area_ratio = ((x2 - x1) * (y2 - y1)) / max(float(width * height), 1.0)
            # Filter noisy full-frame boxes predicted for small component classes
            if cat_id != 1 and box_area_ratio > 0.85:
                continue
            valid_boxes.append([x1, y1, x2, y2])
            valid_scores.append(float(score.item()))
            valid_cat_ids.append(cat_id)

        if not valid_boxes:
            skipped_no_detections += 1
            continue

        boxes_t = torch.tensor(valid_boxes, dtype=torch.float32)
        scores_t = torch.tensor(valid_scores, dtype=torch.float32)
        labels_t = torch.tensor(valid_cat_ids, dtype=torch.int64)
        keep_indices = batched_nms(boxes_t, scores_t, labels_t, nms_iou_threshold)

        kept_boxes = boxes_t[keep_indices].tolist()
        kept_cat_ids = labels_t[keep_indices].tolist()

        if not kept_boxes:
            skipped_no_detections += 1
            continue

        sam_masks: Optional[List[np.ndarray]] = None
        if sam_processor is not None and sam_model is not None:
            sam_inputs = sam_processor(
                pil_img,
                input_boxes=[kept_boxes],
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                sam_outputs = sam_model(**sam_inputs)
            post_masks = sam_processor.image_processor.post_process_masks(
                sam_outputs.pred_masks.cpu(),
                sam_inputs["original_sizes"].cpu(),
                sam_inputs["reshaped_input_sizes"].cpu(),
            )[0]
            iou_scores = sam_outputs.iou_scores.cpu()[0]
            sam_masks = []
            for box_idx in range(len(kept_boxes)):
                best_mask_idx = int(torch.argmax(iou_scores[box_idx]).item())
                sam_masks.append(post_masks[box_idx, best_mask_idx].numpy() > 0)

        image_id = next_image_id
        next_image_id += 1
        coco_images.append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        image_anns: List[Dict[str, Any]] = []
        for det_idx, (box_xyxy, cat_id) in enumerate(zip(kept_boxes, kept_cat_ids)):
            x1, y1, x2, y2 = box_xyxy
            bbox_w = round(x2 - x1, 2)
            bbox_h = round(y2 - y1, 2)
            if bbox_w <= 0.0 or bbox_h <= 0.0:
                continue

            segmentation: List[List[float]] = []
            area = round(bbox_w * bbox_h, 2)
            if sam_masks is not None:
                polygons, mask_area = _binary_mask_to_polygons(sam_masks[det_idx])
                if polygons and mask_area > 0.0:
                    segmentation = polygons
                    area = round(mask_area, 2)

            ann_record: Dict[str, Any] = {
                "id": next_ann_id,
                "image_id": image_id,
                "category_id": int(cat_id),
                "bbox": [round(x1, 2), round(y1, 2), bbox_w, bbox_h],
                "area": area,
                "segmentation": segmentation,
                "iscrowd": 0,
            }
            next_ann_id += 1
            coco_annotations.append(ann_record)
            image_anns.append(ann_record)

        if vis_saved < 6 and image_anns:
            _save_annotation_preview(
                img_path,
                image_anns,
                DEBUG_VIS_DIR / f"raw_annotated_{img_path.stem}.jpg",
            )
            vis_saved += 1

        if idx % 15 == 0 or idx == len(image_paths):
            elapsed = time.time() - start_time
            rate = idx / max(elapsed, 1e-6)
            eta = (len(image_paths) - idx) / max(rate, 1e-6)
            print(
                f"[Annotate] {idx}/{len(image_paths)} images | "
                f"annotated={len(coco_images)} | anns={len(coco_annotations)} | "
                f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    coco_payload: Dict[str, Any] = {
        "info": {
            "description": "Augle AI Assignment - Zero-Shot PCB & Components Dataset",
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "date_created": datetime.now(timezone.utc).isoformat(),
            "detector_model": TASK_CONFIG.detector_model_id,
            "segmenter_model": TASK_CONFIG.segmenter_model_id if with_sam else "none",
        },
        "licenses": [
            {
                "id": 1,
                "name": "Wikimedia Commons Open Media",
                "url": "https://commons.wikimedia.org/",
            }
        ],
        "categories": categories,
        "images": coco_images,
        "annotations": coco_annotations,
    }

    output_path.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")
    print(
        f"[Annotate] Saved COCO JSON to {output_path} "
        f"(images={len(coco_images)}, annotations={len(coco_annotations)}, "
        f"skipped_empty={skipped_no_detections})",
        flush=True,
    )
    return coco_payload


def validate_coco_json(
    coco_path: Path = ANNOTATIONS_PATH,
    images_dir: Path = RAW_IMAGES_DIR,
    min_images: int = TASK_CONFIG.target_annotated_images,
) -> Dict[str, Any]:
    """Strictly validate COCO JSON schema, geometry bounds, and pycocotools load."""
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO file not found: {coco_path}")

    data = json.loads(coco_path.read_text(encoding="utf-8"))
    required_top_keys = {"info", "licenses", "categories", "images", "annotations"}
    missing_keys = required_top_keys - set(data.keys())
    if missing_keys:
        raise ValueError(f"COCO JSON missing top-level keys: {sorted(missing_keys)}")

    categories = data["categories"]
    images = data["images"]
    annotations = data["annotations"]

    if not categories or not images or not annotations:
        raise ValueError(
            "COCO JSON must have non-empty categories, images, and annotations."
        )

    cat_ids = {int(c["id"]) for c in categories}
    if len(cat_ids) != len(categories):
        raise ValueError("Duplicate category IDs detected.")

    image_map: Dict[int, Dict[str, Any]] = {}
    for img in images:
        img_id = int(img["id"])
        if img_id in image_map:
            raise ValueError(f"Duplicate image ID: {img_id}")
        if int(img["width"]) <= 0 or int(img["height"]) <= 0:
            raise ValueError(f"Invalid dimensions for image ID {img_id}")
        if not (images_dir / img["file_name"]).exists():
            raise FileNotFoundError(
                f"Referenced image missing on disk: {images_dir / img['file_name']}"
            )
        image_map[img_id] = img

    seen_ann_ids: Set[int] = set()
    class_counts: Dict[str, int] = {c["name"]: 0 for c in categories}
    cat_id_to_name = {int(c["id"]): c["name"] for c in categories}

    for ann in annotations:
        ann_id = int(ann["id"])
        if ann_id in seen_ann_ids:
            raise ValueError(f"Duplicate annotation ID: {ann_id}")
        seen_ann_ids.add(ann_id)

        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        if img_id not in image_map:
            raise ValueError(
                f"Annotation {ann_id} references unknown image_id {img_id}"
            )
        if cat_id not in cat_ids:
            raise ValueError(
                f"Annotation {ann_id} references unknown category_id {cat_id}"
            )

        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Annotation {ann_id} has malformed bbox: {bbox}")
        x, y, w, h = [float(v) for v in bbox]
        img_w = float(image_map[img_id]["width"])
        img_h = float(image_map[img_id]["height"])
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"Annotation {ann_id} has non-positive box size: {bbox}")
        if (
            x < -1e-3
            or y < -1e-3
            or (x + w) > (img_w + 1e-2)
            or (y + h) > (img_h + 1e-2)
        ):
            raise ValueError(
                f"Annotation {ann_id} bbox {bbox} exceeds image bounds ({img_w}, {img_h})"
            )

        if float(ann["area"]) <= 0.0:
            raise ValueError(
                f"Annotation {ann_id} has non-positive area: {ann['area']}"
            )
        if int(ann["iscrowd"]) not in (0, 1):
            raise ValueError(
                f"Annotation {ann_id} has invalid iscrowd: {ann['iscrowd']}"
            )

        class_counts[cat_id_to_name[cat_id]] += 1

    # Verify native pycocotools COCO parser compatibility
    coco_api = COCO(str(coco_path))
    assert len(coco_api.imgs) == len(images), "pycocotools image count mismatch"
    assert len(coco_api.anns) == len(annotations), (
        "pycocotools annotation count mismatch"
    )

    if len(images) < min_images:
        print(
            f"[Validate][WARN] Annotated images ({len(images)}) < target ({min_images}).",
            flush=True,
        )

    summary = {
        "valid": True,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_categories": len(categories),
        "class_counts": class_counts,
    }
    print(f"[Validate] COCO JSON valid: {json.dumps(summary)}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for scraping and auto-annotation."""
    parser = argparse.ArgumentParser(
        description="Phase 1: Playwright scraper & zero-shot COCO auto-annotator."
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Run only Playwright high-resolution image scraping.",
    )
    parser.add_argument(
        "--annotate-only",
        action="store_true",
        help="Run only zero-shot annotation on existing images in data/raw/.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate existing data/annotations.json.",
    )
    parser.add_argument(
        "--with-sam",
        action="store_true",
        help="Also run SlimSAM to extract pixel segmentation polygons.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of raw images to annotate (for quick testing).",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=TASK_CONFIG.max_raw_images,
        help="Target number of high-resolution raw images to collect.",
    )
    parser.add_argument(
        "--min-res",
        type=int,
        default=TASK_CONFIG.min_raw_resolution,
        help="Minimum shorter-side pixel resolution.",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run Chromium in visible (non-headless) mode.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for Phase 1 scraping and annotation pipeline."""
    seed_everything(DEFAULT_SEED)
    ensure_directories()
    args = parse_args()

    if args.validate_only:
        validate_coco_json(ANNOTATIONS_PATH, RAW_IMAGES_DIR)
        return

    if not args.annotate_only:
        scrape_images(
            queries=TASK_CONFIG.search_queries,
            output_dir=RAW_IMAGES_DIR,
            target_count=args.target_count,
            min_resolution=args.min_res,
            headless=not args.headed,
        )

    if not args.scrape_only:
        annotate_images(
            raw_dir=RAW_IMAGES_DIR,
            output_path=ANNOTATIONS_PATH,
            with_sam=args.with_sam,
            max_images=args.max_images,
        )
        validate_coco_json(ANNOTATIONS_PATH, RAW_IMAGES_DIR)


if __name__ == "__main__":
    main()
