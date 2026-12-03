"""Phase 3: Agentic RAG Data Auditor over COCO JSON and training metrics.

Implements:
- Document ingestion and semantic chunking over COCO JSON (``data/annotations.json``)
  and epoch telemetry (``logs/training_metrics.jsonl``).
- Dense vector indexing & cosine similarity retrieval using
  ``sentence-transformers/all-MiniLM-L6-v2`` and ``faiss-cpu``.
- Deterministic Python auditing tools invoked via LLM tool/function calling:
  1. ``analyze_bbox_areas``: exact area computation and small/outlier box detection.
  2. ``analyze_class_distribution``: class counts, imbalance ratio, size per class.
  3. ``inspect_training_metrics``: epoch trends, early stopping, per-class IoU gaps.
- Supports local Hugging Face (``Qwen/Qwen2.5-0.5B-Instruct``) with zero API keys,
  plus optional Gemini (``google-genai``) and OpenAI (``openai``) backends.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    ANNOTATIONS_PATH,
    DEFAULT_SEED,
    LOGS_DIR,
    TRAINING_METRICS_PATH,
    ensure_directories,
    seed_everything,
)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LOCAL_LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class AuditDocument:
    """Single retrievable chunk stored in the FAISS vector index."""

    doc_id: str
    doc_type: str
    text: str
    metadata: Dict[str, Any]


def build_auditor_documents(
    annotations_path: Path = ANNOTATIONS_PATH,
    metrics_path: Path = TRAINING_METRICS_PATH,
) -> List[AuditDocument]:
    """Ingest COCO JSON and training metrics JSONL into semantic chunks."""
    if not annotations_path.exists():
        raise FileNotFoundError(f"COCO annotations not found: {annotations_path}")

    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = coco.get("images", [])
    categories = coco.get("categories", [])
    annotations = coco.get("annotations", [])

    cat_map = {int(c["id"]): str(c["name"]) for c in categories}
    img_map = {int(img["id"]): img for img in images}
    img_to_anns: Dict[int, List[Dict[str, Any]]] = {}
    cat_to_anns: Dict[int, List[Dict[str, Any]]] = {
        int(c["id"]): [] for c in categories
    }

    for ann in annotations:
        img_to_anns.setdefault(int(ann["image_id"]), []).append(ann)
        cat_id = int(ann["category_id"])
        cat_to_anns.setdefault(cat_id, []).append(ann)

    docs: List[AuditDocument] = []

    # 1. Global dataset summary chunk
    widths = [int(img["width"]) for img in images]
    heights = [int(img["height"]) for img in images]
    cat_summary_str = ", ".join(
        f"{cat_map[cid]}={len(anns)}" for cid, anns in sorted(cat_to_anns.items())
    )
    docs.append(
        AuditDocument(
            doc_id="dataset_overview",
            doc_type="dataset_summary",
            text=(
                f"Dataset Overview: {len(images)} annotated images and {len(annotations)} "
                f"bounding-box annotations across {len(categories)} categories "
                f"({cat_summary_str}). Image width range {min(widths)}-{max(widths)} px, "
                f"height range {min(heights)}-{max(heights)} px."
            ),
            metadata={"num_images": len(images), "num_annotations": len(annotations)},
        )
    )

    # 2. Per-category statistical summary chunks
    for cat in categories:
        cid = int(cat["id"])
        cname = str(cat["name"])
        anns = cat_to_anns.get(cid, [])
        areas = [float(a["bbox"][2]) * float(a["bbox"][3]) for a in anns]
        rel_areas = []
        for a in anns:
            im = img_map.get(int(a["image_id"]))
            if im:
                rel_areas.append(
                    100.0
                    * (float(a["bbox"][2]) * float(a["bbox"][3]))
                    / max(float(im["width"] * im["height"]), 1.0)
                )
        mean_area = statistics.mean(areas) if areas else 0.0
        med_rel = statistics.median(rel_areas) if rel_areas else 0.0
        docs.append(
            AuditDocument(
                doc_id=f"category_{cname}",
                doc_type="category_summary",
                text=(
                    f"Category '{cname}' (id={cid}, supercategory={cat['supercategory']}): "
                    f"{len(anns)} instances ({(100.0 * len(anns) / max(len(annotations), 1)):.1f}% "
                    f"of annotations). Mean box area {mean_area:.1f} px^2, median relative "
                    f"image coverage {med_rel:.2f}%."
                ),
                metadata={
                    "category_id": cid,
                    "category_name": cname,
                    "count": len(anns),
                },
            )
        )

    # 3. Per-image annotation chunks
    for img in images:
        iid = int(img["id"])
        fname = str(img["file_name"])
        iw, ih = int(img["width"]), int(img["height"])
        anns = img_to_anns.get(iid, [])
        ann_descriptions: List[str] = []
        class_names_present: List[str] = []
        for a in anns:
            cname = cat_map.get(int(a["category_id"]), "unknown")
            class_names_present.append(cname)
            x, y, w, h = [round(float(v), 1) for v in a["bbox"]]
            area_px = w * h
            rel_pct = 100.0 * area_px / max(float(iw * ih), 1.0)
            ann_descriptions.append(
                f"{cname} (ann_id={a['id']}, bbox=[{x},{y},{w},{h}], "
                f"area={area_px:.0f}px^2, rel={rel_pct:.2f}%)"
            )
        docs.append(
            AuditDocument(
                doc_id=f"image_{iid:04d}_{fname}",
                doc_type="image_record",
                text=(
                    f"Image {fname} (image_id={iid}, resolution={iw}x{ih}) has "
                    f"{len(anns)} annotations: " + "; ".join(ann_descriptions)
                ),
                metadata={
                    "image_id": iid,
                    "file_name": fname,
                    "classes": sorted(set(class_names_present)),
                    "num_anns": len(anns),
                },
            )
        )

    # 4. Training metrics log chunks (if training has been run)
    if metrics_path.exists():
        lines = [
            ln.strip()
            for ln in metrics_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        epoch_records = [json.loads(ln) for ln in lines]
        if epoch_records:
            best_ep = min(epoch_records, key=lambda r: float(r["val_loss"]))
            last_ep = epoch_records[-1]
            docs.append(
                AuditDocument(
                    doc_id="training_summary",
                    doc_type="training_summary",
                    text=(
                        f"Training Summary: {len(epoch_records)} epochs completed "
                        f"(model_params={last_ep.get('model_params')}). Best checkpoint "
                        f"at epoch {best_ep['epoch']} with val_loss={best_ep['val_loss']}, "
                        f"val_mIoU={best_ep['val_miou']}, val_acc={best_ep['val_pixel_acc']}. "
                        f"Final epoch {last_ep['epoch']} had train_loss={last_ep['train_loss']}, "
                        f"val_loss={last_ep['val_loss']}, val_mIoU={last_ep['val_miou']}, "
                        f"val_acc={last_ep['val_pixel_acc']}, "
                        f"early_stop_counter={last_ep['early_stop_counter']}."
                    ),
                    metadata={"num_epochs": len(epoch_records)},
                )
            )
            for rec in epoch_records:
                iou_str = ", ".join(
                    f"{k}={v}" for k, v in rec.get("per_class_iou", {}).items()
                )
                docs.append(
                    AuditDocument(
                        doc_id=f"epoch_{int(rec['epoch']):02d}",
                        doc_type="training_epoch",
                        text=(
                            f"Epoch {rec['epoch']}: train_loss={rec['train_loss']}, "
                            f"val_loss={rec['val_loss']}, val_mIoU={rec['val_miou']}, "
                            f"val_pixel_acc={rec['val_pixel_acc']}, lr={rec['learning_rate']}, "
                            f"is_best={rec['is_best_checkpoint']}, per_class_iou=({iou_str})."
                        ),
                        metadata={"epoch": int(rec["epoch"])},
                    )
                )

    return docs


class FAISSVectorStore:
    """Dense semantic vector store backed by SentenceTransformers + FAISS IndexFlatIP."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.documents: List[AuditDocument] = []
        self.index: Optional[faiss.IndexFlatIP] = None

    def build_index(self, documents: Sequence[AuditDocument]) -> None:
        """Encode all documents into normalized embeddings and build FAISS index."""
        self.documents = list(documents)
        texts = [doc.text for doc in self.documents]
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb_f32 = np.asarray(embeddings, dtype=np.float32)
        dim = emb_f32.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(emb_f32)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[AuditDocument, float]]:
        """Retrieve top-k documents most similar to the natural-language query."""
        if self.index is None or not self.documents:
            raise RuntimeError("Vector store is empty. Call build_index() first.")

        q_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_f32 = np.asarray(q_vec, dtype=np.float32)
        scores, indices = self.index.search(q_f32, min(top_k, len(self.documents)))
        results: List[Tuple[AuditDocument, float]] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if 0 <= idx < len(self.documents):
                results.append((self.documents[idx], round(float(score), 4)))
        return results


# ---------------------------------------------------------------------------
# Deterministic Python Auditing Tools (exposed to the LLM via Tool Calling)
# ---------------------------------------------------------------------------


def analyze_bbox_areas(
    min_area_px: float = 5000.0,
    min_rel_pct: float = 1.0,
    max_aspect_ratio: float = 8.0,
    annotations_path: Path = ANNOTATIONS_PATH,
) -> Dict[str, Any]:
    """Parse COCO JSON directly, compute exact box areas, and flag tiny/outlier boxes."""
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    img_map = {int(im["id"]): im for im in coco["images"]}
    cat_map = {int(c["id"]): str(c["name"]) for c in coco["categories"]}

    all_areas: List[float] = []
    all_rel_pcts: List[float] = []
    suspicious_small: List[Dict[str, Any]] = []
    extreme_aspect: List[Dict[str, Any]] = []
    small_by_class: Dict[str, int] = {name: 0 for name in cat_map.values()}

    for ann in coco["annotations"]:
        img = img_map[int(ann["image_id"])]
        cname = cat_map.get(int(ann["category_id"]), "unknown")
        x, y, w, h = [float(v) for v in ann["bbox"]]
        area_px = w * h
        img_area = max(float(img["width"] * img["height"]), 1.0)
        rel_pct = 100.0 * area_px / img_area
        aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))

        all_areas.append(area_px)
        all_rel_pcts.append(rel_pct)

        if area_px < min_area_px or rel_pct < min_rel_pct:
            small_by_class[cname] = small_by_class.get(cname, 0) + 1
            suspicious_small.append(
                {
                    "annotation_id": int(ann["id"]),
                    "image_id": int(ann["image_id"]),
                    "file_name": img["file_name"],
                    "category": cname,
                    "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                    "area_px": round(area_px, 1),
                    "relative_area_pct": round(rel_pct, 3),
                }
            )

        if aspect > max_aspect_ratio:
            extreme_aspect.append(
                {
                    "annotation_id": int(ann["id"]),
                    "file_name": img["file_name"],
                    "category": cname,
                    "aspect_ratio": round(aspect, 2),
                    "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                }
            )

    suspicious_small.sort(key=lambda item: item["relative_area_pct"])
    sorted_areas = sorted(all_areas)
    sorted_rels = sorted(all_rel_pcts)
    affected_classes = {k: v for k, v in small_by_class.items() if v > 0}
    sample_files = sorted({item["file_name"] for item in suspicious_small[:5]})
    summary_msg = (
        f"Found {len(suspicious_small)} suspiciously small bounding boxes "
        f"(area < {min_area_px:.0f} px^2 or relative area < {min_rel_pct:.1f}%) "
        f"out of {len(all_areas)} total annotations. Affected classes: "
        f"{affected_classes}. Sample files: {sample_files}."
    )

    return {
        "summary": summary_msg,
        "total_annotations": len(all_areas),
        "thresholds": {
            "min_area_px": min_area_px,
            "min_rel_pct": min_rel_pct,
            "max_aspect_ratio": max_aspect_ratio,
        },
        "area_px_stats": {
            "min": round(sorted_areas[0], 1) if sorted_areas else 0.0,
            "median": round(statistics.median(sorted_areas), 1)
            if sorted_areas
            else 0.0,
            "max": round(sorted_areas[-1], 1) if sorted_areas else 0.0,
        },
        "relative_area_pct_stats": {
            "min": round(sorted_rels[0], 3) if sorted_rels else 0.0,
            "median": round(statistics.median(sorted_rels), 3) if sorted_rels else 0.0,
            "max": round(sorted_rels[-1], 3) if sorted_rels else 0.0,
        },
        "suspicious_small_count": len(suspicious_small),
        "suspicious_small_by_class": affected_classes,
        "smallest_5_examples": suspicious_small[:5],
        "extreme_aspect_count": len(extreme_aspect),
        "extreme_aspect_examples": extreme_aspect[:3],
    }


def analyze_class_distribution(
    annotations_path: Path = ANNOTATIONS_PATH,
) -> Dict[str, Any]:
    """Compute exact per-category counts, class imbalance ratio, and box sizes."""
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    img_map = {int(im["id"]): im for im in coco["images"]}
    cat_map = {int(c["id"]): str(c["name"]) for c in coco["categories"]}

    per_class: Dict[str, Dict[str, Any]] = {
        cname: {"count": 0, "areas_px": [], "rel_pcts": [], "image_ids": set()}
        for cname in cat_map.values()
    }

    for ann in coco["annotations"]:
        cname = cat_map.get(int(ann["category_id"]), "unknown")
        img = img_map[int(ann["image_id"])]
        w, h = float(ann["bbox"][2]), float(ann["bbox"][3])
        area_px = w * h
        rel_pct = 100.0 * area_px / max(float(img["width"] * img["height"]), 1.0)
        entry = per_class[cname]
        entry["count"] += 1
        entry["areas_px"].append(area_px)
        entry["rel_pcts"].append(rel_pct)
        entry["image_ids"].add(int(ann["image_id"]))

    total_anns = max(len(coco["annotations"]), 1)
    total_imgs = max(len(coco["images"]), 1)
    stats_summary: Dict[str, Dict[str, Any]] = {}
    counts: List[int] = []

    for cname, data in per_class.items():
        cnt = int(data["count"])
        counts.append(cnt)
        stats_summary[cname] = {
            "count": cnt,
            "share_pct": round(100.0 * cnt / total_anns, 2),
            "images_present": len(data["image_ids"]),
            "image_coverage_pct": round(100.0 * len(data["image_ids"]) / total_imgs, 2),
            "median_area_px": round(statistics.median(data["areas_px"]), 1)
            if data["areas_px"]
            else 0.0,
            "median_relative_area_pct": round(statistics.median(data["rel_pcts"]), 2)
            if data["rel_pcts"]
            else 0.0,
        }

    nonzero_counts = [c for c in counts if c > 0]
    imbalance_ratio = (
        round(max(nonzero_counts) / min(nonzero_counts), 2) if nonzero_counts else 0.0
    )
    majority_class = max(stats_summary, key=lambda k: stats_summary[k]["count"])
    minority_class = min(stats_summary, key=lambda k: stats_summary[k]["count"])
    summary_msg = (
        f"Across {len(coco['annotations'])} annotations in {len(coco['images'])} images, "
        f"the max-to-min class imbalance ratio is {imbalance_ratio}x. "
        f"Majority class: {majority_class} ({stats_summary[majority_class]['count']}, "
        f"{stats_summary[majority_class]['share_pct']}%). "
        f"Minority class: {minority_class} ({stats_summary[minority_class]['count']}, "
        f"{stats_summary[minority_class]['share_pct']}%)."
    )

    return {
        "summary": summary_msg,
        "total_images": len(coco["images"]),
        "total_annotations": len(coco["annotations"]),
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "majority_class": majority_class,
        "minority_class": minority_class,
        "per_class_stats": stats_summary,
    }


def inspect_training_metrics(
    metrics_path: Path = TRAINING_METRICS_PATH,
) -> Dict[str, Any]:
    """Read training_metrics.jsonl and summarize loss trends, spikes, and IoU gaps."""
    if not metrics_path.exists():
        return {"error": f"Metrics log not found at {metrics_path}"}

    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        return {"error": "Training metrics log is empty."}

    best_loss_ep = min(records, key=lambda r: float(r["val_loss"]))
    best_miou_ep = max(records, key=lambda r: float(r["val_miou"]))
    peak_val_loss_ep = max(records, key=lambda r: float(r["val_loss"]))
    last_ep = records[-1]

    summary_msg = (
        f"{len(records)} epochs ran. Best val_loss={best_loss_ep['val_loss']} at "
        f"epoch {best_loss_ep['epoch']}. Validation loss spiked to "
        f"{peak_val_loss_ep['val_loss']} at epoch {peak_val_loss_ep['epoch']}. "
        f"Early stopping triggered at epoch {last_ep['epoch']} "
        f"(val_mIoU={last_ep['val_miou']}, val_acc={last_ep['val_pixel_acc']}). "
        f"Lowest IoU classes at epoch {best_miou_ep['epoch']}: "
        f"capacitor={best_miou_ep['per_class_iou'].get('capacitor')}, "
        f"connector={best_miou_ep['per_class_iou'].get('connector')}, "
        f"microchip={best_miou_ep['per_class_iou'].get('microchip')}."
    )

    return {
        "summary": summary_msg,
        "epochs_completed": len(records),
        "model_params": last_ep.get("model_params"),
        "best_val_loss_epoch": {
            "epoch": best_loss_ep["epoch"],
            "val_loss": best_loss_ep["val_loss"],
            "val_miou": best_loss_ep["val_miou"],
            "val_pixel_acc": best_loss_ep["val_pixel_acc"],
        },
        "best_val_miou_epoch": {
            "epoch": best_miou_ep["epoch"],
            "val_miou": best_miou_ep["val_miou"],
            "val_pixel_acc": best_miou_ep["val_pixel_acc"],
            "per_class_iou": best_miou_ep["per_class_iou"],
        },
        "worst_val_loss_spike_epoch": {
            "epoch": peak_val_loss_ep["epoch"],
            "val_loss": peak_val_loss_ep["val_loss"],
        },
        "final_epoch": {
            "epoch": last_ep["epoch"],
            "train_loss": last_ep["train_loss"],
            "val_loss": last_ep["val_loss"],
            "val_minus_train_loss_gap": round(
                float(last_ep["val_loss"]) - float(last_ep["train_loss"]), 5
            ),
            "early_stop_triggered": last_ep["early_stop_counter"] >= 4,
            "early_stop_counter": last_ep["early_stop_counter"],
        },
    }


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "analyze_bbox_areas": analyze_bbox_areas,
    "analyze_class_distribution": analyze_class_distribution,
    "inspect_training_metrics": inspect_training_metrics,
}

OPENAI_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "analyze_bbox_areas",
            "description": (
                "Parse COCO JSON annotations directly to compute exact bounding-box "
                "pixel areas and relative image percentages, flagging suspiciously "
                "small bounding boxes and extreme aspect-ratio outliers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "min_area_px": {
                        "type": "number",
                        "description": "Minimum pixel area threshold (default 5000.0).",
                    },
                    "min_rel_pct": {
                        "type": "number",
                        "description": "Minimum relative image area percentage (default 1.0).",
                    },
                    "max_aspect_ratio": {
                        "type": "number",
                        "description": "Maximum allowed box aspect ratio (default 8.0).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_class_distribution",
            "description": (
                "Compute exact per-category annotation counts, dataset percentage shares, "
                "imbalance ratio (max/min), and median box area per class from COCO JSON."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_training_metrics",
            "description": (
                "Inspect training_metrics.jsonl to summarize best epoch, early stopping, "
                "validation loss spikes, generalization gap, and per-class IoU disparity."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


def _extract_local_tool_calls(generated_text: str) -> List[Dict[str, Any]]:
    """Parse <tool_call>{...}</tool_call> blocks produced by Qwen2.5 chat template."""
    calls: List[Dict[str, Any]] = []
    pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
    for match in pattern.finditer(generated_text):
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload, dict) and "name" in payload:
                calls.append(
                    {
                        "name": str(payload["name"]),
                        "arguments": payload.get("arguments") or {},
                    }
                )
        except json.JSONDecodeError:
            continue
    return calls


class AgenticDataAuditor:
    """RAG + Tool-Calling Auditor supporting Local HF, Gemini, and OpenAI backends."""

    def __init__(
        self,
        backend: str = "auto",
        local_model_id: str = DEFAULT_LOCAL_LLM_MODEL,
        embedding_model_id: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int = 5,
    ) -> None:
        load_dotenv()
        self.top_k = top_k
        self.backend = self._resolve_backend(backend)
        self.local_model_id = local_model_id

        print(
            f"[Auditor] Building FAISS vector store ({embedding_model_id})...",
            flush=True,
        )
        self.docs = build_auditor_documents()
        self.vector_store = FAISSVectorStore(embedding_model_id)
        self.vector_store.build_index(self.docs)
        print(
            f"[Auditor] Indexed {len(self.docs)} chunks into FAISS "
            f"| Active LLM backend: {self.backend}",
            flush=True,
        )

        self._local_tok: Optional[AutoTokenizer] = None
        self._local_lm: Optional[AutoModelForCausalLM] = None
        if self.backend == "local":
            print(f"[Auditor] Loading local LLM '{local_model_id}'...", flush=True)
            self._local_tok = AutoTokenizer.from_pretrained(local_model_id)
            self._local_lm = AutoModelForCausalLM.from_pretrained(
                local_model_id, dtype=torch.float32
            ).eval()

    @staticmethod
    def _resolve_backend(requested: str) -> str:
        if requested != "auto":
            return requested
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            return "gemini"
        if os.environ.get("OPENAI_API_KEY"):
            return "openai"
        return "local"

    @staticmethod
    def _execute_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        fn = TOOL_REGISTRY.get(name)
        if fn is None:
            return {"error": f"Unknown tool '{name}'"}
        # Filter arguments to accepted parameter names cleanly
        valid_kwargs = {
            k: v
            for k, v in arguments.items()
            if k in fn.__code__.co_varnames[: fn.__code__.co_argcount]
        }
        return fn(**valid_kwargs)

    @staticmethod
    def _format_rag_context(retrieved: Sequence[Tuple[AuditDocument, float]]) -> str:
        lines = []
        for doc, score in retrieved:
            lines.append(f"[{doc.doc_id} | score={score:.4f}] {doc.text}")
        return "\n".join(lines)

    def _run_local_agent(
        self,
        question: str,
        rag_context: str,
        max_turns: int = 3,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        assert self._local_tok is not None and self._local_lm is not None
        system_prompt = (
            "You are an AI Dataset & Training Auditor. Answer concisely and strictly "
            "using the retrieved RAG context and Python tool outputs. Always call a tool "
            "when exact counts, bounding-box area calculations, class imbalance ratios, or "
            "training metrics are requested. Never contradict numeric fields returned by "
            "the tools (for example, suspicious_small_count or imbalance_ratio_max_to_min), "
            "and cite specific chunk IDs, filenames, and exact numbers."
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Retrieved Context:\n{rag_context}\n\nUser Question: {question}"
                ),
            },
        ]
        tool_trace: List[Dict[str, Any]] = []

        for _ in range(max_turns):
            prompt = self._local_tok.apply_chat_template(
                messages,
                tools=OPENAI_TOOL_SCHEMAS,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self._local_tok(prompt, return_tensors="pt")
            with torch.no_grad():
                out = self._local_lm.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=self._local_tok.eos_token_id,
                )
            gen_raw = self._local_tok.decode(
                out[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=False,
            )
            gen_clean = (
                gen_raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            )
            calls = _extract_local_tool_calls(gen_raw)
            if not calls:
                return gen_clean, tool_trace

            messages.append({"role": "assistant", "content": gen_clean})
            for call in calls:
                result = self._execute_tool(call["name"], call["arguments"])
                tool_trace.append(
                    {
                        "tool_name": call["name"],
                        "arguments": call["arguments"],
                        "output": result,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": call["name"],
                        "content": json.dumps(result),
                    }
                )

        # Final synthesis pass if max_turns hit right after tool execution
        prompt = self._local_tok.apply_chat_template(
            messages,
            tools=OPENAI_TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._local_tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = self._local_lm.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self._local_tok.eos_token_id,
            )
        final_text = self._local_tok.decode(
            out[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        return final_text, tool_trace

    def _run_openai_agent(
        self,
        question: str,
        rag_context: str,
        max_turns: int = 4,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from openai import OpenAI

        client = OpenAI()
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an AI Dataset & Training Auditor. Ground your answer in "
                    "the retrieved context and invoke Python tools for exact JSON math."
                ),
            },
            {
                "role": "user",
                "content": f"Retrieved Context:\n{rag_context}\n\nQuestion: {question}",
            },
        ]
        tool_trace: List[Dict[str, Any]] = []

        for _ in range(max_turns):
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=OPENAI_TOOL_SCHEMAS,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return msg.content or "", tool_trace

            messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = self._execute_tool(tc.function.name, args)
                tool_trace.append(
                    {"tool_name": tc.function.name, "arguments": args, "output": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
        return "", tool_trace

    def _run_gemini_agent(
        self,
        question: str,
        rag_context: str,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        tool_trace: List[Dict[str, Any]] = []

        def tracked_analyze_bbox_areas(
            min_area_px: float = 5000.0,
            min_rel_pct: float = 1.0,
            max_aspect_ratio: float = 8.0,
        ) -> Dict[str, Any]:
            """Compute bounding-box areas from COCO JSON and detect small/outlier boxes."""
            res = analyze_bbox_areas(
                min_area_px=min_area_px,
                min_rel_pct=min_rel_pct,
                max_aspect_ratio=max_aspect_ratio,
            )
            tool_trace.append(
                {
                    "tool_name": "analyze_bbox_areas",
                    "arguments": {
                        "min_area_px": min_area_px,
                        "min_rel_pct": min_rel_pct,
                        "max_aspect_ratio": max_aspect_ratio,
                    },
                    "output": res,
                }
            )
            return res

        def tracked_analyze_class_distribution() -> Dict[str, Any]:
            """Compute per-category counts, imbalance ratio, and box size stats."""
            res = analyze_class_distribution()
            tool_trace.append(
                {
                    "tool_name": "analyze_class_distribution",
                    "arguments": {},
                    "output": res,
                }
            )
            return res

        def tracked_inspect_training_metrics() -> Dict[str, Any]:
            """Summarize training_metrics.jsonl epoch losses, spikes, and IoU gaps."""
            res = inspect_training_metrics()
            tool_trace.append(
                {
                    "tool_name": "inspect_training_metrics",
                    "arguments": {},
                    "output": res,
                }
            )
            return res

        config = types.GenerateContentConfig(
            system_instruction=(
                "You are an AI Dataset & Training Auditor. Ground answers in the "
                "retrieved RAG context and call the provided Python tools for exact math."
            ),
            tools=[
                tracked_analyze_bbox_areas,
                tracked_analyze_class_distribution,
                tracked_inspect_training_metrics,
            ],
        )
        prompt = f"Retrieved Context:\n{rag_context}\n\nQuestion: {question}"
        resp = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt, config=config
        )
        return resp.text or "", tool_trace

    def query(self, question: str) -> Dict[str, Any]:
        """Run semantic retrieval + tool-calling LLM reasoning for a user query."""
        retrieved = self.vector_store.search(question, top_k=self.top_k)
        rag_context = self._format_rag_context(retrieved)

        if self.backend == "gemini":
            answer, tool_trace = self._run_gemini_agent(question, rag_context)
        elif self.backend == "openai":
            answer, tool_trace = self._run_openai_agent(question, rag_context)
        else:
            answer, tool_trace = self._run_local_agent(question, rag_context)

        return {
            "question": question,
            "backend": self.backend,
            "retrieved_chunks": [
                {"doc_id": doc.doc_id, "score": score, "preview": doc.text[:160]}
                for doc, score in retrieved
            ],
            "tool_calls": tool_trace,
            "answer": answer,
        }


def run_demo(auditor: AgenticDataAuditor) -> List[Dict[str, Any]]:
    """Run three distinct RAG + Tool-Calling audit scenarios and save transcript."""
    scenarios = [
        {
            "title": "Scenario 1: Small Bounding Box & Outlier Audit (Tool Call)",
            "question": (
                "Check if there are suspiciously small bounding boxes below 5000 pixels "
                "or 1.0% relative image area in our dataset, and report which classes "
                "and filenames are affected."
            ),
        },
        {
            "title": "Scenario 2: Class Imbalance Audit (Tool Call)",
            "question": (
                "Analyze the class distribution and imbalance ratio across categories "
                "in our COCO dataset, and identify the majority and minority classes."
            ),
        },
        {
            "title": "Scenario 3: Training Metrics & RAG Grounding (Tool Call + RAG)",
            "question": (
                "Inspect our training metrics log and retrieved epoch records: when did "
                "early stopping trigger, what happened to validation loss at epoch 4, and "
                "which classes had the lowest IoU?"
            ),
        },
    ]

    transcript_lines: List[str] = []
    results: List[Dict[str, Any]] = []

    for item in scenarios:
        header = f"\n{'=' * 78}\n{item['title']}\n{'=' * 78}"
        print(header, flush=True)
        transcript_lines.append(header)

        res = auditor.query(item["question"])
        results.append(res)

        body = [
            f"Query: {res['question']}",
            f"Backend: {res['backend']}",
            "\n[Retrieved RAG Chunks (FAISS Top-K)]:",
        ]
        for ch in res["retrieved_chunks"]:
            body.append(f"  - {ch['doc_id']} (cos={ch['score']}): {ch['preview']}...")

        body.append("\n[Tool Calls Executed]:")
        if res["tool_calls"]:
            for tc in res["tool_calls"]:
                body.append(
                    f"  - Tool: {tc['tool_name']} | Args: {json.dumps(tc['arguments'])}"
                )
                compact_out = json.dumps(tc["output"])
                if len(compact_out) > 600:
                    compact_out = compact_out[:600] + "... (truncated)"
                body.append(f"    Output: {compact_out}")
        else:
            body.append("  (No tool calls emitted)")

        body.append(f"\n[Auditor Response]:\n{res['answer']}")
        block = "\n".join(body)
        print(block, flush=True)
        transcript_lines.append(block)

    out_path = LOGS_DIR / "auditor_demo_output.txt"
    out_path.write_text("\n".join(transcript_lines), encoding="utf-8")
    print(f"\n[Auditor] Saved demo transcript to {out_path}", flush=True)
    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Agentic RAG Data Auditor."""
    parser = argparse.ArgumentParser(
        description="Phase 3: Agentic RAG Data Auditor over COCO JSON & training metrics."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "local", "gemini", "openai"),
        default="auto",
        help="LLM backend to use (defaults to auto-detect API key, else local HF).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single natural-language audit query instead of the full demo.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of FAISS chunks to retrieve per query.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for Phase 3 RAG auditor."""
    seed_everything(DEFAULT_SEED)
    ensure_directories()
    args = parse_args()

    auditor = AgenticDataAuditor(backend=args.backend, top_k=args.top_k)
    if args.query:
        res = auditor.query(args.query)
        print(json.dumps(res, indent=2), flush=True)
    else:
        run_demo(auditor)


if __name__ == "__main__":
    main()
