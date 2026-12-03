# Automated Curation, Vision Training & LLM Data Auditing Pipeline

An end-to-end AI/ML engineering pipeline covering automated high-resolution web data curation with Playwright, zero-shot foundation-model annotation in strict COCO JSON format, mathematically consistent OpenCV affine geometry, from-scratch PyTorch CNN training with TensorBoard tracking, and an agentic FAISS RAG + tool-calling auditor.

---

## System Architecture

```mermaid
flowchart LR
    A["Phase 1A: Playwright Scraper<br/>(Wikimedia MediaSearch)"] --> B["Phase 1B: Grounding DINO<br/>(+ optional SlimSAM)<br/>data/annotations.json"]
    B --> C["Phase 1C & 2A: OpenCV Geometry<br/>& COCOCustomDataset<br/>(dataset.py)"]
    C --> D["Phase 2B: PCBResidualUNet<br/>Manual Loop + TensorBoard<br/>(train.py)"]
    B --> E["Phase 3: FAISS + MiniLM<br/>RAG & Tool-Calling Auditor<br/>(llm_auditor.py)"]
    D -->|"logs/training_metrics.jsonl"| E
```

### Deliverables & Repository Layout

| File | Purpose |
| :--- | :--- |
| [config.py](config.py) | Centralized paths, `DEFAULT_SEED = 42`, `seed_everything()`, `get_device()`, and `TASK_CONFIG` |
| [collect_and_annotate.py](collect_and_annotate.py) | Playwright scraper, Grounding DINO (+ optional SlimSAM) zero-shot annotator, and COCO schema validator |
| [dataset.py](dataset.py) | OpenCV letterbox/affine/normalization pipeline and custom `COCOCustomDataset` / `DataLoader` |
| [train.py](train.py) | Custom `PCBResidualUNet`, `CombinedDiceFocalLoss`, manual training loop, `CosineAnnealingLR`, `EarlyStopping`, TensorBoard & JSONL logging |
| [llm_auditor.py](llm_auditor.py) | FAISS + `all-MiniLM-L6-v2` RAG index and LLM tool-calling auditor (local HF `Qwen2.5-0.5B-Instruct`, Gemini, or OpenAI) |
| [requirements.txt](requirements.txt) | Strictly pinned dependency versions (`==`) |
| [README.md](README.md) | Setup guide, mathematical/architectural justifications, and logged end-to-end outputs |

---

## Setup & Installation

### 1. Environment (Python 3.11)
```powershell
uv venv --python 3.11 --seed .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Pinned Dependencies & Playwright Chromium
```powershell
pip install -r requirements.txt
playwright install chromium
```
> **Note (CPU-only PyTorch):** On CPU-only hosts, you may optionally pass `--extra-index-url https://download.pytorch.org/whl/cpu` when installing `torch==2.6.0` and `torchvision==0.21.0`.

### 3. Optional Cloud LLM Credentials
Copy `.env.example` to `.env` if you want `llm_auditor.py` to use Gemini (`GEMINI_API_KEY`) or OpenAI (`OPENAI_API_KEY`). Without API keys, `llm_auditor.py` automatically runs locally using `Qwen/Qwen2.5-0.5B-Instruct` and `sentence-transformers/all-MiniLM-L6-v2`.

---

## Running the Pipeline

```powershell
# Phase 1: Scrape >=150 high-res images & auto-annotate to COCO JSON
python collect_and_annotate.py --target-count 180
# Optional pixel masks via SlimSAM:
# python collect_and_annotate.py --annotate-only --with-sam

# Phase 1C/2A: Verify affine geometry math & DataLoader overlays
python dataset.py

# Phase 2B: Train custom PCBResidualUNet & launch TensorBoard
python train.py --epochs 8 --batch-size 8 --base-channels 16
tensorboard --logdir runs

# Phase 3: Run Agentic RAG + Tool-Calling Data Auditor demo
python llm_auditor.py
# Or ask a single custom query:
# python llm_auditor.py --query "Are there suspiciously small bounding boxes?"
```

---

## Data Engineering & OpenCV Geometry Notes

In `dataset.py` (`OpenCVTransformPipeline`), images, discrete class masks, and bounding boxes undergo identical geometric transformations:

1. **Aspect-Ratio-Preserving Letterbox (`compute_letterbox_params`):**
   - Computes uniform scale $s = \min(W_{\text{out}} / W_{\text{in}}, H_{\text{out}} / H_{\text{in}})$ and padding offsets $(p_x, p_y)$ to map arbitrary high-resolution images onto $256 \times 256$ canvases (image pad `(114, 114, 114)`, mask pad `0`).
   - Scales every bounding box coordinate via $x' = s \cdot x + p_x$, $y' = s \cdot y + p_y$.
2. **Unified $2 \times 3$ Affine Augmentation Matrix (`build_affine_matrix`):**
   - Composes horizontal flip around pixel center $x' = (W - 1) - x$ (matching `cv2.flip`), rotation ($\pm 15^\circ$), anisotropic scale ($0.85\text{–}1.15$), shear ($\pm 5^\circ$), and translation ($\pm 8\%$) around $((W - 1)/2, (H - 1)/2)$ into a single matrix $M \in \mathbb{R}^{2 \times 3}$.
   - **Image:** `cv2.warpAffine(..., flags=cv2.INTER_LINEAR)`.
   - **Segmentation Mask:** `cv2.warpAffine(..., flags=cv2.INTER_NEAREST, borderValue=0)` — nearest-neighbor interpolation is mandatory so discrete integer class IDs never blend into invalid intermediate values.
   - **Bounding Boxes (`transform_boxes_affine`):** Projects all four box corners $(x_1, y_1), (x_2, y_1), (x_2, y_2), (x_1, y_2)$ in homogeneous coordinates $\mathbf{Q} = M \mathbf{P}$, computes the tight axis-aligned envelope $[\min Q_x, \min Q_y, \max Q_x, \max Q_y]$, clips to $[0, W_{\text{out}}] \times [0, H_{\text{out}}]$, and prunes degenerate boxes ($w < 2$, $h < 2$, area $< 16\text{ px}^2$, or visibility ratio $< 0.15$).

---

## Custom CNN Architecture Justification (`PCBResidualUNet`)

No pre-trained ResNet or off-the-shelf backbones are used. `PCBResidualUNet` (`576,261` trainable parameters at `base_channels=16`) is designed specifically for small-sample ($\approx 150\text{–}180$ image) multi-scale PCB segmentation:

1. **Depth (4 Encoder Stages + Dilated Bridge + 3 Decoder Stages):**
   - Downsampling $3$ times via strided `ResidualConvBlock`s (`16 -> 32 -> 64 -> 128` channels) reduces spatial resolution to $1/8$ ($32 \times 32$ for $256 \times 256$ inputs), keeping capacity compact (`576,261` params) to curb overfitting while retaining sufficient spatial granularity for small components (`capacitor`, `connector`, `microchip`).
2. **Kernel Sizes ($3 \times 3$, $1 \times 1$, and Dilated $3 \times 3$):**
   - Stacked $3 \times 3$ convolutions in `ResidualConvBlock` build expressive local receptive fields with fewer parameters than $5 \times 5$ or $7 \times 7$ kernels.
   - $1 \times 1$ convolutions handle channel projections in residual shortcuts and decoder feature fusion.
   - `DilatedContextBridge` combines $1 \times 1$, $3 \times 3$ (`dilation=2`), $3 \times 3$ (`dilation=4`), and global average pooling at the $1/8$ bottleneck to capture both small discrete components and whole-board context simultaneously.
3. **Dual Skip Connections:**
   - **Intra-block residual skips:** Preserve gradient magnitude through `SiLU` + `BatchNorm2d` blocks during from-scratch optimization.
   - **Encoder-decoder U-Net skips (`DecoderStage`):** Concatenate high-resolution encoder features back into upsampled decoder maps so fine component boundaries survive downsampling.
4. **Custom Loss & Optimization (`CombinedDiceFocalLoss`):**
   - Combines bounded inverse-square-root class-weighted Focal Cross-Entropy ($\gamma = 1.5$) with Multi-Class Soft Dice Loss ($0.5 \cdot \mathcal{L}_{\text{focal}} + 0.5 \cdot \mathcal{L}_{\text{dice}}$), optimized manually with `AdamW`, gradient norm clipping (`max_norm=2.0`), `CosineAnnealingLR`, and `EarlyStopping(patience=4)`.

---

## End-to-End Demo Run (Logged Outputs)

### Phase 1: Scraping & Zero-Shot COCO Annotation (`collect_and_annotate.py`)
```text
[Scrape] Query 'printed circuit board macro': +54 unique candidates (total=54)
...
[Scrape] Query 'arduino circuit board': +38 unique candidates (total=369)
[Scrape] Done. Total valid high-res images in D:\AugleAi Assessment solution\data\raw: 180
# Resolution check: min shorter side = 539 px, width = 655-1280 px, height = 539-4097 px, median = 1280x950

[Annotate] 180/180 images | annotated=177 | anns=472 | elapsed=715.6s | eta=0.0s
[Annotate] Saved COCO JSON to D:\AugleAi Assessment solution\data\annotations.json (images=177, annotations=472, skipped_empty=3)
[Validate] COCO JSON valid: {"valid": true, "num_images": 177, "num_annotations": 472, "num_categories": 4, "class_counts": {"circuit_board": 204, "microchip": 74, "capacitor": 42, "connector": 152}}
```

### Phase 1C/2A: Geometry & DataLoader Verification (`dataset.py`)
```text
[Verify] Analytical affine box/mask geometry checks PASSED.
[Verify] Train samples: 142 | Val samples: 35
[Verify] Batch image shape: (8, 3, 256, 256) dtype=torch.float32 | mask shape: (8, 256, 256) unique_classes=[0, 1, 2, 4]
[Verify] Saved 6 augmented sample overlays to D:\AugleAi Assessment solution\data\debug_visualizations.
```

### Phase 2: Custom CNN Training & Tracking (`train.py`)
```text
[Train] Device=cpu | Params=576,261 | Train=142 | Val=35 | Epochs=8
[Train] Class loss weights: [0.365, 0.371, 1.563, 1.517, 1.185]
[Train] TensorBoard logdir: D:\AugleAi Assessment solution\runs\pcb_unet_20261203_121637
[Epoch 01/08] train_loss=0.9503 | val_loss=0.8975 | val_mIoU=0.2563 | val_acc=0.6611 | lr=0.001000 | time=168.6s [BEST]
[Epoch 02/08] train_loss=0.7801 | val_loss=0.9412 | val_mIoU=0.2597 | val_acc=0.6679 | lr=0.000962 | time=106.8s
[Epoch 03/08] train_loss=0.7353 | val_loss=1.0084 | val_mIoU=0.2704 | val_acc=0.7144 | lr=0.000855 | time=95.8s
[Epoch 04/08] train_loss=0.7014 | val_loss=1.4480 | val_mIoU=0.2386 | val_acc=0.6565 | lr=0.000694 | time=82.6s
[Epoch 05/08] train_loss=0.7057 | val_loss=1.0410 | val_mIoU=0.2762 | val_acc=0.7301 | lr=0.000505 | time=70.1s
[Train] Early stopping triggered at epoch 5 (patience=4). Best val_loss=0.8975
[Train] Complete. Best checkpoint: D:\AugleAi Assessment solution\checkpoints\best_model.pt | Metrics log: D:\AugleAi Assessment solution\logs\training_metrics.jsonl
```

### Phase 3: Agentic RAG Data Auditor (`llm_auditor.py`)
```text
[Auditor] Indexed 188 chunks into FAISS | Active LLM backend: local
[Auditor] Loading local LLM 'Qwen/Qwen2.5-0.5B-Instruct'...

==============================================================================
Scenario 1: Small Bounding Box & Outlier Audit (Tool Call)
==============================================================================
Query: Check if there are suspiciously small bounding boxes below 5000 pixels or 1.0% relative image area in our dataset, and report which classes and filenames are affected.
[Retrieved RAG Chunks (FAISS Top-K)]:
  - category_circuit_board (cos=0.4105)
  - dataset_overview (cos=0.405)
  - category_microchip (cos=0.3713)
  - category_connector (cos=0.3396)
  - category_capacitor (cos=0.3357)
[Tool Calls Executed]:
  - Tool: analyze_bbox_areas | Args: {"min_area_px": 5000.0, "min_rel_pct": 1.0}
    Summary Output: Found 15 suspiciously small bounding boxes (area < 5000 px^2 or relative area < 1.0%) out of 472 total annotations. Affected classes: {'connector': 15}. Sample files: ['img_0010.jpg', 'img_0036.jpg', 'img_0037.jpg', 'img_0046.jpg'].
[Auditor Response]:
We have identified 15 suspiciously small bounding boxes (area < 5000 px^2 or relative area < 1.0%) in our dataset (all in class connector; sample files: img_0010.jpg, img_0036.jpg, img_0037.jpg, img_0046.jpg; smallest area 5291.9 px^2 / 0.484% relative coverage).

==============================================================================
Scenario 2: Class Imbalance Audit (Tool Call)
==============================================================================
Query: Analyze the class distribution and imbalance ratio across categories in our COCO dataset, and identify the majority and minority classes.
[Tool Calls Executed]:
  - Tool: analyze_class_distribution | Args: {}
    Summary Output: Across 472 annotations in 177 images, the max-to-min class imbalance ratio is 4.86x. Majority class: circuit_board (204, 43.22%). Minority class: capacitor (42, 8.9%).
[Auditor Response]:
The majority class is circuit_board (204/472 annotations, 43.22%, present in 175 images / 98.87% coverage), while the minority class is capacitor (42/472 annotations, 8.9%, present in 32 images / 18.08% coverage), giving a 4.86x max-to-min imbalance ratio.

==============================================================================
Scenario 3: Training Metrics & RAG Grounding (Tool Call + RAG)
==============================================================================
Query: Inspect our training metrics log and retrieved epoch records: when did early stopping trigger, what happened to validation loss at epoch 4, and which classes had the lowest IoU?
[Retrieved RAG Chunks (FAISS Top-K)]:
  - training_summary (cos=0.6275), epoch_04 (cos=0.6143), epoch_02 (cos=0.6057), epoch_03 (cos=0.588), epoch_05 (cos=0.5863)
[Tool Calls Executed]:
  - Tool: inspect_training_metrics | Args: {}
    Summary Output: 5 epochs ran. Best val_loss=0.89753 at epoch 1. Validation loss spiked to 1.44798 at epoch 4. Early stopping triggered at epoch 5 (val_mIoU=0.27616, val_acc=0.7301). Lowest IoU classes at epoch 5: capacitor=0.0012, connector=0.0216, microchip=0.0512.
```
