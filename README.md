# SylFishBD — Reproducible Code for the SylFishBD Fish Dataset

Code pipeline used to build and validate **SylFishBD**, a freshwater fish image dataset from Bangladesh covering 9 species, with manually localized bounding boxes and SAM-derived instance segmentation masks.

<img width="1568" height="420" alt="image" src="https://github.com/user-attachments/assets/a93d9e32-ff40-4de3-a7c5-84e9358ec2cf" />


- **Paper:** Absar, S., Ahmed, I., Khalique, M. I., Shorfuzzaman, M., Rahman, M. M., Haque, A. U., & Kohinoor, M. S. R. (2026). [A Freshwater Fish Dataset for Visual Recognition with Manually Localized ROIs and SAM-Derived Instance Masks](https://www.nature.com/articles/s41597-026-07552-1). *Scientific Data*. https://doi.org/10.1038/s41597-026-07552-1
- **Dataset (Kaggle):** [SylFishBD: A Freshwater Fish Dataset](https://www.kaggle.com/datasets/shakibabsar42/SylFishBD)
- **Code repository:** https://github.com/sabsar42/sylfishbd-dataset-codes

---

## Overview

SylFishBD contains 9,075 high-resolution images of 9 freshwater fish species commonly sold in Bangladeshi fish markets, collected over 7 months under real, uncontrolled market conditions (natural and fluorescent lighting, varied viewpoints, cluttered backgrounds, occlusion by hands and overlapping fish). Each image contains exactly one centered fish instance, with:

- a manually drawn bounding box, and
- a binary instance segmentation mask generated with the Segment Anything Model (SAM), refined and validated against the bounding box.

All images are standardized to 500×500 pixels and organized by species, with accompanying metadata for direct use in classification, detection, and segmentation pipelines.

This repository provides the full processing pipeline used to go from raw images and bounding-box annotations to the validated, publication-ready dataset: mask generation, metadata generation, quality validation, and figure generation.

---

## Species

| Species | Bengali Name | Scientific Name |
|---|---|---|
| Rui | রুই | *Labeo rohita* |
| Tilapia | তেলাপিয়া | *Oreochromis niloticus* |
| Mrigel | মৃগেল | *Cirrhinus cirrhosus* |
| Katla | কাতলা | *Catla catla* |
| Boal | বোয়াল | *Wallago attu* |
| Pabda | পাবদা | *Ompok pabda* |
| Ilish | ইলিশ | *Tenualosa ilisha* |
| Koi | কই | *Anabas testudineus* |
| Kalibaush | কালিবাউস | *Labeo calbasu* |

Per-species image counts and full statistics are in `metadata.csv` and in the paper's data descriptor.

## Dataset Structure

```
dataset/
├── images/                    # Fish photographs, 500x500, organized by species
│   ├── rui/
│   ├── tilapia/
│   └── ...
├── annotations/                # Bounding box annotations (JSON, labelImg format)
│   ├── rui/
│   └── ...
├── masks/                       # Binary segmentation masks (PNG)
│   ├── rui/
│   └── ...
├── metadata.csv                 # Per-image metadata
└── classes.txt                  # Species list
```

- **Images:** JPEG, RGB, 500×500
- **Annotations:** JSON, labelImg-compatible bounding boxes
- **Masks:** PNG, 8-bit grayscale, binary (255 = fish, 0 = background)

---

## Code Structure

| Script | Purpose |
|---|---|
| `test_A.py` | Splits raw images into single-fish vs. multi-fish sets by counting bounding boxes per JSON annotation; keeps only single-fish images for the dataset. |
| `test_B.py` | Reports single- vs. multi-fish counts per species without moving files — used for dataset statistics in the paper. |
| `mask_creation.py` | Runs SAM (ViT-H) on each image using its bounding box as a prompt to generate the segmentation mask. Applies quality checks: mask-to-bbox area ratio ≤ 3.0, mask-to-image area ratio ≤ 0.6, bbox overlap ≥ 0.5, and edge-touching/continuity checks. |
| `generate_metadata.py` | Standardizes filenames (`{species}_{n:03d}.jpg`, `{species}_bb_{n:03d}.json`, `{species}_mask_{n:03d}.png`) and generates `metadata.csv` with image dimensions, file sizes, and paths. |
| `technical_validation.py` | Produces class distribution, image dimension, and file size plots, plus a quality-metrics summary used in the data descriptor's technical validation section. |
| `complete_table_structure.py` | Generates the per-species figure (image + bounding box, mask, overlay) used in the paper. |

### Processing pipeline

```
Raw images + bounding-box annotations
        ↓ test_A.py (filter single-fish images)
        ↓ mask_creation.py (SAM mask generation + QC)
        ↓ generate_metadata.py (rename + metadata.csv)
        ↓ technical_validation.py (statistics + QC plots)
        ↓ complete_table_structure.py (publication figures)
Validated dataset + documentation
```

---

## Mask Generation with SAM

`mask_creation.py` is the core of the pipeline and the hardest part to get right. It uses the original **Segment Anything Model (SAM, ViT-H backbone, Meta AI, 2023)** in box-prompted mode: each manually drawn bounding box is passed to SAM as a prompt, and SAM returns a binary mask for the fish inside that box.

**Why this is harder than a typical SAM use case:**

SAM is a zero-shot, class-agnostic segmenter — it was never trained on fish or on fish-market imagery, and box-prompted segmentation on real market photos is noisier than the clean product shots most SAM demos use:

- **Wet, reflective fish scales** create strong specular highlights that can look like separate objects to SAM, encouraging it to split a single fish into disconnected fragments or to include glare from ice/water as part of the mask.
- **Cluttered, low-contrast backgrounds** (ice, plastic trays, water, scales scattered on the surface, other fish) make the fish–background boundary ambiguous, which is exactly the failure mode SAM struggles with most.
- **Occlusion** by vendor hands and by overlapping fish means the bounding box sometimes contains parts of a second, unlabeled fish or a hand, which SAM can incorrectly fold into the mask.
- **Variable viewpoints and lighting** (top-down, angled, close-up; daylight vs. fluorescent) change the apparent shape and color of the same species from image to image, so no single set of heuristics works for every photo.
- **Loose vs. tight boxes**: because boxes were drawn manually rather than by a detector, box tightness varies slightly across annotators, and SAM's output mask is sensitive to how tightly the prompt box hugs the object.

A raw pass of SAM over the dataset produces a meaningful fraction of masks that are technically "generated" but not usable — fragmented, oversized, or bleeding into the background.

**How it was handled:**

1. **Box-prompted inference.** For each image, the corresponding bounding box (from the labelImg-style JSON) is fed to SAM as a box prompt, and SAM's predicted-IoU ranking is used to pick its best candidate mask (IoU threshold 0.88) rather than taking an arbitrary output.
2. **Automated quality gating**, applied to every generated mask before it's accepted into the dataset:
   - **Mask-to-bbox area ratio ≤ 3.0** — rejects masks that balloon far outside the annotated box (a sign SAM latched onto background clutter).
   - **Mask-to-image area ratio ≤ 0.6** — rejects masks that are implausibly large for a single centered fish.
   - **Minimum bbox overlap ≥ 0.5** — rejects masks that drift away from the annotated region entirely.
   - **Edge-touching check** — flags masks that touch the image border, which usually indicates the mask leaked into the surrounding scene rather than staying on the fish.
   - **Connected-component / continuity check** — rejects fragmented masks (e.g., a fish split into two blobs by a glare highlight), keeping only masks that form a single coherent region.
3. **Fail → review, not fail → discard.** Images that fail any threshold are logged with their failure reason rather than silently dropped, so they can be re-annotated (tighter/looser box) and re-run through SAM, or excluded with a documented reason — this is what makes the 100%-pass validation report in the data descriptor meaningful rather than just "whatever SAM produced."
4. **Compute trade-off.** ViT-H is the largest and slowest SAM backbone (~2.6 GB checkpoint, tens of seconds per image on GPU), but since mask generation here is a one-time, offline dataset-construction step rather than a real-time inference workload, the accuracy gain over ViT-B/ViT-L was worth the extra compute.

In short: SAM supplies the raw segmentation capability, but the quality-gated, box-prompted pipeline above is what turns "a mask SAM produced" into "a mask that's actually reliable enough to publish as ground truth."

---

## Installation

Requirements: Python 3.8+ (tested on 3.10), 16 GB+ RAM recommended, CUDA-capable GPU recommended for `mask_creation.py`.

```bash
git clone https://github.com/sabsar42/sylfishbd-dataset-codes.git
cd sylfishbd-dataset-codes

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt

# SAM ViT-H checkpoint (~2.6 GB), required by mask_creation.py
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

Key dependencies: `torch`, `torchvision`, `segment-anything`, `opencv-python`, `pandas`, `numpy`, `pillow`, `matplotlib`, `seaborn`, `tqdm`.

---

## Usage

1. **Filter single-fish images** (edit paths in the script first):
   ```bash
   python Codes/test_A.py
   ```
2. **Generate masks** with SAM (set `sam_checkpoint`, `source_dir`, `output_dir` in the script):
   ```bash
   python Codes/mask_creation.py
   ```
   Roughly 30–60 s/image on GPU; ~10× slower on CPU.
3. **Generate metadata**:
   ```bash
   python Codes/generate_metadata.py
   ```
4. **Run technical validation**:
   ```bash
   python Codes/technical_validation.py
   ```
5. **Generate publication figures**:
   ```bash
   python Codes/complete_table_structure.py
   ```
6. **Check single/multi-fish statistics** (optional, read-only):
   ```bash
   python Codes/test_B.py
   ```

---

## Annotation and Mask Format

**Bounding box (JSON, labelImg-style):**
```json
{
  "version": "4.5.6",
  "flags": {},
  "shapes": [
    {
      "label": "fish_species",
      "points": [[x1, y1], [x2, y2]],
      "group_id": null,
      "shape_type": "rectangle",
      "flags": {}
    }
  ],
  "imagePath": "path/to/image.jpg",
  "imageHeight": 500,
  "imageWidth": 500
}
```

**Mask (PNG):** 8-bit grayscale, 255 = fish, 0 = background, lossless.

**SAM configuration:** ViT-H backbone, bounding-box prompt, IoU threshold 0.88, CUDA with CPU fallback, single-image inference. See [Mask Generation with SAM](#mask-generation-with-sam) above for the full quality-control process behind these masks.

---

## metadata.csv Schema

| Column | Type | Description |
|---|---|---|
| `image_id` | str | Unique identifier, e.g. `rui_001` |
| `class_name` | str | Species name |
| `width`, `height` | int | Image dimensions in pixels |
| `file_size_kb` | float | File size |
| `image_path` | str | Relative path to image |
| `annotation_path` | str | Relative path to bbox JSON |
| `mask_path` | str | Relative path to mask PNG |
| `validation_status` | str | QC result (`passed`/`failed`) |
| `creation_date` | str | Processing date |

---

## Citation

If you use this dataset or code, please cite the data descriptor:

```bibtex
@article{absar2026sylfishbd,
  title   = {A Freshwater Fish Dataset for Visual Recognition with Manually Localized ROIs and SAM-Derived Instance Masks},
  author  = {Absar, Shakib and Ahmed, Iftekhar and Khalique, Md Istiaque and Shorfuzzaman, Mohammad and Rahman, Md. Mahfuzur and Haque, Asrar U. and Kohinoor, Md. Saidur Rahman},
  journal = {Scientific Data},
  year    = {2026},
  doi     = {10.1038/s41597-026-07552-1},
  url     = {https://doi.org/10.1038/s41597-026-07552-1}
}
```

For the dataset itself:

```bibtex
@misc{sylfishbd_kaggle,
  title     = {SylFishBD: A Freshwater Fish Dataset},
  author    = {Absar, Shakib},
  year      = {2026},
  publisher = {Kaggle},
  url       = {https://www.kaggle.com/datasets/shakibabsar42/SylFishBD}
}
```

---

## License

Code released under the MIT License — see `LICENSE`.

## Contact

Questions, bug reports, and contributions: open an issue or pull request on the [GitHub repository](https://github.com/sabsar42/sylfishbd-dataset-codes).
