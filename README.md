# Generalized μSAM-Based Fungal Spore Analysis System

A class-agnostic pipeline for finding, segmenting and measuring fungal spore-like objects in microscopy images. It replaces a fixed-species detector with μSAM instance segmentation (or a classical fallback), a morphology-aware segmentation controller, appendage recovery, and shape-triggered morphometry. It ships as a Flask web app and a command-line tool.

Species identification is deliberately separate from segmentation. Outputs are morphology groups, not confirmed taxa, and should be validated by an expert before any taxonomic conclusion.

## Pipeline

```text
Microscopy image
  -> μSAM automatic instance segmentation (or classical fallback)
  -> candidate filtering (area, aspect ratio, solidity, circularity, border flag)
  -> segmentation mode controller (per-candidate, geometry driven)
  -> appendage / flagella recovery and attachment to the nearest larger body
  -> shape-triggered measurement (compact, elongated or branched)
  -> overlay, CSV, JSON, LLM or rule-based report
```

### Segmentation modes

Each candidate mask is routed by geometry, topology, local contrast and crowding before measurement. The mode is auto-selected, or can be forced.

| Mode | Used for |
|---|---|
| `compact_body` | Round or oval filled objects |
| `elongated_body` | Long unbranched bodies |
| `thin_filament` | Independent thin or flagella-like objects |
| `branched_appendage` | Masks with branch points or three or more endpoints |
| `cluster_overlap` | Touching objects, split by distance-transform watershed when safe |
| `low_contrast` | Weak foreground/background separation, recovered from local image evidence |
| `irregular_general` | Everything else, with topology-preserving cleanup only |

### Measurement routes

| Route | Method |
|---|---|
| Compact / oval | Ellipse fit on the separated body mask (flagella do not influence the body) |
| Elongated | Extended centerline length with a distance-transform width profile |
| Branched | Junction-to-endpoint paths: main body plus appendage branches |

Border-touching objects are kept and flagged (`touches_border`, `border_policy: kept_and_flagged`) instead of being discarded.

## Repository structure

```text
.
├── app.py                          Flask web application
├── scripts/analyze_cli.py          Command-line runner
├── spore_musam_system/
│   ├── config.py                   Default parameters, UI ranges, output paths
│   ├── pipeline.py                 End-to-end orchestration
│   ├── services/
│   │   ├── musam_segmentation.py   μSAM / fallback segmentation, filtering, mode controller, appendage recovery
│   │   ├── measurement.py          Shape-triggered morphometry and overlay drawing
│   │   ├── summary.py              JSON summary construction
│   │   └── llm.py                  Groq report with rule-based fallback
│   └── utils/                      I/O and formatting helpers
├── templates/index.html            Web UI
├── sample_data/example_spore.png   Sample input image
├── optional_clip_zero_shot.py      Optional CLIP crop-label suggestions
├── check_gpu_env.py                Environment and CUDA check
├── fungal_knowledge.json           Context passed to the report generator
├── requirements.txt                Web app and fallback backend
├── requirements_clip.txt           Optional CLIP dependencies
└── environment.yml                 Full conda environment with μSAM
```

## Setup

### Option A: fallback backend only

Runs without μSAM. Useful as a smoke test.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option B: full environment with μSAM

`micro-sam` installs most reliably with conda or mamba. Python 3.10 or 3.11 is recommended.

```bash
conda env create -f environment.yml
conda activate spore-musam-system
python check_gpu_env.py
```

To add μSAM to an existing environment instead:

```bash
pip install -r requirements.txt
conda install -c conda-forge micro_sam -y
```

The first μSAM run downloads the selected model checkpoint.

## Usage

### Web app

```bash
python app.py
```

Open `http://127.0.0.1:5000`. The server binds to localhost by default. Environment variables: `HOST`, `PORT`, `FLASK_DEBUG=1` (development only), `APP_SECRET_KEY`.

### Command line

```bash
python scripts/analyze_cli.py --image sample_data/example_spore.png --backend fallback --scale_bar_um 20
```

μSAM on GPU:

```bash
python scripts/analyze_cli.py --image path/to/image.png --backend musam --device cuda \
  --model_type vit_b_lm --scale_bar_um 20
```

Large images, tiled:

```bash
python scripts/analyze_cli.py --image path/to/large.tif --backend musam \
  --tile --tile_h 1024 --tile_w 1024 --halo_h 128 --halo_w 128
```

Useful options: `--backend {auto,musam,fallback}`, `--model_type {vit_b_lm,vit_b,vit_l_lm,vit_h_lm}`, `--device {auto,cpu,cuda}`, `--sensitivity 0-100`, `--keep_border_touching`, `--segmentation_controller_mode`, `--no_segmentation_cluster_split`, `--no_appendage_refinement`, `--output_dir`, `--results_dir`. Run `python scripts/analyze_cli.py --help` for the full list.

### Sensitivity

`--sensitivity` (web: the sensitivity slider) maps one value from 0 (conservative, high precision) to 100 (high recall for faint and small objects) onto these parameters: `points_per_side`, `pred_iou_thresh`, `stability_score_thresh`, `min_mask_region_area`, `min_area_px`, `min_solidity`, `min_circularity`, and the appendage line, length and attachment-distance settings. The default of 50 reproduces the values in `config.py`.

The mapping is always applied after the individual flags are read, so passing `--points_per_side` or `--pred_iou_thresh` together with the default sensitivity has no effect. Change `--sensitivity` instead, or edit `DEFAULT_PIPELINE_PARAMS` and remove the mapping call.

### Optional CLIP labels

```bash
pip install -r requirements_clip.txt
python optional_clip_zero_shot.py --image sample_data/example_spore.png \
  --instances outputs/instances_filtered.tif --output_json outputs/clip_labels.json
```

CLIP labels are suggestions only and are not verified species identification.

### LLM report

Set `GROQ_API_KEY` (and optionally `GROQ_MODEL`, default `llama-3.1-8b-instant`) to get an LLM-written report and chat in the web app. Without a key, a rule-based report is produced.

## Outputs

| File | Content |
|---|---|
| `static/results/latest_result.jpg` | Annotated overlay |
| `outputs/measurements.csv` | One row per instance: lengths, widths, area, aspect ratio, branch counts, width statistics, branch details |
| `outputs/analysis_summary.json` | Image-level and group-level summary |
| `outputs/current_state.json` | Latest analysis state |
| `outputs/debug_instances.json` | Accepted and rejected candidates, mode records, appendage-refinement records |
| `outputs/llm_report.json` | LLM or fallback report |
| `outputs/instances_raw.tif` | Raw instance map from the segmentation backend |
| `outputs/instances_filtered.tif` | Filtered instance map |
| `outputs/roi_debug/` | The exact binary ROI mask passed to measurement for each instance |

`outputs/` and `static/` are created at runtime and are git-ignored. With `--output_dir`, all files above except the overlay go to that folder; the overlay goes to `--results_dir`.

The CSV keeps the legacy columns `height_um` and `width_um` alongside `primary_length_um` and `primary_width_um`.

## Calibration

Micrometre values use a fixed convention inherited from the earlier system: an image 1920 px wide with a 20 µm scale bar corresponds to 0.18 µm/px, and the value scales linearly with `--scale_bar_um` and inversely with image width. The scale bar is not detected from the image. Choose the bar length (10, 20 or 40 µm in the web UI) that matches your images, and use images captured under the same convention. Otherwise the physical units will be wrong.

## Limitations

- Calibration assumes the convention above; it does not read the scale bar.
- Appendage recovery is conservative and skips ambiguous line components near several spores, so some faint appendages are not recovered.
- The fallback backend is classical image processing and is less robust than μSAM on difficult images.
- Results have not been benchmarked against expert measurements in this repository.
- Morphotype names (elongated, round, oval/irregular) are display labels only; measurement is shape-driven.
- μSAM, CLIP and Groq models are third-party and subject to their own licenses and terms.

## Dependencies

Python 3.10 or later, Flask, NumPy, SciPy, scikit-image, OpenCV, imageio, tifffile, Pillow, groq. Full μSAM runs also need PyTorch and `micro_sam`. See `requirements.txt` and `environment.yml`.
