from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
RESULTS_DIR = STATIC_DIR / "results"
OUTPUT_DIR = BASE_DIR / "outputs"
SAMPLE_DIR = BASE_DIR / "sample_data"

UNIT_NAME = "µm"
UNIT_KEY = "um"

BASE_CALIBRATION = 0.18
BASE_WIDTH = 1920.0
BASE_SCALE_UM = 20.0
DEFAULT_SCALE_BAR_UM = 20.0

DEFAULT_PIPELINE_PARAMS = {
    "backend": "auto",
    "sensitivity": 50,
    "model_type": "vit_b_lm",
    "device": "auto",
    "points_per_side": 48,
    "pred_iou_thresh": 0.75,
    "stability_score_thresh": 0.85,
    "box_nms_thresh": 0.70,
    "crop_nms_thresh": 0.70,
    "min_mask_region_area": 10,
    "tile_enabled": False,
    "tile_h": 1024,
    "tile_w": 1024,
    "halo_h": 128,
    "halo_w": 128,
    "scale_bar_um": DEFAULT_SCALE_BAR_UM,
    "min_area_px": 15,
    "max_area_px": 50000,
    "min_solidity": 0.25,
    "min_circularity": 0.01,
    "min_aspect_ratio": 1.0,
    "max_aspect_ratio": 20.0,
    "remove_border_touching": True,
    "ignore_bottom_right_fraction": 0.0,
    "fallback_threshold_method": "adaptive_dark_and_color",
    "segmentation_modes_enabled": True,
    "segmentation_controller_mode": "auto",
    "segmentation_cluster_split_enabled": True,
    "segmentation_cluster_min_area_px": 90,
    "segmentation_cluster_min_part_area_px": 18,
    "segmentation_cluster_max_splits": 6,
    "segmentation_cluster_peak_min_distance_px": 7,
    "segmentation_cluster_max_solidity": 0.88,
    "segmentation_cluster_max_circularity": 0.32,
    "segmentation_low_contrast_refinement_enabled": True,
    "segmentation_low_contrast_threshold": 10.0,
    "segmentation_low_contrast_roi_expansion": 1.8,
    "segmentation_low_contrast_min_margin_px": 10,
    "segmentation_low_contrast_max_margin_px": 80,
    "segmentation_low_contrast_background_kernel_px": 31,
    "segmentation_low_contrast_percentile": 88.0,
    "segmentation_low_contrast_min_response": 3.0,
    "segmentation_low_contrast_touch_radius_px": 3,
    "segmentation_branchpoint_threshold": 1,
    "segmentation_branched_endpoint_threshold": 3,
    "segmentation_compact_aspect_threshold": 1.8,
    "segmentation_compact_circularity_threshold": 0.45,
    "segmentation_elongated_aspect_threshold": 2.4,
    "appendage_refinement_enabled": True,
    "appendage_enhance_from_image": True,
    "appendage_max_attach_distance_px": 28.0,
    "appendage_ambiguity_margin_px": 5.0,
    "appendage_bridge_width_px": 1,
    "appendage_min_area_px": 4,
    "appendage_min_length_px": 18.0,
    "appendage_max_mean_thickness_px": 7.0,
    "appendage_min_aspect_ratio": 3.5,
    "appendage_line_threshold_percentile": 92.0,
    "appendage_line_seed_percentile": 97.0,
    "appendage_min_response": 3.0,
    "appendage_background_kernel_px": 51,
    "appendage_blackhat_kernel_px": 13,
    "appendage_min_target_area_ratio": 1.2,
    "appendage_local_roi_enabled": True,
    "appendage_roi_expansion_factor": 2.4,
    "appendage_roi_min_margin_px": 24,
    "appendage_roi_max_margin_px": 160,
    "appendage_roi_upscale": 1.25,
    "appendage_local_line_threshold_percentile": 92.0,
    "appendage_local_line_seed_percentile": 97.0,
    "appendage_use_vesselness": False,
    "appendage_roi_min_target_area_px": 40,
    "appendage_roi_max_targets": 5,
    "appendage_roi_max_pixels": 50000,
    "appendage_max_local_candidates_per_roi": 2,
    "appendage_max_local_candidates_total": 20,
    "appendage_candidate_component_limit": 200,
    "appendage_local_candidate_component_limit": 10,
    "appendage_clahe_clip_limit": 2.0,
    "appendage_clahe_tile_px": 8,
    "appendage_line_kernel_scales_px": "5,9,13,17",
    "appendage_line_dilation_px": 0,
}

UI_RANGES = {
    "backend_choices": ["auto", "musam", "fallback"],
    "model_choices": ["vit_b_lm", "vit_b", "vit_l_lm", "vit_h_lm"],
    "device_choices": ["auto", "cpu", "cuda"],
    "sensitivity": {"min": 0, "max": 100, "step": 1},
    "segmentation_controller_choices": ["auto", "compact_body", "elongated_body", "thin_filament", "branched_appendage", "cluster_overlap", "low_contrast", "irregular_general"],
    "points_per_side": {"min": 8, "max": 64, "step": 8},
    "pred_iou_thresh": {"min": 0.50, "max": 0.98, "step": 0.01},
    "stability_score_thresh": {"min": 0.50, "max": 0.98, "step": 0.01},
    "min_mask_region_area": {"min": 0, "max": 500, "step": 5},
    "min_area_px": {"min": 0, "max": 2000, "step": 5},
    "max_area_px": {"min": 100, "max": 250000, "step": 100},
    "min_solidity": {"min": 0.0, "max": 1.0, "step": 0.01},
    "min_circularity": {"min": 0.0, "max": 1.0, "step": 0.01},
    "max_aspect_ratio": {"min": 1.0, "max": 50.0, "step": 0.5},
    "ignore_bottom_right_fraction": {"min": 0.0, "max": 0.40, "step": 0.01},
    "segmentation_low_contrast_threshold": {"min": 2.0, "max": 40.0, "step": 1.0},
    "segmentation_cluster_min_area_px": {"min": 20, "max": 1000, "step": 10},
    "segmentation_cluster_peak_min_distance_px": {"min": 3, "max": 30, "step": 1},
    "appendage_max_attach_distance_px": {"min": 4.0, "max": 80.0, "step": 1.0},
    "appendage_min_length_px": {"min": 5.0, "max": 120.0, "step": 1.0},
    "appendage_max_mean_thickness_px": {"min": 2.0, "max": 20.0, "step": 0.5},
    "appendage_line_threshold_percentile": {"min": 80.0, "max": 99.0, "step": 0.5},
    "appendage_roi_expansion_factor": {"min": 1.2, "max": 5.0, "step": 0.1},
    "appendage_roi_upscale": {"min": 1.0, "max": 4.0, "step": 0.5},
    "appendage_local_line_threshold_percentile": {"min": 70.0, "max": 98.0, "step": 0.5},
    "scale_bar_um": {"choices": [10, 20, 40], "default": DEFAULT_SCALE_BAR_UM},
}

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

CURRENT_STATE_PATH = OUTPUT_DIR / "current_state.json"
LLM_REPORT_PATH = OUTPUT_DIR / "llm_report.json"
DEBUG_INSTANCES_PATH = OUTPUT_DIR / "debug_instances.json"
SUMMARY_PATH = OUTPUT_DIR / "analysis_summary.json"
MEASUREMENTS_CSV_PATH = OUTPUT_DIR / "measurements.csv"
RAW_INSTANCES_PATH = OUTPUT_DIR / "instances_raw.tif"
FILTERED_INSTANCES_PATH = OUTPUT_DIR / "instances_filtered.tif"
FUNGAL_KNOWLEDGE_PATH = BASE_DIR / "fungal_knowledge.json"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
APP_SECRET_KEY = os.getenv("APP_SECRET_KEY", "spore-musam-secret")
