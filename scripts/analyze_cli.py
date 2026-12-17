from __future__ import annotations

import argparse
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spore_musam_system.config import DEFAULT_PIPELINE_PARAMS, OUTPUT_DIR, RESULTS_DIR
from spore_musam_system.pipeline import GeneralizedSporeAnalysisSystem


def apply_sensitivity_mapping(params: dict) -> dict:
    s = max(0.0, min(100.0, float(params.get("sensitivity", DEFAULT_PIPELINE_PARAMS.get("sensitivity", 50))))) / 100.0

    def lerp(lo, hi):
        return lo + (hi - lo) * s

    params["points_per_side"] = max(8, min(64, int(round(lerp(32, 64) / 8.0) * 8)))
    params["pred_iou_thresh"] = round(float(lerp(0.90, 0.60)), 2)
    params["stability_score_thresh"] = round(float(lerp(0.95, 0.75)), 2)
    params["min_mask_region_area"] = int(round(lerp(15, 5)))
    params["min_area_px"] = int(round(lerp(25, 5)))
    params["min_solidity"] = round(float(lerp(0.35, 0.15)), 2)
    params["min_circularity"] = round(float(lerp(0.02, 0.0)), 3)
    params["appendage_line_threshold_percentile"] = round(float(lerp(96.0, 84.0)), 1)
    params["appendage_local_line_threshold_percentile"] = round(float(lerp(95.0, 82.0)), 1)
    params["appendage_min_length_px"] = round(float(lerp(24.0, 8.0)), 1)
    params["appendage_max_attach_distance_px"] = round(float(lerp(18.0, 45.0)), 1)
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generalized μSAM/fallback fungal spore analysis from the command line.")
    parser.add_argument("--image", required=True, help="Input microscopy image.")
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR), help="Directory for JSON/CSV/TIFF outputs.")
    parser.add_argument("--results_dir", default=str(RESULTS_DIR), help="Directory for overlay image output.")
    parser.add_argument("--backend", default=DEFAULT_PIPELINE_PARAMS["backend"], choices=["auto", "musam", "fallback"])
    parser.add_argument("--model_type", default=DEFAULT_PIPELINE_PARAMS["model_type"])
    parser.add_argument("--device", default=DEFAULT_PIPELINE_PARAMS["device"], choices=["auto", "cpu", "cuda"])
    parser.add_argument("--scale_bar_um", type=float, default=DEFAULT_PIPELINE_PARAMS["scale_bar_um"])
    parser.add_argument("--sensitivity", type=int, default=DEFAULT_PIPELINE_PARAMS.get("sensitivity", 50), help="0=conservative precision, 100=high-recall detection of faint/small objects.")
    parser.add_argument("--points_per_side", type=int, default=DEFAULT_PIPELINE_PARAMS["points_per_side"])
    parser.add_argument("--pred_iou_thresh", type=float, default=DEFAULT_PIPELINE_PARAMS["pred_iou_thresh"])
    parser.add_argument("--stability_score_thresh", type=float, default=DEFAULT_PIPELINE_PARAMS["stability_score_thresh"])
    parser.add_argument("--min_mask_region_area", type=int, default=DEFAULT_PIPELINE_PARAMS["min_mask_region_area"])
    parser.add_argument("--min_area_px", type=int, default=DEFAULT_PIPELINE_PARAMS["min_area_px"])
    parser.add_argument("--max_area_px", type=int, default=DEFAULT_PIPELINE_PARAMS["max_area_px"])
    parser.add_argument("--min_solidity", type=float, default=DEFAULT_PIPELINE_PARAMS["min_solidity"])
    parser.add_argument("--min_circularity", type=float, default=DEFAULT_PIPELINE_PARAMS["min_circularity"])
    parser.add_argument("--max_aspect_ratio", type=float, default=DEFAULT_PIPELINE_PARAMS["max_aspect_ratio"])
    parser.add_argument("--remove_border_touching", action="store_true", default=DEFAULT_PIPELINE_PARAMS["remove_border_touching"])
    parser.add_argument("--keep_border_touching", action="store_false", dest="remove_border_touching")
    parser.add_argument("--ignore_bottom_right_fraction", type=float, default=DEFAULT_PIPELINE_PARAMS["ignore_bottom_right_fraction"])
    parser.add_argument("--segmentation_modes", action="store_true", default=DEFAULT_PIPELINE_PARAMS["segmentation_modes_enabled"], help="Enable morphology-aware segmentation mode controller.")
    parser.add_argument("--no_segmentation_modes", action="store_false", dest="segmentation_modes")
    parser.add_argument("--segmentation_controller_mode", default=DEFAULT_PIPELINE_PARAMS["segmentation_controller_mode"], choices=["auto", "compact_body", "elongated_body", "thin_filament", "branched_appendage", "cluster_overlap", "low_contrast", "irregular_general"])
    parser.add_argument("--segmentation_cluster_split", action="store_true", default=DEFAULT_PIPELINE_PARAMS["segmentation_cluster_split_enabled"], help="Split likely touching/overlapping object clusters.")
    parser.add_argument("--no_segmentation_cluster_split", action="store_false", dest="segmentation_cluster_split")
    parser.add_argument("--segmentation_low_contrast_refinement", action="store_true", default=DEFAULT_PIPELINE_PARAMS["segmentation_low_contrast_refinement_enabled"], help="Refine low-contrast masks using local raw image evidence.")
    parser.add_argument("--no_segmentation_low_contrast_refinement", action="store_false", dest="segmentation_low_contrast_refinement")
    parser.add_argument("--tile", action="store_true", help="Enable tiled μSAM inference for large images.")
    parser.add_argument("--tile_h", type=int, default=DEFAULT_PIPELINE_PARAMS["tile_h"])
    parser.add_argument("--tile_w", type=int, default=DEFAULT_PIPELINE_PARAMS["tile_w"])
    parser.add_argument("--halo_h", type=int, default=DEFAULT_PIPELINE_PARAMS["halo_h"])
    parser.add_argument("--halo_w", type=int, default=DEFAULT_PIPELINE_PARAMS["halo_w"])
    parser.add_argument("--appendage_refinement", action="store_true", default=DEFAULT_PIPELINE_PARAMS["appendage_refinement_enabled"], help="Enable flagella/appendage preservation and merging.")
    parser.add_argument("--no_appendage_refinement", action="store_false", dest="appendage_refinement")
    parser.add_argument("--appendage_enhance_from_image", action="store_true", default=DEFAULT_PIPELINE_PARAMS["appendage_enhance_from_image"], help="Recover faint line-like flagella from the original image.")
    parser.add_argument("--no_appendage_enhance_from_image", action="store_false", dest="appendage_enhance_from_image")
    parser.add_argument("--appendage_max_attach_distance_px", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_max_attach_distance_px"])
    parser.add_argument("--appendage_min_length_px", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_min_length_px"])
    parser.add_argument("--appendage_max_mean_thickness_px", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_max_mean_thickness_px"])
    parser.add_argument("--appendage_line_threshold_percentile", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_line_threshold_percentile"])
    parser.add_argument("--appendage_local_roi", action="store_true", default=DEFAULT_PIPELINE_PARAMS["appendage_local_roi_enabled"], help="Enable high-resolution local ROI zoom for faint appendage recovery.")
    parser.add_argument("--no_appendage_local_roi", action="store_false", dest="appendage_local_roi")
    parser.add_argument("--appendage_roi_expansion_factor", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_roi_expansion_factor"])
    parser.add_argument("--appendage_roi_upscale", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_roi_upscale"])
    parser.add_argument("--appendage_local_line_threshold_percentile", type=float, default=DEFAULT_PIPELINE_PARAMS["appendage_local_line_threshold_percentile"])
    parser.add_argument("--appendage_use_vesselness", action="store_true", default=DEFAULT_PIPELINE_PARAMS["appendage_use_vesselness"], help="Use Frangi/Meijering vesselness for thin line recovery.")
    parser.add_argument("--no_appendage_use_vesselness", action="store_false", dest="appendage_use_vesselness")
    args = parser.parse_args()

    params = dict(DEFAULT_PIPELINE_PARAMS)
    params.update({
        "backend": args.backend,
        "model_type": args.model_type,
        "device": args.device,
        "scale_bar_um": args.scale_bar_um,
        "sensitivity": args.sensitivity,
        "points_per_side": args.points_per_side,
        "pred_iou_thresh": args.pred_iou_thresh,
        "stability_score_thresh": args.stability_score_thresh,
        "min_mask_region_area": args.min_mask_region_area,
        "min_area_px": args.min_area_px,
        "max_area_px": args.max_area_px,
        "min_solidity": args.min_solidity,
        "min_circularity": args.min_circularity,
        "max_aspect_ratio": args.max_aspect_ratio,
        "remove_border_touching": args.remove_border_touching,
        "ignore_bottom_right_fraction": args.ignore_bottom_right_fraction,
        "segmentation_modes_enabled": args.segmentation_modes,
        "segmentation_controller_mode": args.segmentation_controller_mode,
        "segmentation_cluster_split_enabled": args.segmentation_cluster_split,
        "segmentation_low_contrast_refinement_enabled": args.segmentation_low_contrast_refinement,
        "tile_enabled": args.tile,
        "tile_h": args.tile_h,
        "tile_w": args.tile_w,
        "halo_h": args.halo_h,
        "halo_w": args.halo_w,
        "appendage_refinement_enabled": args.appendage_refinement,
        "appendage_enhance_from_image": args.appendage_enhance_from_image,
        "appendage_max_attach_distance_px": args.appendage_max_attach_distance_px,
        "appendage_min_length_px": args.appendage_min_length_px,
        "appendage_max_mean_thickness_px": args.appendage_max_mean_thickness_px,
        "appendage_line_threshold_percentile": args.appendage_line_threshold_percentile,
        "appendage_local_roi_enabled": args.appendage_local_roi,
        "appendage_roi_expansion_factor": args.appendage_roi_expansion_factor,
        "appendage_roi_upscale": args.appendage_roi_upscale,
        "appendage_local_line_threshold_percentile": args.appendage_local_line_threshold_percentile,
        "appendage_use_vesselness": args.appendage_use_vesselness,
    })

    params = apply_sensitivity_mapping(params)
    system = GeneralizedSporeAnalysisSystem(output_dir=Path(args.output_dir), results_dir=Path(args.results_dir))
    system.set_parameters(params)
    artifacts = system.analyze_image(Path(args.image))
    print("Analysis completed.")
    print(f"Overlay: {artifacts.overlay_path}")
    print(f"Summary: {artifacts.summary_path}")
    print(f"Measurements CSV: {artifacts.measurements_csv_path}")
    print(f"Backend used: {artifacts.summary['summary'].get('segmentation_backend_used')}")
    print(f"Instances: {artifacts.summary['summary'].get('total_instances')}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
