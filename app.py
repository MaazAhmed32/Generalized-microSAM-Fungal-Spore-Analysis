from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from spore_musam_system.config import (
    ALLOWED_EXTENSIONS,
    APP_SECRET_KEY,
    DEFAULT_PIPELINE_PARAMS,
    OUTPUT_DIR,
    RESULTS_DIR,
    SAMPLE_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
    UI_RANGES,
)
from spore_musam_system.pipeline import GeneralizedSporeAnalysisSystem
from spore_musam_system.utils.io import ensure_dirs

ensure_dirs(RESULTS_DIR, OUTPUT_DIR)

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))
app.secret_key = APP_SECRET_KEY
system = GeneralizedSporeAnalysisSystem(output_dir=OUTPUT_DIR, results_dir=RESULTS_DIR)

chat_history: list[dict] = []
latest_context = ""
latest_summary: dict | None = None
latest_params = deepcopy(DEFAULT_PIPELINE_PARAMS)


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _parse_float(form, key: str, default: float) -> float:
    try:
        return float(form.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _parse_int(form, key: str, default: int) -> int:
    try:
        return int(float(form.get(key, default)))
    except (TypeError, ValueError):
        return int(default)


def _parse_bool(form, key: str, default: bool) -> bool:
    val = form.get(key)
    if val is None:
        return bool(default)
    return str(val).lower() in {"1", "true", "yes", "on"}


def _parse_choice(form, key: str, default: str, choices: list[str]) -> str:
    value = str(form.get(key, default)).strip()
    return value if value in choices else default


def _apply_sensitivity_mapping(params: dict) -> dict:
    """Map a single recall/precision slider to the most important controls."""
    s = max(0.0, min(100.0, float(params.get("sensitivity", DEFAULT_PIPELINE_PARAMS.get("sensitivity", 50))))) / 100.0

    def lerp(lo, hi):
        return lo + (hi - lo) * s

    points = int(round(lerp(32, 64) / 8.0) * 8)
    params["points_per_side"] = max(8, min(64, points))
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


def _extract_params(form) -> dict:
    defaults = DEFAULT_PIPELINE_PARAMS
    params = {
        "backend": _parse_choice(form, "backend", defaults["backend"], UI_RANGES["backend_choices"]),
        "model_type": _parse_choice(form, "model_type", defaults["model_type"], UI_RANGES["model_choices"]),
        "device": _parse_choice(form, "device", defaults["device"], UI_RANGES["device_choices"]),
        "sensitivity": _parse_int(form, "sensitivity", defaults.get("sensitivity", 50)),
        "points_per_side": _parse_int(form, "points_per_side", defaults["points_per_side"]),
        "pred_iou_thresh": _parse_float(form, "pred_iou_thresh", defaults["pred_iou_thresh"]),
        "stability_score_thresh": _parse_float(form, "stability_score_thresh", defaults["stability_score_thresh"]),
        "box_nms_thresh": _parse_float(form, "box_nms_thresh", defaults["box_nms_thresh"]),
        "crop_nms_thresh": _parse_float(form, "crop_nms_thresh", defaults["crop_nms_thresh"]),
        "min_mask_region_area": _parse_int(form, "min_mask_region_area", defaults["min_mask_region_area"]),
        "tile_enabled": _parse_bool(form, "tile_enabled", defaults["tile_enabled"]),
        "tile_h": _parse_int(form, "tile_h", defaults["tile_h"]),
        "tile_w": _parse_int(form, "tile_w", defaults["tile_w"]),
        "halo_h": _parse_int(form, "halo_h", defaults["halo_h"]),
        "halo_w": _parse_int(form, "halo_w", defaults["halo_w"]),
        "scale_bar_um": _parse_float(form, "scale_bar_um", defaults["scale_bar_um"]),
        "min_area_px": _parse_int(form, "min_area_px", defaults["min_area_px"]),
        "max_area_px": _parse_int(form, "max_area_px", defaults["max_area_px"]),
        "min_solidity": _parse_float(form, "min_solidity", defaults["min_solidity"]),
        "min_circularity": _parse_float(form, "min_circularity", defaults["min_circularity"]),
        "min_aspect_ratio": _parse_float(form, "min_aspect_ratio", defaults["min_aspect_ratio"]),
        "max_aspect_ratio": _parse_float(form, "max_aspect_ratio", defaults["max_aspect_ratio"]),
        "remove_border_touching": _parse_bool(form, "remove_border_touching", defaults["remove_border_touching"]),
        "ignore_bottom_right_fraction": _parse_float(form, "ignore_bottom_right_fraction", defaults["ignore_bottom_right_fraction"]),
        "fallback_threshold_method": defaults["fallback_threshold_method"],
        "segmentation_modes_enabled": _parse_bool(form, "segmentation_modes_enabled", defaults["segmentation_modes_enabled"]),
        "segmentation_controller_mode": _parse_choice(form, "segmentation_controller_mode", defaults["segmentation_controller_mode"], UI_RANGES["segmentation_controller_choices"]),
        "segmentation_cluster_split_enabled": _parse_bool(form, "segmentation_cluster_split_enabled", defaults["segmentation_cluster_split_enabled"]),
        "segmentation_low_contrast_refinement_enabled": _parse_bool(form, "segmentation_low_contrast_refinement_enabled", defaults["segmentation_low_contrast_refinement_enabled"]),
        "segmentation_low_contrast_threshold": _parse_float(form, "segmentation_low_contrast_threshold", defaults["segmentation_low_contrast_threshold"]),
        "segmentation_cluster_min_area_px": _parse_int(form, "segmentation_cluster_min_area_px", defaults["segmentation_cluster_min_area_px"]),
        "segmentation_cluster_peak_min_distance_px": _parse_int(form, "segmentation_cluster_peak_min_distance_px", defaults["segmentation_cluster_peak_min_distance_px"]),
        "segmentation_cluster_min_part_area_px": defaults["segmentation_cluster_min_part_area_px"],
        "segmentation_cluster_max_splits": defaults["segmentation_cluster_max_splits"],
        "segmentation_cluster_max_solidity": defaults["segmentation_cluster_max_solidity"],
        "segmentation_cluster_max_circularity": defaults["segmentation_cluster_max_circularity"],
        "segmentation_low_contrast_roi_expansion": defaults["segmentation_low_contrast_roi_expansion"],
        "segmentation_low_contrast_min_margin_px": defaults["segmentation_low_contrast_min_margin_px"],
        "segmentation_low_contrast_max_margin_px": defaults["segmentation_low_contrast_max_margin_px"],
        "segmentation_low_contrast_background_kernel_px": defaults["segmentation_low_contrast_background_kernel_px"],
        "segmentation_low_contrast_percentile": defaults["segmentation_low_contrast_percentile"],
        "segmentation_low_contrast_min_response": defaults["segmentation_low_contrast_min_response"],
        "segmentation_low_contrast_touch_radius_px": defaults["segmentation_low_contrast_touch_radius_px"],
        "segmentation_branchpoint_threshold": defaults["segmentation_branchpoint_threshold"],
        "segmentation_branched_endpoint_threshold": defaults["segmentation_branched_endpoint_threshold"],
        "segmentation_compact_aspect_threshold": defaults["segmentation_compact_aspect_threshold"],
        "segmentation_compact_circularity_threshold": defaults["segmentation_compact_circularity_threshold"],
        "segmentation_elongated_aspect_threshold": defaults["segmentation_elongated_aspect_threshold"],
        "appendage_refinement_enabled": _parse_bool(form, "appendage_refinement_enabled", defaults["appendage_refinement_enabled"]),
        "appendage_enhance_from_image": _parse_bool(form, "appendage_enhance_from_image", defaults["appendage_enhance_from_image"]),
        "appendage_max_attach_distance_px": _parse_float(form, "appendage_max_attach_distance_px", defaults["appendage_max_attach_distance_px"]),
        "appendage_min_length_px": _parse_float(form, "appendage_min_length_px", defaults["appendage_min_length_px"]),
        "appendage_max_mean_thickness_px": _parse_float(form, "appendage_max_mean_thickness_px", defaults["appendage_max_mean_thickness_px"]),
        "appendage_line_threshold_percentile": _parse_float(form, "appendage_line_threshold_percentile", defaults["appendage_line_threshold_percentile"]),
        "appendage_local_roi_enabled": _parse_bool(form, "appendage_local_roi_enabled", defaults["appendage_local_roi_enabled"]),
        "appendage_roi_expansion_factor": _parse_float(form, "appendage_roi_expansion_factor", defaults["appendage_roi_expansion_factor"]),
        "appendage_roi_upscale": _parse_float(form, "appendage_roi_upscale", defaults["appendage_roi_upscale"]),
        "appendage_local_line_threshold_percentile": _parse_float(form, "appendage_local_line_threshold_percentile", defaults["appendage_local_line_threshold_percentile"]),
        "appendage_use_vesselness": _parse_bool(form, "appendage_use_vesselness", defaults["appendage_use_vesselness"]),
        "appendage_ambiguity_margin_px": defaults["appendage_ambiguity_margin_px"],
        "appendage_bridge_width_px": defaults["appendage_bridge_width_px"],
        "appendage_min_area_px": defaults["appendage_min_area_px"],
        "appendage_min_aspect_ratio": defaults["appendage_min_aspect_ratio"],
        "appendage_line_seed_percentile": defaults["appendage_line_seed_percentile"],
        "appendage_min_response": defaults["appendage_min_response"],
        "appendage_background_kernel_px": defaults["appendage_background_kernel_px"],
        "appendage_blackhat_kernel_px": defaults["appendage_blackhat_kernel_px"],
        "appendage_min_target_area_ratio": defaults["appendage_min_target_area_ratio"],
        "appendage_roi_min_margin_px": defaults["appendage_roi_min_margin_px"],
        "appendage_roi_max_margin_px": defaults["appendage_roi_max_margin_px"],
        "appendage_local_line_seed_percentile": defaults["appendage_local_line_seed_percentile"],
        "appendage_roi_min_target_area_px": defaults["appendage_roi_min_target_area_px"],
        "appendage_roi_max_targets": defaults["appendage_roi_max_targets"],
        "appendage_roi_max_pixels": defaults["appendage_roi_max_pixels"],
        "appendage_max_local_candidates_per_roi": defaults["appendage_max_local_candidates_per_roi"],
        "appendage_max_local_candidates_total": defaults["appendage_max_local_candidates_total"],
        "appendage_candidate_component_limit": defaults["appendage_candidate_component_limit"],
        "appendage_local_candidate_component_limit": defaults["appendage_local_candidate_component_limit"],
        "appendage_clahe_clip_limit": defaults["appendage_clahe_clip_limit"],
        "appendage_clahe_tile_px": defaults["appendage_clahe_tile_px"],
        "appendage_line_kernel_scales_px": defaults["appendage_line_kernel_scales_px"],
        "appendage_line_dilation_px": defaults["appendage_line_dilation_px"],
    }
    return _apply_sensitivity_mapping(params)


def _render(error: str | None = None):
    return render_template(
        "index.html",
        summary_data=latest_summary,
        context=latest_context,
        chat_history=chat_history,
        error=error,
        params=latest_params,
        ui_ranges=UI_RANGES,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    global chat_history, latest_context, latest_summary, latest_params

    if request.method == "POST":
        is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"
        if is_ajax:
            question = request.form.get("question", "").strip()
            if not question:
                return jsonify({"response": "Please ask a question."})
            answer = system.chat(question)
            chat_history.append({"role": "user", "text": question})
            chat_history.append({"role": "bot", "text": answer})
            return jsonify({"response": answer})

        if "image" not in request.files:
            return _render("No file uploaded.")
        file = request.files["image"]
        filename = file.filename or ""
        if not filename:
            return _render("No file selected.")
        if not allowed_file(filename):
            return _render("Unsupported file type.")

        params = _extract_params(request.form)
        latest_params = params
        system.set_parameters(params)

        suffix = Path(secure_filename(filename)).suffix.lower() or ".png"
        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                file.save(tmp.name)
                temp_path = Path(tmp.name)
            artifacts = system.analyze_image(temp_path)
        except Exception as exc:
            return _render(f"Analysis failed: {exc}")
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

        latest_context = artifacts.context_text
        latest_summary = artifacts.summary
        short_caption = artifacts.llm_report.get("short_caption", "Analysis completed.") if artifacts.llm_report else "Analysis completed."
        chat_history = [{"role": "bot", "text": short_caption}]
        return _render(None)

    return _render(None)


@app.route("/sample/<path:filename>")
def sample_file(filename: str):
    return send_from_directory(SAMPLE_DIR, filename)


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")))
