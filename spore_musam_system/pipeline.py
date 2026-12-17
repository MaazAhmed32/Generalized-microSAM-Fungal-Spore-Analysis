from __future__ import annotations

import csv
import json
import shutil
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio.v3 as imageio
import numpy as np

try:
    from tifffile import imwrite as tif_imwrite
except Exception:
    tif_imwrite = None

from .config import (
    CURRENT_STATE_PATH,
    DEBUG_INSTANCES_PATH,
    DEFAULT_PIPELINE_PARAMS,
    FILTERED_INSTANCES_PATH,
    FUNGAL_KNOWLEDGE_PATH,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_REPORT_PATH,
    MEASUREMENTS_CSV_PATH,
    RAW_INSTANCES_PATH,
    SUMMARY_PATH,
    UNIT_KEY,
    UNIT_NAME,
)
from .services.llm import LLMService
from .services.measurement import MeasurementService, compute_calibration
from .services.musam_segmentation import FilterConfig, MicroSAMSegmentationService
from .services.summary import SummaryService
from .utils.formatting import build_context_text
from .utils.io import ensure_dirs, write_json


@dataclass
class PipelineArtifacts:
    overlay_path: Path
    summary_path: Path
    llm_report_path: Path
    measurements_csv_path: Path
    raw_instances_path: Path
    filtered_instances_path: Path
    context_text: str
    summary: dict
    llm_report: dict
    instance_debug: list[dict]


def read_image_rgb(path: Path) -> np.ndarray:
    image = imageio.imread(path)
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.dtype != np.uint8:
        arr = image.astype(np.float32)
        mx = float(arr.max()) if arr.size else 1.0
        mn = float(arr.min()) if arr.size else 0.0
        if mx <= 1.0 and mn >= 0.0:
            arr = arr * 255.0
        else:
            arr = (arr - mn) / max(1e-6, mx - mn) * 255.0
        image = np.clip(arr, 0, 255).astype(np.uint8)
    return image


class GeneralizedSporeAnalysisSystem:
    def __init__(self, output_dir: Path, results_dir: Path):
        self.output_dir = Path(output_dir)
        self.results_dir = Path(results_dir)
        ensure_dirs(self.output_dir, self.results_dir)
        self.segmenter = MicroSAMSegmentationService()
        self.measurer = MeasurementService(unit_name=UNIT_NAME, unit_key=UNIT_KEY, min_area_px=20, draw_bbox=True)
        self.summarizer = SummaryService(unit_name=UNIT_NAME, unit_key=UNIT_KEY)
        self.llm = LLMService(api_key=GROQ_API_KEY, model_name=GROQ_MODEL, fungal_knowledge_path=FUNGAL_KNOWLEDGE_PATH)
        self.current_params = deepcopy(DEFAULT_PIPELINE_PARAMS)
        self.latest_summary: dict | None = None
        self.latest_report: dict | None = None
        self.latest_context_text: str | None = None

    @staticmethod
    def _class_color(class_name: str) -> tuple[int, int, int]:
        if "Elongated" in class_name:
            return (255, 130, 0)
        if "Round" in class_name:
            return (0, 190, 70)
        return (210, 100, 255)

    @staticmethod
    def _filter_cfg_from_params(params: dict) -> FilterConfig:
        return FilterConfig(
            min_area_px=int(params.get("min_area_px", DEFAULT_PIPELINE_PARAMS["min_area_px"])),
            max_area_px=int(params.get("max_area_px", DEFAULT_PIPELINE_PARAMS["max_area_px"])),
            min_aspect_ratio=float(params.get("min_aspect_ratio", DEFAULT_PIPELINE_PARAMS["min_aspect_ratio"])),
            max_aspect_ratio=float(params.get("max_aspect_ratio", DEFAULT_PIPELINE_PARAMS["max_aspect_ratio"])),
            min_solidity=float(params.get("min_solidity", DEFAULT_PIPELINE_PARAMS["min_solidity"])),
            min_circularity=float(params.get("min_circularity", DEFAULT_PIPELINE_PARAMS["min_circularity"])),
            remove_border_touching=bool(params.get("remove_border_touching", DEFAULT_PIPELINE_PARAMS["remove_border_touching"])),
            ignore_bottom_right_fraction=float(params.get("ignore_bottom_right_fraction", DEFAULT_PIPELINE_PARAMS["ignore_bottom_right_fraction"])),
        )

    def set_parameters(self, params: dict) -> None:
        merged = deepcopy(DEFAULT_PIPELINE_PARAMS)
        merged.update({k: v for k, v in params.items() if v is not None})
        self.current_params = merged

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
        ys, xs = np.where(mask > 0)
        if xs.size == 0 or ys.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)

    @staticmethod
    def _save_tif(path: Path, array: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if tif_imwrite is not None:
            tif_imwrite(str(path), array.astype(np.uint32))
        else:
            imageio.imwrite(path.with_suffix(".png"), array.astype(np.uint16))

    @staticmethod
    def _save_measurements_csv(path: Path, measurements: list[dict]) -> None:
        """Save all new morphology measurements without dropping fields.

        The new measurement service returns trigger-specific fields, such as
        selected_pipeline, primary_length, width statistics, and branch_details.
        This writer keeps a stable set of important columns first and appends any
        extra measurement fields automatically. Nested objects are stored as JSON.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        preferred = [
            "instance_id", "class", "morphotype", "selected_pipeline", "structure",
            "primary_length_um", "primary_width_um", "length_um", "width_um", "area_um2",
            "primary_length_px", "primary_width_px", "length_px", "width_px", "area_px",
            "aspect_ratio", "primary_length_method", "width_method",
            "mean_width_um", "median_width_um", "max_width_um", "min_width_um", "std_width_um",
            "mean_width_px", "median_width_px", "max_width_px", "min_width_px", "std_width_px",
            "n_width_samples", "branch_count", "appendage_count",
            "main_body_length_um", "main_body_mean_width_um", "main_body_median_width_um",
            "junction_to_tip_length_um", "junction_gap_px", "distal_extension_px",
            "perimeter_um", "equivalent_diameter_um", "feret_diameter_um",
            "circularity", "solidity", "pca_major_axis_um", "pca_minor_axis_um", "pca_aspect_ratio",
            "ellipse_major_axis_um", "ellipse_minor_axis_um", "ellipse_aspect_ratio",
            "num_endpoints", "num_branchpoints", "decision_reason",
            "centroid_x", "centroid_y", "bbox", "calibration_um_per_px", "branch_details",
        ]
        keys = set()
        normalized_rows = []
        for m in measurements:
            row = dict(m)
            centroid = row.pop("centroid", {}) or {}
            row["centroid_x"] = centroid.get("x")
            row["centroid_y"] = centroid.get("y")
            for k, v in list(row.items()):
                if isinstance(v, (dict, list, tuple)):
                    row[k] = json.dumps(v, ensure_ascii=False)
            keys.update(row.keys())
            normalized_rows.append(row)
        fieldnames = [k for k in preferred if k in keys] + sorted(k for k in keys if k not in preferred)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in normalized_rows:
                writer.writerow(row)

    def analyze_image(self, image_path: Path) -> PipelineArtifacts:
        image_path = Path(image_path)
        image_rgb = read_image_rgb(image_path)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        annotated = image_bgr.copy()
        h, w = image_rgb.shape[:2]
        scale_bar_um = float(self.current_params.get("scale_bar_um", DEFAULT_PIPELINE_PARAMS["scale_bar_um"]))
        calibration_um_per_px = compute_calibration(w, scale_bar_um)
        filter_cfg = self._filter_cfg_from_params(self.current_params)

        seg_artifacts = self.segmenter.segment(image_rgb=image_rgb, params=self.current_params, cfg=filter_cfg)
        accepted_records = [r for r in seg_artifacts.filter_records if r.get("status") == "accepted"]
        accepted_by_id = {int(r["instance_id"]): r for r in accepted_records if "instance_id" in r}

        instances: list[dict[str, Any]] = []
        measurements: list[dict[str, Any]] = []
        instance_debug: list[dict[str, Any]] = []

        roi_debug_dir = self.output_dir / "roi_debug"
        if roi_debug_dir.exists():
            shutil.rmtree(roi_debug_dir)
        roi_debug_dir.mkdir(parents=True, exist_ok=True)

        for new_id in [int(x) for x in np.unique(seg_artifacts.filtered_instances) if int(x) != 0]:
            full_mask = (seg_artifacts.filtered_instances == new_id).astype(np.uint8)
            bbox = self._bbox_from_mask(full_mask)
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            roi_mask = full_mask[y1:y2, x1:x2]
            roi_mask_debug_path = roi_debug_dir / f"instance_{new_id:03d}_roi_mask_sent_to_measurement.png"
            cv2.imwrite(str(roi_mask_debug_path), (roi_mask * 255).astype(np.uint8))
            record = accepted_by_id.get(new_id, {})
            morphotype = record.get("morphotype", "Fungal spore-like object")
            color = self._class_color(morphotype)
            measurement = self.measurer.measure_and_draw(
                full_annotated_image=annotated,
                roi_binary_mask=roi_mask,
                class_name=morphotype,
                instance_id=new_id,
                offset_x=x1,
                offset_y=y1,
                image_width_px=w,
                scale_bar_um=scale_bar_um,
                fill_color=color,
            )
            mask_area = int(full_mask.sum())
            instances.append({
                "instance_id": new_id,
                "class_name": morphotype,
                "bbox": [x1, y1, x2, y2],
                "mask_area_px": mask_area,
            })
            debug_row = {
                "instance_id": new_id,
                "class_name": morphotype,
                "bbox": [x1, y1, x2, y2],
                "mask_area_px": mask_area,
                "roi_mask_area_px_sent_to_measurement": int(roi_mask.sum()),
                "roi_shape_hw_sent_to_measurement": [int(roi_mask.shape[0]), int(roi_mask.shape[1])],
                "segmentation_to_measurement_status": "PASS_CONFIRMED: one filtered instance label is cropped by its own bbox and sent to MeasurementService one-by-one",
                "roi_mask_debug_path": str(roi_mask_debug_path),
                "filter_record": record,
                "measurement": measurement,
            }
            if measurement is not None:
                measurement["morphotype"] = morphotype
                measurements.append(measurement)
            instance_debug.append(debug_row)

        accepted = len([r for r in seg_artifacts.filter_records if r.get("status") == "accepted"])
        rejected = len([r for r in seg_artifacts.filter_records if r.get("status") == "rejected"])
        summary = self.summarizer.build_summary(
            image_name=image_path.name,
            image_shape_hw=(h, w),
            instances=instances,
            measurements=measurements,
            calibration_um_per_px=calibration_um_per_px,
            scale_bar_um=scale_bar_um,
            backend_requested=str(self.current_params.get("backend", "auto")),
            backend_used=seg_artifacts.backend_used,
            fallback_reason=seg_artifacts.fallback_reason,
            accepted_candidates=accepted,
            rejected_candidates=rejected,
        )
        llm_report = self.llm.generate_report(summary)
        context_text = build_context_text(summary, llm_report)

        overlay_path = self.results_dir / "latest_result.jpg"
        cv2.imwrite(str(overlay_path), annotated)
        raw_path = (self.output_dir / RAW_INSTANCES_PATH.name)
        filtered_path = (self.output_dir / FILTERED_INSTANCES_PATH.name)
        self._save_tif(raw_path, seg_artifacts.raw_instances)
        self._save_tif(filtered_path, seg_artifacts.filtered_instances)
        self._save_measurements_csv((self.output_dir / MEASUREMENTS_CSV_PATH.name), measurements)

        debug_payload = {
            "filter_config": filter_cfg.__dict__,
            "segmentation_mode_controller_params": {
                k: v for k, v in self.current_params.items() if k.startswith("segmentation_")
            },
            "segmentation_mode_records": seg_artifacts.mode_records or [],
            "appendage_refinement_params": {
                k: v for k, v in self.current_params.items() if k.startswith("appendage_")
            },
            "appendage_refinement_records": seg_artifacts.appendage_records or [],
            "filter_records": seg_artifacts.filter_records,
            "instances": instance_debug,
        }
        write_json((self.output_dir / CURRENT_STATE_PATH.name), summary)
        write_json((self.output_dir / SUMMARY_PATH.name), summary)
        write_json((self.output_dir / LLM_REPORT_PATH.name), llm_report)
        write_json((self.output_dir / DEBUG_INSTANCES_PATH.name), debug_payload)

        self.latest_summary = summary
        self.latest_report = llm_report
        self.latest_context_text = context_text

        return PipelineArtifacts(
            overlay_path=overlay_path,
            summary_path=(self.output_dir / SUMMARY_PATH.name),
            llm_report_path=(self.output_dir / LLM_REPORT_PATH.name),
            measurements_csv_path=(self.output_dir / MEASUREMENTS_CSV_PATH.name),
            raw_instances_path=raw_path,
            filtered_instances_path=filtered_path,
            context_text=context_text,
            summary=summary,
            llm_report=llm_report,
            instance_debug=instance_debug,
        )

    def chat(self, question: str) -> str:
        if self.latest_summary is None:
            return "Please analyze an image first so I have image-specific context."
        return self.llm.chat(self.latest_summary, self.latest_report, question)
