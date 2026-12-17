from __future__ import annotations

from datetime import datetime
from typing import Any
import numpy as np


class SummaryService:
    def __init__(self, unit_name: str = "µm", unit_key: str = "um"):
        self.unit_name = unit_name
        self.unit_key = unit_key

    @staticmethod
    def _safe_mean(values: list[float]) -> float | None:
        return round(float(np.mean(values)), 2) if values else None

    def build_summary(
        self,
        image_name: str,
        image_shape_hw: tuple[int, int],
        instances: list[dict],
        measurements: list[dict],
        calibration_um_per_px: float,
        scale_bar_um: float,
        backend_requested: str,
        backend_used: str,
        fallback_reason: str | None,
        accepted_candidates: int,
        rejected_candidates: int,
    ) -> dict[str, Any]:
        h, w = image_shape_hw
        summary = {
            "image_info": {
                "image_name": image_name,
                "resolution": {"width_px": int(w), "height_px": int(h)},
                "timestamp": datetime.now().isoformat(),
            },
            "summary": {
                "total_instances": int(len(instances)),
                "measured_instances": int(len(measurements)),
                "accepted_candidates": int(accepted_candidates),
                "rejected_candidates": int(rejected_candidates),
                f"calibration_{self.unit_key}_per_px": round(float(calibration_um_per_px), 6),
                f"scale_bar_{self.unit_key}": float(scale_bar_um),
                "display_unit": self.unit_name,
                "segmentation_backend_requested": backend_requested,
                "segmentation_backend_used": backend_used,
                "fallback_reason": fallback_reason,
            },
            "class_statistics": {},
            "pipeline_statistics": {},
            "instances": measurements,
        }

        count_per_class: dict[str, int] = {}
        mask_area_px_per_class: dict[str, list[float]] = {}
        mask_area_unit_per_class: dict[str, list[float]] = {}
        length_per_class: dict[str, list[float]] = {}
        width_per_class: dict[str, list[float]] = {}
        area_per_class: dict[str, list[float]] = {}
        ar_per_class: dict[str, list[float]] = {}
        appendage_per_class: dict[str, list[float]] = {}
        pipeline_counts: dict[str, int] = {}

        length_key = f"primary_length_{self.unit_key}"
        width_key = f"primary_width_{self.unit_key}"
        legacy_height_key = f"height_{self.unit_key}"
        legacy_width_key = f"width_{self.unit_key}"
        area_key = f"area_{self.unit_key}2"

        for inst in instances:
            cls = inst.get("class_name", "Fungal spore-like object")
            count_per_class[cls] = count_per_class.get(cls, 0) + 1
            area_px = float(inst.get("mask_area_px", 0))
            if area_px > 0:
                mask_area_px_per_class.setdefault(cls, []).append(area_px)
                mask_area_unit_per_class.setdefault(cls, []).append(area_px * (calibration_um_per_px ** 2))

        for meas in measurements:
            cls = meas.get("class", "Fungal spore-like object")
            pipeline = meas.get("selected_pipeline", "unknown")
            pipeline_counts[pipeline] = pipeline_counts.get(pipeline, 0) + 1
            length_val = meas.get(length_key, meas.get(legacy_height_key))
            width_val = meas.get(width_key, meas.get(legacy_width_key))
            if length_val is not None:
                length_per_class.setdefault(cls, []).append(float(length_val))
            if width_val is not None:
                width_per_class.setdefault(cls, []).append(float(width_val))
            if meas.get(area_key) is not None:
                area_per_class.setdefault(cls, []).append(float(meas[area_key]))
            if meas.get("aspect_ratio") is not None:
                ar_per_class.setdefault(cls, []).append(float(meas["aspect_ratio"]))
            if meas.get("appendage_count") is not None:
                appendage_per_class.setdefault(cls, []).append(float(meas["appendage_count"]))

        summary["pipeline_statistics"] = {k: int(v) for k, v in sorted(pipeline_counts.items())}

        all_classes = sorted(
            set(count_per_class)
            | set(mask_area_px_per_class)
            | set(length_per_class)
            | set(width_per_class)
            | set(area_per_class)
            | set(ar_per_class)
        )
        for cls in all_classes:
            avg_length = self._safe_mean(length_per_class.get(cls, []))
            avg_width = self._safe_mean(width_per_class.get(cls, []))
            avg_area = self._safe_mean(area_per_class.get(cls, []))
            avg_ar = self._safe_mean(ar_per_class.get(cls, []))
            avg_appendages = self._safe_mean(appendage_per_class.get(cls, []))
            summary["class_statistics"][cls] = {
                "count": int(count_per_class.get(cls, 0)),
                "average_mask_area_px": self._safe_mean(mask_area_px_per_class.get(cls, [])),
                f"average_mask_area_{self.unit_key}2": self._safe_mean(mask_area_unit_per_class.get(cls, [])),
                f"average_primary_length_{self.unit_key}": avg_length,
                f"average_length_{self.unit_key}": avg_length,
                f"average_primary_width_{self.unit_key}": avg_width,
                f"average_width_{self.unit_key}": avg_width,
                f"average_area_{self.unit_key}2": avg_area,
                "display_unit": self.unit_name,
                "average_aspect_ratio": avg_ar,
                "average_appendage_count": avg_appendages,
                f"average_height_{self.unit_key}": avg_length,
            }
        return summary
