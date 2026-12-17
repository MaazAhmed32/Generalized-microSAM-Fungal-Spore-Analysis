from __future__ import annotations


def build_context_text(summary: dict, report: dict | None = None) -> str:
    info = summary.get("image_info", {})
    s = summary.get("summary", {})
    lines = [
        f"Image: {info.get('image_name', 'unknown')}",
        f"Total valid spore-like instances: {s.get('total_instances', 0)}",
        f"Calibration: {s.get('calibration_um_per_px')} µm/px using {s.get('scale_bar_um')} µm scale bar",
        f"Segmentation backend: {s.get('segmentation_backend_used', 'unknown')}",
    ]
    if s.get("fallback_reason"):
        lines.append(f"Fallback reason: {s.get('fallback_reason')}")
    pipelines = summary.get("pipeline_statistics", {}) or {}
    if pipelines:
        lines.append("Measurement pipelines: " + ", ".join(f"{k}={v}" for k, v in pipelines.items()))
    stats = summary.get("class_statistics", {})
    for name, vals in stats.items():
        lines.append(
            f"{name}: count={vals.get('count')}, avg length={vals.get('average_primary_length_um')} µm, "
            f"avg width={vals.get('average_primary_width_um')} µm, avg area={vals.get('average_area_um2')} µm², "
            f"avg appendages={vals.get('average_appendage_count')}"
        )
    if report:
        lines.append(f"Report: {report.get('short_caption', '')}")
    return "\n".join(lines)
