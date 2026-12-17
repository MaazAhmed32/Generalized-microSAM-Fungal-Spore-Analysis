from __future__ import annotations

import math
import traceback
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import exposure, measure, morphology


@dataclass
class FilterConfig:
    min_area_px: int = 30
    max_area_px: int = 50000
    min_aspect_ratio: float = 1.0
    max_aspect_ratio: float = 20.0
    min_solidity: float = 0.35
    min_circularity: float = 0.02
    remove_border_touching: bool = True
    ignore_bottom_right_fraction: float = 0.0


@dataclass
class SegmentationArtifacts:
    raw_instances: np.ndarray
    filtered_instances: np.ndarray
    filter_records: list[dict[str, Any]]
    backend_used: str
    fallback_reason: str | None = None
    appendage_records: list[dict[str, Any]] | None = None
    mode_records: list[dict[str, Any]] | None = None


def _as_uint8_rgb(image_rgb: np.ndarray) -> np.ndarray:
    if image_rgb.ndim == 2:
        image_rgb = np.stack([image_rgb] * 3, axis=-1)
    if image_rgb.shape[-1] == 4:
        image_rgb = image_rgb[..., :3]
    if image_rgb.dtype == np.uint8:
        return image_rgb
    arr = image_rgb.astype(np.float32)
    mx = float(arr.max()) if arr.size else 1.0
    mn = float(arr.min()) if arr.size else 0.0
    if mx <= 1.0 and mn >= 0.0:
        arr = arr * 255.0
    else:
        arr = (arr - mn) / max(1e-6, mx - mn) * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _masks_to_label_map(masks: Any, shape: tuple[int, int]) -> np.ndarray:
    """Handle several possible micro-sam / SAM output formats robustly."""
    if isinstance(masks, np.ndarray):
        arr = masks
        if arr.ndim == 2:
            return arr.astype(np.uint32)
        if arr.ndim == 3:
            label = np.zeros(shape, dtype=np.uint32)
            for idx, m in enumerate(arr, start=1):
                label[m.astype(bool)] = idx
            return label

    label = np.zeros(shape, dtype=np.uint32)
    if isinstance(masks, list):
        ordered = sorted(masks, key=lambda x: float(x.get("area", 0)) if isinstance(x, dict) else 0, reverse=True)
        for idx, item in enumerate(ordered, start=1):
            if isinstance(item, dict):
                seg = item.get("segmentation") or item.get("mask")
                if seg is None:
                    continue
                mask = np.asarray(seg).astype(bool)
            else:
                mask = np.asarray(item).astype(bool)
            if mask.shape != shape:
                mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            label[mask] = idx
    return label


def _touches_border(region_mask: np.ndarray) -> bool:
    return bool(region_mask[0, :].any() or region_mask[-1, :].any() or region_mask[:, 0].any() or region_mask[:, -1].any())


def _in_bottom_right_region(centroid: tuple[float, float], shape: tuple[int, int], fraction: float) -> bool:
    if fraction <= 0:
        return False
    cy, cx = centroid
    h, w = shape
    return cy > (1.0 - fraction) * h and cx > (1.0 - fraction) * w


def _circularity(area: float, perimeter: float) -> float:
    if perimeter <= 0:
        return 0.0
    return float(4.0 * math.pi * area / (perimeter ** 2))


def _clean_region(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Clean one raw instance without destroying detached thin appendages.

    The earlier version kept only the largest connected component. That was safe
    for compact objects, but it could silently drop flagella/appendage pixels
    before measurement. Here we remove only tiny noise and preserve the remaining
    components belonging to the same raw instance; shape descriptors are still
    computed from the largest component downstream.
    """
    mask = mask.astype(bool)
    keep_min = max(1, min(int(min_area_px), max(4, int(min_area_px) // 5)))
    mask = morphology.remove_small_objects(mask, min_size=keep_min)
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.closing(mask, morphology.disk(1))
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)
    if not props:
        return np.zeros_like(mask, dtype=bool)
    return labeled > 0


def _morphotype_from_features(aspect_ratio: float, circularity: float, solidity: float | None = None) -> str:
    """Fuzzy morphology label used for display only.

    The label is deliberately broad and shape based, not species based.  It is
    separated from measurement routing so that unknown microscopic entities can
    still be measured by their geometry.
    """
    aspect_ratio = float(aspect_ratio) if np.isfinite(aspect_ratio) else 1.0
    circularity = float(circularity) if np.isfinite(circularity) else 0.0
    solidity = 1.0 if solidity is None or not np.isfinite(solidity) else float(solidity)

    if aspect_ratio >= 2.5 and circularity < 0.35:
        return "Elongated spore-like object"
    if aspect_ratio <= 1.4 and circularity >= 0.50:
        return "Round spore-like object"
    if 1.4 < aspect_ratio < 2.5:
        return "Oval/irregular spore-like object"
    if solidity < 0.65 and circularity < 0.40:
        return "Irregular/branched microscopic object"
    return "Fungal spore-like object"


def _odd_kernel_size(value: int, minimum: int = 3) -> int:
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def _cv_morph_bool(mask: np.ndarray, op: int, radius: int) -> np.ndarray:
    radius = int(max(0, radius))
    if radius <= 0:
        return mask.astype(bool)
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(mask.astype(np.uint8), op, kernel)
    return out.astype(bool)


def _cv_remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num <= 1:
        return mask.astype(bool)
    out = np.zeros_like(mask_u8, dtype=np.uint8)
    min_size = max(1, int(min_size))
    for lab in range(1, num):
        if int(stats[lab, cv2.CC_STAT_AREA]) >= min_size:
            out[labels == lab] = 1
    return out.astype(bool)


def _mask_skeleton_length(mask: np.ndarray) -> tuple[float, int, int]:
    """Return weighted skeleton length, endpoint count, and skeleton-pixel count."""
    skel = morphology.skeletonize(mask.astype(bool))
    ys, xs = np.where(skel)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    if not pixels:
        return 0.0, 0, 0
    length = 0.0
    endpoints = 0
    for y, x in pixels:
        deg = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                q = (y + dy, x + dx)
                if q not in pixels:
                    continue
                deg += 1
                if (dy > 0) or (dy == 0 and dx > 0):
                    length += math.sqrt(2) if abs(dy) + abs(dx) == 2 else 1.0
        if deg == 1:
            endpoints += 1
    return float(length), int(endpoints), int(len(pixels))


def _region_feature_dict(mask: np.ndarray) -> dict[str, Any] | None:
    mask = mask.astype(bool)
    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return None
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    mask = mask[y1:y2, x1:x2]
    area = int(mask.sum())
    if area <= 0:
        return None
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)
    if not props:
        return None
    rp = max(props, key=lambda r: r.area)
    major = float(max(rp.axis_major_length, rp.axis_minor_length, 1e-6))
    minor = float(max(1e-6, min(rp.axis_major_length, rp.axis_minor_length)))
    aspect = major / minor
    perimeter = float(measure.perimeter(mask))
    circularity = _circularity(float(area), perimeter)
    skel_len, endpoints, skel_pixels = _mask_skeleton_length(mask)
    mean_thickness = float(area) / max(1.0, skel_len)
    minr, minc, maxr, maxc = rp.bbox
    bbox_h = max(1, int(maxr - minr))
    bbox_w = max(1, int(maxc - minc))
    bbox_fill = float(area) / float(bbox_h * bbox_w)
    return {
        "area": int(area),
        "major_axis": major,
        "minor_axis": minor,
        "aspect_ratio": float(aspect),
        "eccentricity": float(rp.eccentricity),
        "solidity": float(rp.solidity) if not np.isnan(rp.solidity) else 0.0,
        "circularity": float(circularity),
        "skeleton_length": float(skel_len),
        "skeleton_endpoints": int(endpoints),
        "skeleton_pixels": int(skel_pixels),
        "mean_thickness": float(mean_thickness),
        "bbox": [int(minr), int(minc), int(maxr), int(maxc)],
        "bbox_fill": float(bbox_fill),
        "centroid": [float(rp.centroid[0]), float(rp.centroid[1])],
    }


def _is_filament_like(mask: np.ndarray, params: dict) -> tuple[bool, dict[str, Any]]:
    """Classify thin line-like components that should be treated as appendages.

    The rule intentionally combines several cues rather than relying on one
    threshold. This protects true small/elongated spores from being removed while
    still allowing μSAM/fallback line fragments to be attached to a nearby body.
    """
    feats = _region_feature_dict(mask)
    if feats is None:
        return False, {}

    min_area = int(params.get("appendage_min_area_px", 4))
    min_len = float(params.get("appendage_min_length_px", 18.0))
    max_thickness = float(params.get("appendage_max_mean_thickness_px", 7.0))
    min_aspect = float(params.get("appendage_min_aspect_ratio", 3.5))

    if feats["area"] < min_area:
        return False, feats
    if feats["skeleton_length"] < min_len:
        return False, feats
    if feats["mean_thickness"] > max_thickness:
        return False, feats

    elongated = feats["aspect_ratio"] >= min_aspect or feats["eccentricity"] >= 0.92
    sparse_bbox = feats["bbox_fill"] <= 0.45
    skeleton_dominant = feats["skeleton_length"] / max(1.0, math.sqrt(float(feats["area"]))) >= 2.2

    compact_blob = feats["circularity"] >= 0.35 and feats["bbox_fill"] >= 0.55 and feats["aspect_ratio"] < 4.0
    is_line = (elongated and (sparse_bbox or skeleton_dominant)) and not compact_blob
    return bool(is_line), feats


def _distance_to_mask(component_mask: np.ndarray, body_mask: np.ndarray) -> float:
    if not component_mask.any() or not body_mask.any():
        return float("inf")
    if np.logical_and(component_mask, body_mask).any():
        return 0.0
    inv_body = (~body_mask.astype(bool)).astype(np.uint8)
    dist = cv2.distanceTransform(inv_body, cv2.DIST_L2, 5)
    vals = dist[component_mask.astype(bool)]
    return float(vals.min()) if vals.size else float("inf")


def _nearest_instance_id(
    component_mask: np.ndarray,
    label_map: np.ndarray,
    candidate_ids: list[int],
    max_distance_px: float,
    ambiguity_margin_px: float,
) -> tuple[int | None, float, bool]:
    distances: list[tuple[float, int]] = []
    for inst_id in candidate_ids:
        body_mask = label_map == int(inst_id)
        if not body_mask.any():
            continue
        d = _distance_to_mask(component_mask, body_mask)
        distances.append((d, int(inst_id)))
    if not distances:
        return None, float("inf"), False
    distances.sort(key=lambda x: x[0])
    best_d, best_id = distances[0]
    if best_d > max_distance_px:
        return None, best_d, False
    ambiguous = False
    if len(distances) >= 2:
        second_d, _ = distances[1]
        if best_d > 0 and second_d <= max_distance_px and (second_d - best_d) <= ambiguity_margin_px:
            ambiguous = True
    return best_id, float(best_d), ambiguous


def _bridge_to_instance(component_mask: np.ndarray, target_mask: np.ndarray, bridge_width_px: int) -> np.ndarray:
    """Return component + a minimal line bridge to the target body."""
    comp = component_mask.astype(bool).copy()
    if not comp.any() or not target_mask.any():
        return comp
    if np.logical_and(comp, target_mask).any():
        return comp

    comp_yx = np.column_stack(np.where(comp))
    body_yx = np.column_stack(np.where(target_mask.astype(bool)))
    if comp_yx.size == 0 or body_yx.size == 0:
        return comp
    tree = cKDTree(body_yx.astype(float))
    distances, idxs = tree.query(comp_yx.astype(float), k=1)
    best = int(np.argmin(distances))
    cy, cx = comp_yx[best]
    by, bx = body_yx[int(idxs[best])]

    bridge = np.zeros_like(comp, dtype=np.uint8)
    cv2.line(bridge, (int(cx), int(cy)), (int(bx), int(by)), 1, max(1, int(bridge_width_px)), cv2.LINE_AA)
    bridge = bridge.astype(bool)
    if bridge_width_px > 1:
        bridge = morphology.dilation(bridge, morphology.disk(max(1, int(bridge_width_px) // 2)))
    return np.logical_or(comp, bridge)


def _normalize_u8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr.astype(np.uint8)
    mn = float(np.nanmin(arr))
    mx = float(np.nanmax(arr))
    if not np.isfinite(mn) or not np.isfinite(mx) or mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)


def _line_enhancement_response(image_rgb: np.ndarray, params: dict, local_mode: bool = False) -> np.ndarray:
    """Return a class-agnostic curvilinear response map for faint appendages/filaments.

    This is not a species-specific detector. It enhances thin dark or bright ridges
    using illumination correction, CLAHE, multi-scale black-hat/top-hat filters,
    and an optional vesselness term. Local mode is used on enlarged ROIs around
    each object, where thresholds can be lower than in the global field.
    """
    image_rgb = _as_uint8_rgb(image_rgb)
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb.copy()
    gray = gray.astype(np.uint8)

    if min(h, w) >= 32:
        clip = float(params.get("appendage_clahe_clip_limit", 2.0))
        tile = int(params.get("appendage_clahe_tile_px", 8))
        tile = max(4, min(tile, max(4, min(h, w) // 2)))
        gray_eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)
    else:
        gray_eq = gray

    blur = cv2.GaussianBlur(gray_eq, (3, 3), 0)
    max_odd = min(h, w) if min(h, w) % 2 == 1 else min(h, w) - 1
    max_odd = max(3, max_odd)

    bg_default = 31 if local_mode else 51
    bg_kernel = _odd_kernel_size(int(params.get("appendage_background_kernel_px", bg_default)), minimum=9)
    bg_kernel = max(3, min(bg_kernel, max_odd))
    background = cv2.medianBlur(blur, bg_kernel)

    dark_response = cv2.subtract(background, blur)
    bright_response = cv2.subtract(blur, background)

    kernel_values = params.get("appendage_line_kernel_scales_px", None)
    if isinstance(kernel_values, str):
        try:
            kernel_values = [int(v.strip()) for v in kernel_values.split(",") if v.strip()]
        except Exception:
            kernel_values = None
    if not kernel_values:
        base = int(params.get("appendage_blackhat_kernel_px", 13))
        kernel_values = [5, 9, base, 17]
    morph_responses = []
    for kval in kernel_values:
        kval = _odd_kernel_size(int(kval), minimum=3)
        if kval > max_odd:
            continue
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kval, kval))
        morph_responses.append(cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel))
        morph_responses.append(cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, kernel) // 2)

    response_parts = [dark_response, bright_response // 2] + morph_responses

    if bool(params.get("appendage_use_vesselness", True)) and min(h, w) >= 24:
        try:
            from skimage.filters import frangi, meijering

            g = exposure.rescale_intensity(gray_eq.astype(np.float32), out_range=(0.0, 1.0))
            dark_ridges = frangi(g, sigmas=(1, 2, 3), black_ridges=True)
            bright_ridges = frangi(g, sigmas=(1, 2, 3), black_ridges=False)
            neurite_dark = meijering(g, sigmas=(1, 2, 3), black_ridges=True)
            vessel = np.maximum.reduce([dark_ridges, bright_ridges * 0.6, neurite_dark])
            response_parts.append(_normalize_u8(vessel) // 2)
        except Exception:
            pass

    response = np.maximum.reduce(response_parts).astype(np.uint8)
    return response


def _components_from_line_response(
    response: np.ndarray,
    search_area: np.ndarray,
    params: dict,
    *,
    local_mode: bool = False,
) -> list[np.ndarray]:
    search_area = search_area.astype(bool)
    vals = response[search_area & (response > 0)]
    if vals.size < 10:
        return []

    weak_key = "appendage_local_line_threshold_percentile" if local_mode else "appendage_line_threshold_percentile"
    seed_key = "appendage_local_line_seed_percentile" if local_mode else "appendage_line_seed_percentile"
    weak_percentile = float(params.get(weak_key, params.get("appendage_line_threshold_percentile", 92.0)))
    seed_percentile = float(params.get(seed_key, params.get("appendage_line_seed_percentile", 97.0)))
    seed_percentile = max(seed_percentile, weak_percentile + 1.0)
    weak_thr = max(float(params.get("appendage_min_response", 3.0)), float(np.percentile(vals, weak_percentile)))
    seed_thr = max(weak_thr + 1.0, float(np.percentile(vals, min(seed_percentile, 99.8))))

    weak = (response >= weak_thr) & search_area
    strong = (response >= seed_thr) & search_area
    weak = _cv_morph_bool(weak, cv2.MORPH_CLOSE, 1)
    dil = int(params.get("appendage_line_dilation_px", 0))
    if dil > 0:
        weak = _cv_morph_bool(weak, cv2.MORPH_DILATE, dil)
    weak = _cv_remove_small_components(weak.astype(bool), min_size=max(1, int(params.get("appendage_min_area_px", 4))))

    num, labeled, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    candidates: list[np.ndarray] = []
    if num <= 1:
        return candidates
    limit_key = "appendage_local_candidate_component_limit" if local_mode else "appendage_candidate_component_limit"
    component_limit = int(params.get(limit_key, 40 if local_mode else 300))
    labs = [lab for lab in range(1, num) if int(stats[lab, cv2.CC_STAT_AREA]) > 0]
    labs = sorted(labs, key=lambda lab: int(stats[lab, cv2.CC_STAT_AREA]), reverse=True)[:component_limit]
    for lab in labs:
        comp = labeled == lab
        if not np.logical_and(comp, strong).any():
            continue
        candidates.append(comp)
    return candidates


def _extract_faint_line_candidates(image_rgb: np.ndarray, occupied_mask: np.ndarray, params: dict) -> list[np.ndarray]:
    """Extract weak curvilinear dark/bright appendage candidates from the whole field."""
    if not bool(params.get("appendage_enhance_from_image", True)):
        return []
    image_rgb = _as_uint8_rgb(image_rgb)
    h, w = image_rgb.shape[:2]
    if min(h, w) < 15:
        return []
    response = _line_enhancement_response(image_rgb, params, local_mode=False)
    protected = morphology.dilation(occupied_mask.astype(bool), morphology.disk(1))
    search_area = ~protected
    return _components_from_line_response(response, search_area, params, local_mode=False)


def _expanded_bbox_from_mask(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    expansion_factor: float,
    min_margin_px: int,
    max_margin_px: int,
) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask.astype(bool))
    if xs.size == 0 or ys.size == 0:
        return None
    h, w = image_shape
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    margin_x = int(round(max(min_margin_px, (expansion_factor - 1.0) * bw / 2.0)))
    margin_y = int(round(max(min_margin_px, (expansion_factor - 1.0) * bh / 2.0)))
    margin_x = min(int(max_margin_px), margin_x)
    margin_y = min(int(max_margin_px), margin_y)
    return max(0, x1 - margin_x), max(0, y1 - margin_y), min(w, x2 + margin_x), min(h, y2 + margin_y)


def _extract_local_highres_line_candidates(
    image_rgb: np.ndarray,
    label_map: np.ndarray,
    params: dict,
) -> list[dict[str, Any]]:
    """Run segmentation-time zoom around each instance to recover missed thin structures.

    The crop is enlarged around each accepted body, optionally upscaled, enhanced
    locally, thresholded locally, and then mapped back to full-image coordinates.
    Each returned candidate still has to pass nearest-body and ambiguity checks
    before it is merged.
    """
    if not (bool(params.get("appendage_enhance_from_image", True)) and bool(params.get("appendage_local_roi_enabled", True))):
        return []

    image_rgb = _as_uint8_rgb(image_rgb)
    h, w = image_rgb.shape[:2]
    expansion = float(params.get("appendage_roi_expansion_factor", 3.0))
    min_margin = int(params.get("appendage_roi_min_margin_px", 28))
    max_margin = int(params.get("appendage_roi_max_margin_px", 260))
    upscale = float(params.get("appendage_roi_upscale", 2.0))
    upscale = max(1.0, min(4.0, upscale))

    records: list[dict[str, Any]] = []
    min_target_area = int(params.get("appendage_roi_min_target_area_px", 40))
    max_targets = int(params.get("appendage_roi_max_targets", 180))
    active_with_area = []
    for inst_id in [int(x) for x in np.unique(label_map) if int(x) != 0]:
        area = int((label_map == inst_id).sum())
        if area >= min_target_area:
            active_with_area.append((area, inst_id))
    active = [inst_id for _, inst_id in sorted(active_with_area, reverse=True)[:max_targets]]
    if not active:
        return []

    max_proc_pixels = int(params.get("appendage_roi_max_pixels", 450000))
    max_per_roi = int(params.get("appendage_max_local_candidates_per_roi", 8))
    max_total = int(params.get("appendage_max_local_candidates_total", 300))

    for target_id in active:
        if len(records) >= max_total:
            break
        target_mask = label_map == int(target_id)
        bbox = _expanded_bbox_from_mask(target_mask, (h, w), expansion, min_margin, max_margin)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            continue

        crop = image_rgb[y1:y2, x1:x2]
        label_crop = label_map[y1:y2, x1:x2]
        target_crop = label_crop == int(target_id)
        other_crop = (label_crop > 0) & (~target_crop)

        effective_upscale = float(upscale)
        if crop.shape[0] * crop.shape[1] * (effective_upscale ** 2) > max_proc_pixels:
            effective_upscale = max(1.0, math.sqrt(max_proc_pixels / max(1.0, float(crop.shape[0] * crop.shape[1]))))

        if effective_upscale > 1.01:
            new_w = max(1, int(round(crop.shape[1] * effective_upscale)))
            new_h = max(1, int(round(crop.shape[0] * effective_upscale)))
            crop_proc = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            target_proc = cv2.resize(target_crop.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            other_proc = cv2.resize(other_crop.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            crop_proc = crop
            target_proc = target_crop
            other_proc = other_crop

        body_protect = _cv_morph_bool(target_proc, cv2.MORPH_ERODE, max(1, int(round(1 * effective_upscale))))
        other_protect = _cv_morph_bool(other_proc, cv2.MORPH_DILATE, max(2, int(round(2 * effective_upscale))))
        search_area = ~(body_protect | other_protect)

        border = max(1, int(round(1 * effective_upscale)))
        search_area[:border, :] = False
        search_area[-border:, :] = False
        search_area[:, :border] = False
        search_area[:, -border:] = False

        response = _line_enhancement_response(crop_proc, params, local_mode=True)
        local_candidates = _components_from_line_response(response, search_area, params, local_mode=True)
        local_candidates = sorted(local_candidates, key=lambda m: int(np.sum(m)), reverse=True)[:max_per_roi]

        for local_idx, comp_proc in enumerate(local_candidates, start=1):
            if len(records) >= max_total:
                break
            if effective_upscale > 1.01:
                comp_crop = cv2.resize(comp_proc.astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA) >= 0.35
                comp_crop = _cv_morph_bool(comp_crop, cv2.MORPH_CLOSE, 1)
            else:
                comp_crop = comp_proc.astype(bool)

            comp_crop = comp_crop & (~other_crop)
            comp_crop = comp_crop & (~_cv_morph_bool(target_crop, cv2.MORPH_ERODE, 1))
            comp_crop = _cv_remove_small_components(comp_crop.astype(bool), min_size=max(1, int(params.get("appendage_min_area_px", 4))))
            if not comp_crop.any():
                continue

            full = np.zeros((h, w), dtype=bool)
            full[y1:y2, x1:x2] = comp_crop
            records.append({
                "target_hint_id": int(target_id),
                "mask": full,
                "source": "local_highres_line_candidate",
                "source_id": f"{target_id}:{local_idx}",
                "roi_bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "roi_upscale": float(effective_upscale),
            })

    return records


def _renumber_instances_and_records(
    label_map: np.ndarray,
    records: list[dict[str, Any]],
    removed_to_target: dict[int, int],
) -> tuple[np.ndarray, list[dict[str, Any]], dict[int, int]]:
    old_ids = [int(x) for x in np.unique(label_map) if int(x) != 0]
    id_map = {old_id: new_id for new_id, old_id in enumerate(sorted(old_ids), start=1)}
    renumbered = np.zeros_like(label_map, dtype=np.uint32)
    for old_id, new_id in id_map.items():
        renumbered[label_map == old_id] = new_id

    updated: list[dict[str, Any]] = []
    for rec in records:
        rec = dict(rec)
        if rec.get("status") == "accepted" and "instance_id" in rec:
            old_id = int(rec["instance_id"])
            if old_id in id_map:
                rec["previous_instance_id"] = old_id
                rec["instance_id"] = id_map[old_id]
            elif old_id in removed_to_target:
                rec["status"] = "merged_appendage"
                rec["reason"] = "filament_like_instance_attached_to_neighbor"
                rec["merged_into_previous_instance_id"] = int(removed_to_target[old_id])
                rec["merged_into_instance_id"] = id_map.get(int(removed_to_target[old_id]))
            else:
                rec["status"] = "removed_after_appendage_refinement"
                rec["reason"] = "no_pixels_remaining_after_appendage_refinement"
        elif "merged_into_instance_id" in rec and rec.get("merged_into_instance_id") in id_map:
            rec["merged_into_instance_id"] = id_map[int(rec["merged_into_instance_id"])]
        updated.append(rec)
    return renumbered, updated, id_map


def _skeleton_topology_features(mask: np.ndarray) -> dict[str, Any]:
    """Topology descriptors used by the segmentation-mode router."""
    mask = mask.astype(bool)
    if not mask.any():
        return {"skeleton_pixels": 0, "skeleton_length": 0.0, "endpoints": 0, "branchpoints": 0}
    skel = morphology.skeletonize(mask)
    ys, xs = np.where(skel)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    length = 0.0
    endpoints = 0
    branchpoints = 0
    for y, x in pixels:
        deg = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                if (y + dy, x + dx) not in pixels:
                    continue
                deg += 1
                if (dy > 0) or (dy == 0 and dx > 0):
                    length += math.sqrt(2) if abs(dy) + abs(dx) == 2 else 1.0
        if deg == 1:
            endpoints += 1
        elif deg >= 3:
            branchpoints += 1
    return {
        "skeleton_pixels": int(len(pixels)),
        "skeleton_length": float(length),
        "endpoints": int(endpoints),
        "branchpoints": int(branchpoints),
    }


def _local_image_contrast_features(image_rgb: np.ndarray, mask: np.ndarray, margin_px: int = 8) -> dict[str, Any]:
    """Estimate whether a mask sits in a low-contrast microscopy region."""
    image_rgb = _as_uint8_rgb(image_rgb)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb.copy()
    mask = mask.astype(bool)
    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return {"local_contrast": 0.0, "foreground_median": 0.0, "background_median": 0.0}
    h, w = gray.shape[:2]
    x1 = max(0, int(xs.min()) - margin_px)
    x2 = min(w, int(xs.max()) + 1 + margin_px)
    y1 = max(0, int(ys.min()) - margin_px)
    y2 = min(h, int(ys.max()) + 1 + margin_px)
    crop_gray = gray[y1:y2, x1:x2]
    crop_mask = mask[y1:y2, x1:x2]
    if not crop_mask.any():
        return {"local_contrast": 0.0, "foreground_median": 0.0, "background_median": 0.0}
    ring = morphology.dilation(crop_mask, morphology.disk(max(2, margin_px // 2))) & (~crop_mask)
    fg = crop_gray[crop_mask]
    bg = crop_gray[ring] if ring.any() else crop_gray[~crop_mask]
    if fg.size == 0 or bg.size == 0:
        return {"local_contrast": 0.0, "foreground_median": float(np.median(fg)) if fg.size else 0.0, "background_median": 0.0}
    fg_med = float(np.median(fg))
    bg_med = float(np.median(bg))
    mad = float(np.median(np.abs(bg.astype(np.float32) - bg_med))) + 1e-6
    return {
        "local_contrast": float(abs(fg_med - bg_med)),
        "contrast_to_noise": float(abs(fg_med - bg_med) / mad),
        "foreground_median": fg_med,
        "background_median": bg_med,
    }


def _count_distance_peaks(mask: np.ndarray, min_peak_distance_px: int = 7) -> int:
    """Approximate number of body centers inside a mask for cluster detection."""
    mask_u8 = mask.astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return 0
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    mx = float(dist.max())
    if mx <= 1.5:
        return 0
    try:
        peaks = morphology.h_maxima(dist, max(1.0, 0.18 * mx))
    except Exception:
        peaks = dist >= (0.65 * mx)
    peaks = peaks & (dist >= max(1.5, 0.30 * mx))
    peaks = _cv_remove_small_components(peaks, min_size=1)
    num, labels = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)
    centers = []
    for lab in range(1, num):
        yx = np.column_stack(np.where(labels == lab))
        if len(yx) == 0:
            continue
        cy, cx = yx.mean(axis=0)
        if all(math.hypot(cx - ox, cy - oy) >= min_peak_distance_px for oy, ox in centers):
            centers.append((cy, cx))
    return int(len(centers))


def _classify_segmentation_mode(image_rgb: np.ndarray, label_map: np.ndarray, inst_id: int, params: dict) -> tuple[str, dict[str, Any]]:
    """Route one instance to a general morphology-aware segmentation mode."""
    mask = label_map == int(inst_id)
    ys, xs = np.where(mask)
    if xs.size and ys.size:
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        mask_small = mask[y1:y2, x1:x2]
    else:
        mask_small = mask
    feats = _region_feature_dict(mask) or {}
    topo = _skeleton_topology_features(mask_small)
    contrast = _local_image_contrast_features(image_rgb, mask)
    is_filament, filament_feats = _is_filament_like(mask, params)
    if filament_feats:
        feats.update({f"filament_{k}": v for k, v in filament_feats.items() if k not in feats})

    area = int(feats.get("area", int(mask.sum())))
    aspect = float(feats.get("aspect_ratio", 1.0))
    circ = float(feats.get("circularity", 0.0))
    solidity = float(feats.get("solidity", 1.0))
    mean_thickness = float(feats.get("mean_thickness", 999.0))
    skel_len = float(topo.get("skeleton_length", feats.get("skeleton_length", 0.0)))
    branchpoints = int(topo.get("branchpoints", 0))
    endpoints = int(topo.get("endpoints", 0))
    distance_peaks = _count_distance_peaks(mask_small, int(params.get("segmentation_cluster_peak_min_distance_px", 7)))
    low_contrast_thr = float(params.get("segmentation_low_contrast_threshold", 10.0))

    cluster_like = (
        bool(params.get("segmentation_cluster_split_enabled", True))
        and area >= int(params.get("segmentation_cluster_min_area_px", max(80, int(params.get("min_area_px", 30)) * 3)))
        and distance_peaks >= 2
        and (solidity <= float(params.get("segmentation_cluster_max_solidity", 0.88)) or circ <= float(params.get("segmentation_cluster_max_circularity", 0.32)))
    )
    if cluster_like:
        mode = "cluster_overlap"
        reason = "multiple distance-transform centers plus concave/low-circularity mask suggest touching or overlapping objects"
    elif is_filament and mean_thickness <= float(params.get("appendage_max_mean_thickness_px", 7.0)):
        mode = "thin_filament"
        reason = "thin high-aspect skeleton-dominant structure"
    elif branchpoints >= int(params.get("segmentation_branchpoint_threshold", 1)) or endpoints >= int(params.get("segmentation_branched_endpoint_threshold", 3)):
        mode = "branched_appendage"
        reason = "skeleton has branchpoints or three-or-more endpoints"
    elif contrast.get("local_contrast", 0.0) <= low_contrast_thr and bool(params.get("segmentation_low_contrast_refinement_enabled", True)):
        mode = "low_contrast"
        reason = "foreground-background contrast is low; use local adaptive recovery"
    elif aspect <= float(params.get("segmentation_compact_aspect_threshold", 1.8)) and circ >= float(params.get("segmentation_compact_circularity_threshold", 0.45)):
        mode = "compact_body"
        reason = "compact filled object"
    elif aspect >= float(params.get("segmentation_elongated_aspect_threshold", 2.4)) or (skel_len / max(1.0, math.sqrt(max(1, area)))) >= 2.6:
        mode = "elongated_body"
        reason = "elongated or skeleton-length-dominant object"
    else:
        mode = "irregular_general"
        reason = "irregular object without clear compact/filament/cluster signature"

    payload = {
        "mode": mode,
        "reason": reason,
        "area_px": int(area),
        "aspect_ratio": round(float(aspect), 3),
        "circularity": round(float(circ), 3),
        "solidity": round(float(solidity), 3),
        "mean_thickness_px": round(float(mean_thickness), 3),
        "skeleton_length_px": round(float(skel_len), 3),
        "endpoints": int(endpoints),
        "branchpoints": int(branchpoints),
        "distance_peaks": int(distance_peaks),
        "local_contrast": round(float(contrast.get("local_contrast", 0.0)), 3),
        "contrast_to_noise": round(float(contrast.get("contrast_to_noise", 0.0)), 3),
    }
    return mode, payload


def _refine_mask_for_mode(image_rgb: np.ndarray, label_map: np.ndarray, inst_id: int, mode: str, params: dict) -> np.ndarray:
    """Apply conservative, mode-specific binary cleanup to one instance."""
    mask = (label_map == int(inst_id)).astype(bool)
    if not mask.any():
        return mask

    if mode == "compact_body":
        out = ndi.binary_fill_holes(mask)
        out = morphology.closing(out, morphology.disk(1))
        out = _cv_remove_small_components(out, max(1, int(params.get("min_area_px", 30)) // 4))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
        if num > 2:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            out = labels == largest
        return out.astype(bool)

    if mode == "elongated_body":
        out = ndi.binary_fill_holes(mask)
        out = morphology.closing(out, morphology.disk(1))
        return _cv_remove_small_components(out, max(1, int(params.get("min_area_px", 30)) // 5)).astype(bool)

    if mode == "thin_filament":
        return _cv_remove_small_components(mask, max(1, int(params.get("appendage_min_area_px", 4)))).astype(bool)

    if mode == "branched_appendage":
        out = morphology.closing(mask, morphology.disk(1))
        out = _cv_remove_small_components(out, max(1, int(params.get("appendage_min_area_px", 4))))
        return out.astype(bool)

    if mode == "low_contrast":
        return _recover_low_contrast_pixels(image_rgb, label_map, inst_id, params)

    out = ndi.binary_fill_holes(mask)
    out = morphology.closing(out, morphology.disk(1))
    return _cv_remove_small_components(out, max(1, int(params.get("min_area_px", 30)) // 5)).astype(bool)


def _recover_low_contrast_pixels(image_rgb: np.ndarray, label_map: np.ndarray, inst_id: int, params: dict) -> np.ndarray:
    """Expand a low-contrast mask using local raw-image evidence without crossing other instances."""
    image_rgb = _as_uint8_rgb(image_rgb)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb.copy()
    base = (label_map == int(inst_id)).astype(bool)
    h, w = gray.shape[:2]
    bbox = _expanded_bbox_from_mask(
        base,
        (h, w),
        float(params.get("segmentation_low_contrast_roi_expansion", 1.8)),
        int(params.get("segmentation_low_contrast_min_margin_px", 10)),
        int(params.get("segmentation_low_contrast_max_margin_px", 80)),
    )
    if bbox is None:
        return base
    x1, y1, x2, y2 = bbox
    crop = gray[y1:y2, x1:x2]
    crop_base = base[y1:y2, x1:x2]
    crop_others = (label_map[y1:y2, x1:x2] > 0) & (~crop_base)
    if crop.size == 0 or not crop_base.any():
        return base

    blur = cv2.GaussianBlur(crop, (3, 3), 0)
    max_odd = min(crop.shape[:2]) if min(crop.shape[:2]) % 2 == 1 else min(crop.shape[:2]) - 1
    max_odd = max(3, max_odd)
    bg_kernel = min(_odd_kernel_size(int(params.get("segmentation_low_contrast_background_kernel_px", 31)), 9), max_odd)
    bg = cv2.medianBlur(blur, bg_kernel)
    response = cv2.absdiff(blur, bg)
    vals = response[(~crop_others)]
    if vals.size < 10:
        return base
    thr = max(float(params.get("segmentation_low_contrast_min_response", 3.0)), float(np.percentile(vals, float(params.get("segmentation_low_contrast_percentile", 88.0)))))
    cand = (response >= thr) & (~crop_others)
    touch_zone = morphology.dilation(crop_base, morphology.disk(int(params.get("segmentation_low_contrast_touch_radius_px", 3))))
    num, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep = crop_base.copy()
    for cid in range(1, num):
        comp = lab == cid
        if int(stats[cid, cv2.CC_STAT_AREA]) < max(2, int(params.get("appendage_min_area_px", 4))):
            continue
        if np.logical_and(comp, touch_zone).any():
            keep |= comp
    keep = morphology.closing(keep, morphology.disk(1))
    out = base.copy()
    out[y1:y2, x1:x2] = keep & (~crop_others)
    return out.astype(bool)


def _split_cluster_mask(mask: np.ndarray, params: dict) -> list[np.ndarray]:
    """Split a touching-object mask using distance-transform watershed if safe."""
    mask = mask.astype(bool)
    if not mask.any():
        return []
    min_part_area = int(params.get("segmentation_cluster_min_part_area_px", max(15, int(params.get("min_area_px", 30)) // 2)))
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    mx = float(dist.max())
    if mx <= 2.0:
        return [mask]
    try:
        peak_mask = morphology.h_maxima(dist, max(1.0, 0.18 * mx)) & (dist >= max(1.5, 0.30 * mx))
    except Exception:
        peak_mask = dist >= max(1.5, 0.55 * mx)
    num, markers = cv2.connectedComponents(peak_mask.astype(np.uint8), connectivity=8)
    if num <= 2:
        return [mask]
    try:
        from skimage.segmentation import watershed
        labels = watershed(-dist, markers, mask=mask)
    except Exception:
        return [mask]
    parts = []
    for lab_id in range(1, int(labels.max()) + 1):
        part = labels == lab_id
        if int(part.sum()) >= min_part_area:
            parts.append(part.astype(bool))
    if len(parts) <= 1:
        return [mask]
    max_parts = int(params.get("segmentation_cluster_max_splits", 6))
    parts = sorted(parts, key=lambda m: int(m.sum()), reverse=True)[:max_parts]
    return parts


def _morphotype_from_mask(mask: np.ndarray) -> str:
    feats = _region_feature_dict(mask) or {}
    return _morphotype_from_features(float(feats.get("aspect_ratio", 1.0)), float(feats.get("circularity", 0.0)), float(feats.get("solidity", 1.0)))


def _apply_generalized_segmentation_modes(
    image_rgb: np.ndarray,
    filtered_instances: np.ndarray,
    records: list[dict[str, Any]],
    params: dict,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run explicit compact/elongated/filament/branched/cluster/low-contrast modes.

    This controller is class-agnostic. It only uses mask geometry, topology, local
    image contrast, and crowding cues to decide how to refine each candidate.
    """
    if not bool(params.get("segmentation_modes_enabled", True)):
        return filtered_instances.astype(np.uint32), records, []

    forced_mode = str(params.get("segmentation_controller_mode", "auto")).strip()
    valid_modes = {"auto", "compact_body", "elongated_body", "thin_filament", "branched_appendage", "cluster_overlap", "low_contrast", "irregular_general"}
    if forced_mode not in valid_modes:
        forced_mode = "auto"

    old_to_record = {int(r["instance_id"]): r for r in records if r.get("status") == "accepted" and "instance_id" in r}
    rejected = [dict(r) for r in records if r.get("status") != "accepted"]
    out = np.zeros_like(filtered_instances, dtype=np.uint32)
    new_records: list[dict[str, Any]] = rejected
    mode_records: list[dict[str, Any]] = []
    next_id = 1

    for old_id in [int(x) for x in np.unique(filtered_instances) if int(x) != 0]:
        base_record = dict(old_to_record.get(old_id, {"status": "accepted", "instance_id": old_id}))
        auto_mode, mode_info = _classify_segmentation_mode(image_rgb, filtered_instances, old_id, params)
        mode = auto_mode if forced_mode == "auto" else forced_mode
        if forced_mode != "auto":
            mode_info = dict(mode_info)
            mode_info["forced_from_auto_mode"] = auto_mode
            mode_info["mode"] = mode
            mode_info["reason"] = f"User/controller forced segmentation mode '{mode}'. Auto suggestion was '{auto_mode}'."

        refined_mask = _refine_mask_for_mode(image_rgb, filtered_instances, old_id, mode, params)
        if not refined_mask.any():
            removed = dict(base_record)
            removed["status"] = "rejected_after_mode_controller"
            removed["reason"] = "empty_after_mode_refinement"
            removed["segmentation_mode"] = mode
            new_records.append(removed)
            mode_records.append({"previous_instance_id": int(old_id), **mode_info, "action": "removed_empty_after_refinement"})
            continue

        parts = [refined_mask]
        if mode == "cluster_overlap" and bool(params.get("segmentation_cluster_split_enabled", True)):
            parts = _split_cluster_mask(refined_mask, params)

        accepted_part_count = 0
        for part_idx, part in enumerate(parts, start=1):
            if int(part.sum()) < max(1, int(params.get("segmentation_cluster_min_part_area_px", max(5, int(params.get("min_area_px", 30)) // 3)))):
                continue
            writable = (out == 0)
            part = part & writable
            if not part.any():
                continue
            out[part] = next_id
            rec = dict(base_record)
            rec["previous_instance_id"] = int(old_id)
            rec["instance_id"] = int(next_id)
            rec["status"] = "accepted"
            rec["segmentation_mode"] = mode
            rec["segmentation_mode_reason"] = mode_info.get("reason")
            rec["mode_controller_features"] = {k: v for k, v in mode_info.items() if k not in {"mode", "reason"}}
            if len(parts) > 1:
                rec["cluster_split_part"] = int(part_idx)
                rec["cluster_split_total_parts"] = int(len(parts))
            rec["area_px"] = int(part.sum())
            rec["morphotype"] = _morphotype_from_mask(part)
            new_records.append(rec)
            mode_records.append({
                "previous_instance_id": int(old_id),
                "instance_id": int(next_id),
                **mode_info,
                "applied_mode": mode,
                "output_area_px": int(part.sum()),
                "cluster_split_part": int(part_idx) if len(parts) > 1 else None,
                "cluster_split_total_parts": int(len(parts)) if len(parts) > 1 else None,
                "action": "accepted_after_mode_controller",
            })
            next_id += 1
            accepted_part_count += 1
        if accepted_part_count == 0:
            removed = dict(base_record)
            removed["status"] = "rejected_after_mode_controller"
            removed["reason"] = "all_parts_too_small_or_overlapped"
            removed["segmentation_mode"] = mode
            new_records.append(removed)
            mode_records.append({"previous_instance_id": int(old_id), **mode_info, "action": "removed_no_valid_part"})

    return out.astype(np.uint32), new_records, mode_records

def _refine_instances_with_appendages(
    image_rgb: np.ndarray,
    raw_instances: np.ndarray,
    filtered_instances: np.ndarray,
    records: list[dict[str, Any]],
    params: dict,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge thin flagella/appendage masks into the nearest spore body.

    Handles three sources:
      1) accepted filtered instances that are actually thin appendages,
      2) rejected/raw μSAM components that are line-like,
      3) faint image-derived line candidates missed by segmentation.

    The function is conservative near multiple bodies and skips ambiguous lines.
    """
    if not bool(params.get("appendage_refinement_enabled", True)):
        return filtered_instances.astype(np.uint32), records, []

    refined = filtered_instances.astype(np.uint32).copy()
    appendage_records: list[dict[str, Any]] = []
    removed_to_target: dict[int, int] = {}
    target_updates: dict[int, dict[str, Any]] = {}

    max_dist = float(params.get("appendage_max_attach_distance_px", 28.0))
    ambiguity_margin = float(params.get("appendage_ambiguity_margin_px", 5.0))
    bridge_width = int(params.get("appendage_bridge_width_px", 1))
    min_target_area_ratio = float(params.get("appendage_min_target_area_ratio", 1.2))

    def active_ids() -> list[int]:
        return [int(x) for x in np.unique(refined) if int(x) != 0]

    dist_cache: dict[int, np.ndarray] = {}

    def distance_to_instance_cached(component_mask: np.ndarray, inst_id: int) -> float:
        inst_id = int(inst_id)
        body_mask = refined == inst_id
        if not component_mask.any() or not body_mask.any():
            return float("inf")
        if np.logical_and(component_mask, body_mask).any():
            return 0.0
        if inst_id not in dist_cache:
            inv_body = (~body_mask.astype(bool)).astype(np.uint8)
            dist_cache[inst_id] = cv2.distanceTransform(inv_body, cv2.DIST_L2, 5)
        vals = dist_cache[inst_id][component_mask.astype(bool)]
        return float(vals.min()) if vals.size else float("inf")

    def nearest_instance_id_cached(
        component_mask: np.ndarray,
        candidate_ids: list[int],
        max_distance_px: float,
        ambiguity_margin_px: float,
    ) -> tuple[int | None, float, bool]:
        distances: list[tuple[float, int]] = []
        for inst_id in candidate_ids:
            d = distance_to_instance_cached(component_mask, int(inst_id))
            if np.isfinite(d):
                distances.append((d, int(inst_id)))
        if not distances:
            return None, float("inf"), False
        distances.sort(key=lambda x: x[0])
        best_d, best_id = distances[0]
        if best_d > max_distance_px:
            return None, best_d, False
        ambiguous = False
        if len(distances) >= 2:
            second_d, _ = distances[1]
            if best_d > 0 and second_d <= max_distance_px and (second_d - best_d) <= ambiguity_margin_px:
                ambiguous = True
        return best_id, float(best_d), ambiguous

    def note_target(target_id: int, added_area: int, source: str) -> None:
        d = target_updates.setdefault(int(target_id), {"merged_appendage_count": 0, "added_appendage_area_px": 0, "appendage_sources": []})
        d["merged_appendage_count"] += 1
        d["added_appendage_area_px"] += int(added_area)
        d["appendage_sources"].append(source)

    def merge_component(component_mask: np.ndarray, target_id: int, source: str, source_id: int | None, distance_px: float, feats: dict[str, Any]) -> None:
        target_mask = refined == int(target_id)
        bridged = _bridge_to_instance(component_mask.astype(bool), target_mask, bridge_width_px=bridge_width)
        writable = np.logical_or(refined == 0, refined == int(target_id))
        add_mask = bridged & writable
        added_area = int(np.logical_and(add_mask, refined != int(target_id)).sum())
        refined[add_mask] = int(target_id)
        dist_cache.pop(int(target_id), None)
        note_target(int(target_id), added_area, source)
        appendage_records.append({
            "action": "merged",
            "source": source,
            "source_id": None if source_id is None else int(source_id),
            "target_instance_id": int(target_id),
            "distance_px": round(float(distance_px), 3),
            "added_area_px": int(added_area),
            "candidate_area_px": int(feats.get("area", int(component_mask.sum()))),
            "candidate_skeleton_length_px": round(float(feats.get("skeleton_length", 0.0)), 3),
            "candidate_mean_thickness_px": round(float(feats.get("mean_thickness", 0.0)), 3),
            "candidate_aspect_ratio": round(float(feats.get("aspect_ratio", 0.0)), 3),
        })

    instance_features: dict[int, dict[str, Any]] = {}
    filament_flags: dict[int, bool] = {}
    for inst_id in active_ids():
        is_line, feats = _is_filament_like(refined == inst_id, params)
        instance_features[inst_id] = feats
        filament_flags[inst_id] = bool(is_line)

    for inst_id in list(active_ids()):
        if not filament_flags.get(inst_id, False):
            continue
        comp_mask = refined == inst_id
        comp_area = int(instance_features.get(inst_id, {}).get("area", comp_mask.sum()))
        candidates = []
        for other_id in active_ids():
            if other_id == inst_id:
                continue
            other_feats = instance_features.get(other_id) or _region_feature_dict(refined == other_id) or {}
            other_area = int(other_feats.get("area", int((refined == other_id).sum())))
            if filament_flags.get(other_id, False) and other_area < comp_area * 1.5:
                continue
            if other_area < comp_area * min_target_area_ratio:
                continue
            candidates.append(other_id)
        if not candidates:
            continue
        target_id, d, ambiguous = nearest_instance_id_cached(comp_mask, candidates, max_dist, ambiguity_margin)
        if target_id is None:
            continue
        if ambiguous:
            appendage_records.append({"action": "skipped_ambiguous", "source": "accepted_instance", "source_id": int(inst_id), "nearest_distance_px": round(float(d), 3)})
            continue
        feats = instance_features.get(inst_id, {})
        refined[comp_mask] = 0
        removed_to_target[int(inst_id)] = int(target_id)
        merge_component(comp_mask, int(target_id), "accepted_instance", int(inst_id), d, feats)

    accepted_raw_ids = {int(r.get("raw_id")) for r in records if r.get("status") == "accepted" and r.get("raw_id") is not None}
    for raw_id in [int(x) for x in np.unique(raw_instances) if int(x) != 0]:
        if raw_id in accepted_raw_ids:
            continue
        comp_mask = raw_instances == raw_id
        if not comp_mask.any():
            continue
        if np.logical_and(comp_mask, refined > 0).sum() / max(1, int(comp_mask.sum())) > 0.25:
            continue
        is_line, feats = _is_filament_like(comp_mask, params)
        if not is_line:
            continue
        candidate_ids = active_ids()
        target_id, d, ambiguous = nearest_instance_id_cached(comp_mask, candidate_ids, max_dist, ambiguity_margin)
        if target_id is None:
            continue
        if ambiguous:
            appendage_records.append({"action": "skipped_ambiguous", "source": "raw_rejected_component", "source_id": int(raw_id), "nearest_distance_px": round(float(d), 3)})
            continue
        target_area = int((refined == target_id).sum())
        if target_area < int(feats.get("area", comp_mask.sum())) * 0.75:
            continue
        merge_component(comp_mask, int(target_id), "raw_rejected_component", int(raw_id), d, feats)

    local_candidate_ids = active_ids()
    for cand in _extract_local_highres_line_candidates(image_rgb, refined, params):
        comp_mask = cand["mask"].astype(bool)
        if np.logical_and(comp_mask, refined > 0).sum() / max(1, int(comp_mask.sum())) > 0.35:
            continue
        is_line, feats = _is_filament_like(comp_mask, params)
        if not is_line:
            appendage_records.append({
                "action": "skipped_not_filament",
                "source": cand.get("source", "local_highres_line_candidate"),
                "source_id": cand.get("source_id"),
                "target_hint_id": cand.get("target_hint_id"),
                "roi_bbox_xyxy": cand.get("roi_bbox_xyxy"),
            })
            continue
        target_id, d, ambiguous = nearest_instance_id_cached(comp_mask, local_candidate_ids, max_dist, ambiguity_margin)
        if target_id is None:
            continue
        if int(target_id) != int(cand.get("target_hint_id", target_id)):
            appendage_records.append({
                "action": "skipped_other_body_closer",
                "source": cand.get("source", "local_highres_line_candidate"),
                "source_id": cand.get("source_id"),
                "target_hint_id": cand.get("target_hint_id"),
                "nearest_instance_id": int(target_id),
                "nearest_distance_px": round(float(d), 3),
                "roi_bbox_xyxy": cand.get("roi_bbox_xyxy"),
            })
            continue
        if ambiguous:
            appendage_records.append({
                "action": "skipped_ambiguous",
                "source": cand.get("source", "local_highres_line_candidate"),
                "source_id": cand.get("source_id"),
                "target_hint_id": cand.get("target_hint_id"),
                "nearest_distance_px": round(float(d), 3),
                "roi_bbox_xyxy": cand.get("roi_bbox_xyxy"),
            })
            continue
        target_area = int((refined == target_id).sum())
        if target_area < int(feats.get("area", comp_mask.sum())) * 0.75:
            continue
        merge_component(comp_mask, int(target_id), cand.get("source", "local_highres_line_candidate"), None, d, feats)
        appendage_records[-1]["source_id"] = cand.get("source_id")
        appendage_records[-1]["target_hint_id"] = cand.get("target_hint_id")
        appendage_records[-1]["roi_bbox_xyxy"] = cand.get("roi_bbox_xyxy")
        appendage_records[-1]["roi_upscale"] = cand.get("roi_upscale")

    occupied = refined > 0
    global_candidate_ids = active_ids()
    for cand_idx, comp_mask in enumerate(_extract_faint_line_candidates(image_rgb, occupied, params), start=1):
        if np.logical_and(comp_mask, refined > 0).sum() / max(1, int(comp_mask.sum())) > 0.20:
            continue
        is_line, feats = _is_filament_like(comp_mask, params)
        if not is_line:
            continue
        target_id, d, ambiguous = nearest_instance_id_cached(comp_mask, global_candidate_ids, max_dist, ambiguity_margin)
        if target_id is None:
            continue
        if ambiguous:
            appendage_records.append({"action": "skipped_ambiguous", "source": "image_line_candidate", "source_id": int(cand_idx), "nearest_distance_px": round(float(d), 3)})
            continue
        target_area = int((refined == target_id).sum())
        if target_area < int(feats.get("area", comp_mask.sum())) * 0.75:
            continue
        merge_component(comp_mask, int(target_id), "image_line_candidate", int(cand_idx), d, feats)

    updated_records: list[dict[str, Any]] = []
    for rec in records:
        rec = dict(rec)
        if rec.get("status") == "accepted" and rec.get("instance_id") in target_updates:
            rec["appendage_refinement"] = target_updates[int(rec["instance_id"])]
        updated_records.append(rec)

    refined, updated_records, id_map = _renumber_instances_and_records(refined, updated_records, removed_to_target)
    for ar in appendage_records:
        if ar.get("target_instance_id") in id_map:
            ar["previous_target_instance_id"] = ar["target_instance_id"]
            ar["target_instance_id"] = id_map[int(ar["target_instance_id"])]

    return refined.astype(np.uint32), updated_records, appendage_records


class MicroSAMSegmentationService:
    """Class-agnostic spore candidate generator using μSAM when available.

    It falls back to a lightweight classical segmentation path for smoke testing and for
    machines where micro-sam is not installed. For research use, install micro-sam and
    set backend='musam' or backend='auto'.
    """

    def __init__(self):
        self.last_error: str | None = None

    @staticmethod
    def run_fallback_segmentation(image_rgb: np.ndarray, method: str = "adaptive_dark_and_color") -> np.ndarray:
        """Classical high-recall fallback segmentation.

        This path is not intended to replace μSAM.  It provides a robust backup
        and helps test the generalized pipeline when μSAM is unavailable.  The
        fusion is deliberately recall oriented: local contrast, Otsu/Triangle,
        adaptive thresholding, and saturation evidence are combined, then the
        later filter/mode controller removes implausible candidates.
        """
        image_rgb = _as_uint8_rgb(image_rgb)
        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1]

        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        bg_kernel = min(101, max(31, (min(h, w) // 16) | 1))
        background = cv2.medianBlur(blur, bg_kernel)

        contrast = cv2.absdiff(blur, background)
        contrast_thr = max(4, int(np.percentile(contrast, 94)))
        contrast_mask = (contrast >= contrast_thr).astype(np.uint8) * 255

        dark_residual = cv2.subtract(background, blur)
        bright_residual = cv2.subtract(blur, background)
        dark_thr = max(3, int(np.percentile(dark_residual, 92)))
        bright_thr = max(3, int(np.percentile(bright_residual, 92)))
        dark_mask = (dark_residual >= dark_thr).astype(np.uint8) * 255
        bright_mask = (bright_residual >= bright_thr).astype(np.uint8) * 255

        def minority_foreground(binary: np.ndarray) -> np.ndarray:
            b = (binary > 0).astype(np.uint8) * 255
            frac = float((b > 0).mean()) if b.size else 0.0
            if frac > 0.60:
                b = cv2.bitwise_not(b)
            frac = float((b > 0).mean()) if b.size else 0.0
            if frac < 0.001 or frac > 0.75:
                return np.zeros_like(b)
            return b

        _, otsu_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_mask = minority_foreground(otsu_raw)
        try:
            _, tri_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
            triangle_mask = minority_foreground(tri_raw)
        except Exception:
            triangle_mask = np.zeros_like(gray, dtype=np.uint8)

        block = max(31, min(101, ((min(h, w) // 10) | 1)))
        adapt_dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, block, 5)
        adapt_bright = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, block, 5)
        adapt_dark = minority_foreground(adapt_dark)
        adapt_bright = minority_foreground(adapt_bright)

        sat_thr = max(15, int(np.percentile(sat, 84)))
        sat_mask = (sat >= sat_thr).astype(np.uint8) * 255
        if float((sat_mask > 0).mean()) > 0.65:
            sat_mask = np.zeros_like(sat_mask)

        combined = np.zeros_like(gray, dtype=np.uint8)
        for m in [contrast_mask, dark_mask, bright_mask, otsu_mask, triangle_mask, adapt_dark, adapt_bright, sat_mask]:
            combined = cv2.bitwise_or(combined, m)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        if method not in {"preserve_thin", "no_open"}:
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        num, labels, stats, _ = cv2.connectedComponentsWithStats((combined > 0).astype(np.uint8), connectivity=8)
        label_map = np.zeros((h, w), dtype=np.uint32)
        out_id = 1
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            label_map[labels == idx] = out_id
            out_id += 1
        return label_map

    @staticmethod
    def run_musam_segmentation(image_rgb: np.ndarray, params: dict) -> np.ndarray:
        from micro_sam.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter

        image_rgb = _as_uint8_rgb(image_rgb)
        tile_shape = None
        halo = None
        if bool(params.get("tile_enabled", False)):
            tile_shape = (int(params.get("tile_h", 1024)), int(params.get("tile_w", 1024)))
            halo = (int(params.get("halo_h", 128)), int(params.get("halo_w", 128)))

        requested_device = params.get("device", "auto")
        device = None if requested_device in (None, "auto", "") else str(requested_device)
        is_tiled = tile_shape is not None

        predictor, segmenter = get_predictor_and_segmenter(
            model_type=str(params.get("model_type", "vit_b_lm")),
            device=device,
            segmentation_mode="amg",
            is_tiled=is_tiled,
            points_per_side=int(params.get("points_per_side", 32)),
        )

        result = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=image_rgb,
            output_path=None,
            ndim=2,
            tile_shape=tile_shape,
            halo=halo,
            verbose=True,
            pred_iou_thresh=float(params.get("pred_iou_thresh", 0.86)),
            stability_score_thresh=float(params.get("stability_score_thresh", 0.92)),
            box_nms_thresh=float(params.get("box_nms_thresh", 0.70)),
            crop_nms_thresh=float(params.get("crop_nms_thresh", 0.70)),
            min_mask_region_area=int(params.get("min_mask_region_area", 20)),
            output_mode="instance_segmentation",
            with_background=True,
        )
        return _masks_to_label_map(result, image_rgb.shape[:2])

    @staticmethod
    def filter_instances(raw_instances: np.ndarray, cfg: FilterConfig) -> tuple[np.ndarray, list[dict[str, Any]]]:
        raw_instances = np.asarray(raw_instances)
        h, w = raw_instances.shape[:2]
        filtered = np.zeros((h, w), dtype=np.uint32)
        records: list[dict[str, Any]] = []
        next_id = 1
        ids = [int(x) for x in np.unique(raw_instances) if int(x) != 0]

        for inst_id in ids:
            raw_mask = raw_instances == inst_id
            clean = _clean_region(raw_mask, cfg.min_area_px)
            if not clean.any():
                records.append({"raw_id": inst_id, "status": "rejected", "reason": "empty_after_cleaning"})
                continue
            labeled = measure.label(clean)
            props = measure.regionprops(labeled)
            if not props:
                records.append({"raw_id": inst_id, "status": "rejected", "reason": "no_regionprops"})
                continue
            rp = max(props, key=lambda r: r.area)
            area = float(rp.area)
            major = float(max(rp.axis_major_length, rp.axis_minor_length, 1e-6))
            minor = float(max(1e-6, min(rp.axis_major_length, rp.axis_minor_length)))
            aspect = major / minor
            largest_component_for_shape = labeled == rp.label
            perimeter = float(measure.perimeter(largest_component_for_shape))
            circ = _circularity(area, perimeter)
            solidity = float(rp.solidity) if not np.isnan(rp.solidity) else 0.0
            reason = None
            if area < cfg.min_area_px:
                reason = "area_below_minimum"
            elif area > cfg.max_area_px:
                reason = "area_above_maximum"
            elif aspect < cfg.min_aspect_ratio or aspect > cfg.max_aspect_ratio:
                reason = "aspect_ratio_out_of_range"
            elif solidity < cfg.min_solidity:
                reason = "solidity_below_minimum"
            elif circ < cfg.min_circularity:
                reason = "circularity_below_minimum"
            elif _in_bottom_right_region(rp.centroid, (h, w), cfg.ignore_bottom_right_fraction):
                reason = "inside_ignored_bottom_right_region"

            base = {
                "raw_id": inst_id,
                "area_px": round(area, 2),
                "major_axis_px": round(major, 2),
                "minor_axis_px": round(minor, 2),
                "aspect_ratio": round(aspect, 3),
                "circularity": round(circ, 3),
                "solidity": round(solidity, 3),
                "eccentricity": round(float(rp.eccentricity), 3),
                "bbox": [int(v) for v in rp.bbox],
                "centroid": [round(float(rp.centroid[0]), 2), round(float(rp.centroid[1]), 2)],
                "touches_border": bool(_touches_border(clean)),
                "border_policy": "kept_and_flagged" if _touches_border(clean) else "not_border_touching",
            }
            if reason is not None:
                records.append({**base, "status": "rejected", "reason": reason})
                continue

            filtered[clean] = next_id
            records.append({**base, "status": "accepted", "instance_id": next_id, "morphotype": _morphotype_from_features(aspect, circ, solidity)})
            next_id += 1
        return filtered, records

    def segment(self, image_rgb: np.ndarray, params: dict, cfg: FilterConfig) -> SegmentationArtifacts:
        backend = str(params.get("backend", "auto")).lower().strip()
        if backend not in {"auto", "musam", "fallback"}:
            backend = "auto"
        fallback_reason = None
        backend_used = "fallback"
        if backend == "fallback":
            raw = self.run_fallback_segmentation(image_rgb, str(params.get("fallback_threshold_method", "adaptive_dark_and_color")))
        else:
            try:
                raw = self.run_musam_segmentation(image_rgb, params)
                backend_used = "musam"
            except Exception as exc:
                self.last_error = traceback.format_exc(limit=4)
                if backend == "musam":
                    raise RuntimeError(f"μSAM segmentation failed. Install/check micro-sam or use backend='auto'/'fallback'. Details: {exc}") from exc
                fallback_reason = f"μSAM unavailable or failed; classical fallback used. Error: {exc}"
                raw = self.run_fallback_segmentation(image_rgb, str(params.get("fallback_threshold_method", "adaptive_dark_and_color")))
                backend_used = "fallback"
        filtered, records = self.filter_instances(raw, cfg)
        filtered, records, mode_records = _apply_generalized_segmentation_modes(
            image_rgb=image_rgb,
            filtered_instances=filtered.astype(np.uint32),
            records=records,
            params=params,
        )
        refined, records, appendage_records = _refine_instances_with_appendages(
            image_rgb=image_rgb,
            raw_instances=raw.astype(np.uint32),
            filtered_instances=filtered.astype(np.uint32),
            records=records,
            params=params,
        )
        return SegmentationArtifacts(
            raw_instances=raw.astype(np.uint32),
            filtered_instances=refined.astype(np.uint32),
            filter_records=records,
            backend_used=backend_used,
            fallback_reason=fallback_reason,
            appendage_records=appendage_records,
            mode_records=mode_records,
        )
