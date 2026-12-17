from __future__ import annotations

import heapq
import math
from typing import Any

import cv2
import numpy as np
from skimage.morphology import dilation, disk, skeletonize

from ..config import BASE_CALIBRATION, BASE_SCALE_UM, BASE_WIDTH


def compute_calibration(image_width_px: int, scale_bar_um: float) -> float:
    """Return physical calibration in micrometres per pixel.

    The original app calibration convention is preserved:
    1920 px image width with a 20 µm scale bar corresponds to BASE_CALIBRATION.
    """
    image_width_px = max(1, int(image_width_px))
    scale_bar_um = float(scale_bar_um)
    return float(BASE_CALIBRATION * (scale_bar_um / BASE_SCALE_UM) * (BASE_WIDTH / image_width_px))


N8 = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def _ensure_binary01(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.uint8)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    mask = _ensure_binary01(mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask.copy()
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def _fill_holes_binary(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes while keeping a binary 0/1 mask."""
    mask = _ensure_binary01(mask)
    if mask.size == 0 or int(mask.sum()) == 0:
        return mask
    im = (mask * 255).astype(np.uint8)
    padded = np.pad(im, 1, mode="constant", constant_values=0)
    ff = padded.copy()
    flood_mask = np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(ff, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    filled = cv2.bitwise_or(padded, holes)
    return (filled[1:-1, 1:-1] > 0).astype(np.uint8)


def _remove_tiny_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    mask = _ensure_binary01(mask)
    if int(mask.sum()) == 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for lab in range(1, n):
        if int(stats[lab, cv2.CC_STAT_AREA]) >= int(min_area_px):
            out[labels == lab] = 1
    return out


def _component_distance_to_mask(component_mask: np.ndarray, target_mask: np.ndarray) -> float:
    component_mask = _ensure_binary01(component_mask).astype(bool)
    target_mask = _ensure_binary01(target_mask).astype(bool)
    if not component_mask.any() or not target_mask.any():
        return float("inf")
    if np.logical_and(component_mask, target_mask).any():
        return 0.0
    inv_target = (~target_mask).astype(np.uint8)
    dist = cv2.distanceTransform(inv_target, cv2.DIST_L2, 5)
    vals = dist[component_mask]
    return float(vals.min()) if vals.size else float("inf")


def _nearest_points_between_masks(component_mask: np.ndarray, target_mask: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None, float]:
    """Return nearest (component_xy, target_xy, distance)."""
    component_mask = _ensure_binary01(component_mask).astype(bool)
    target_mask = _ensure_binary01(target_mask).astype(bool)
    cyx = np.column_stack(np.where(component_mask))
    tyx = np.column_stack(np.where(target_mask))
    if cyx.size == 0 or tyx.size == 0:
        return None, None, float("inf")
    best_d = float("inf")
    best_c = None
    best_t = None
    if len(cyx) > 1200:
        cyx = cyx[np.linspace(0, len(cyx) - 1, 1200, dtype=int)]
    if len(tyx) > 2000:
        tyx = tyx[np.linspace(0, len(tyx) - 1, 2000, dtype=int)]
    for cy, cx in cyx:
        d2 = (tyx[:, 0] - cy) ** 2 + (tyx[:, 1] - cx) ** 2
        j = int(np.argmin(d2))
        d = math.sqrt(float(d2[j]))
        if d < best_d:
            best_d = d
            best_c = (float(cx), float(cy))
            best_t = (float(tyx[j, 1]), float(tyx[j, 0]))
    return best_c, best_t, best_d


def _shape_features_from_mask(mask: np.ndarray) -> dict[str, Any]:
    """Small, dependency-light shape summary for ROI components."""
    mask = _ensure_binary01(mask)
    area = int(mask.sum())
    if area <= 0:
        return {"area": 0, "aspect_ratio": 0.0, "bbox_fill": 0.0, "skeleton_length": 0.0, "mean_thickness": 0.0}
    ys, xs = np.where(mask > 0)
    bbox_h = int(ys.max() - ys.min() + 1)
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_fill = area / float(max(1, bbox_h * bbox_w))
    pts = np.column_stack([xs, ys]).astype(np.float64)
    aspect = 1.0
    if len(pts) >= 3:
        centered = pts - pts.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals, _ = np.linalg.eigh(cov)
        eigvals = np.maximum(np.sort(eigvals)[::-1], 1e-6)
        aspect = float(math.sqrt(eigvals[0] / eigvals[1]))
    skel = skeletonize(mask > 0).astype(np.uint8)
    skel_len = path_length(longest_path_in_component(skel)) if int(skel.sum()) else 0.0
    mean_thickness = area / max(1.0, skel_len)
    return {
        "area": area,
        "aspect_ratio": aspect,
        "bbox_fill": float(bbox_fill),
        "skeleton_length": float(skel_len),
        "mean_thickness": float(mean_thickness),
        "bbox_hw": [bbox_h, bbox_w],
    }


def _is_component_appendage_like(component_mask: np.ndarray, body_area_px: int, min_length_px: float = 8.0) -> bool:
    """Reject body fragments and keep only genuinely thin, line-like pieces."""
    feats = _shape_features_from_mask(component_mask)
    area = int(feats.get("area", 0))
    if area < 4:
        return False
    if body_area_px > 0 and area > 0.35 * body_area_px:
        return False
    skel_len = float(feats.get("skeleton_length", 0.0))
    mean_thick = float(feats.get("mean_thickness", 999.0))
    aspect = float(feats.get("aspect_ratio", 0.0))
    fill = float(feats.get("bbox_fill", 1.0))
    if skel_len < min_length_px:
        return False
    if mean_thick > 5.5:
        return False
    return bool(aspect >= 2.2 or fill <= 0.45 or skel_len / max(1.0, math.sqrt(float(area))) >= 1.75)


def _split_appendages_by_skeleton_radius(largest: np.ndarray, dist: np.ndarray, max_radius: float) -> np.ndarray:
    """Find external thin skeleton paths and convert them to an appendage mask.

    This avoids the earlier morphology-opening subtraction failure where normal
    body pixels were classified as appendages. A path is accepted only when most
    of its skeleton radius profile is thin from an endpoint until it reaches the
    thick body core.
    """
    largest = _ensure_binary01(largest)
    appendage_skel = np.zeros_like(largest, dtype=np.uint8)
    if int(largest.sum()) == 0 or max_radius < 3.0:
        return appendage_skel

    skel = skeletonize(largest > 0).astype(np.uint8)
    if int(skel.sum()) < 5:
        return appendage_skel

    deg = degree_map(skel)
    endpoints = [tuple(p) for p in np.argwhere((skel > 0) & (deg == 1))]
    if not endpoints:
        return appendage_skel

    core_thr = max(3.0, 0.45 * float(max_radius))
    thin_thr = min(3.5, max(1.35, 0.27 * float(max_radius)))
    core_pixels = set(zip(*np.where((skel > 0) & (dist >= core_thr))))
    if not core_pixels:
        return appendage_skel

    pixels = set(zip(*np.where(skel > 0)))
    graph = build_graph_from_pixels(pixels)
    min_path_length = max(8.0, 1.05 * float(max_radius))

    accepted_paths: list[list[tuple[int, int]]] = []
    for ep in endpoints:
        dist_map, parent = shortest_paths(graph, ep)
        reachable_core = [p for p in core_pixels if p in dist_map]
        if not reachable_core:
            continue
        core = min(reachable_core, key=lambda p: dist_map[p])
        path = reconstruct_path(parent, ep, core)
        if len(path) < 4:
            continue
        length_px = path_length(path)
        if length_px < min_path_length:
            continue

        test_path = path[:-2] if len(path) > 5 else path[:-1]
        radii = np.array([float(dist[y, x]) for y, x in test_path], dtype=float)
        if radii.size == 0:
            continue
        median_r = float(np.median(radii))
        thin_fraction = float(np.mean(radii <= thin_thr))
        endpoint_r = float(dist[ep[0], ep[1]])

        if endpoint_r <= thin_thr + 0.75 and median_r <= thin_thr + 0.35 and thin_fraction >= 0.68:
            accepted_paths.append(path[:-1])

    if not accepted_paths:
        return appendage_skel

    for path in accepted_paths:
        for y, x in path:
            appendage_skel[int(y), int(x)] = 1

    radius = int(max(1, min(3, math.ceil(thin_thr))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    appendage_mask = cv2.dilate(appendage_skel, k, iterations=1).astype(bool) & largest.astype(bool)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(appendage_mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(largest, dtype=np.uint8)
    body_area = int(largest.sum())
    for lab in range(1, n):
        comp = (labels == lab).astype(np.uint8)
        if _is_component_appendage_like(comp, body_area_px=body_area, min_length_px=8.0):
            out[comp > 0] = 1
    return out


def _estimate_body_and_appendage_masks(mask: np.ndarray, min_body_area_px: int = 20) -> dict[str, Any]:
    """Split a refined instance into a measurement-safe body mask and appendage mask.

    Important behavior:
    - The input ROI is preserved as full_mask.
    - The primary body measurement mask is never obtained by subtracting a large
      morphological opening from the body, because that creates false internal
      appendages in round/oval spores.
    - Thin appendages are detected from skeleton-radius profiles and detached
      line-like components only.
    """
    full = _ensure_binary01(mask)
    full = _remove_tiny_components(full, max(1, min(4, int(min_body_area_px) // 5)))
    full = _fill_holes_binary(full)
    if int(full.sum()) == 0:
        return {
            "full_mask": full,
            "body_mask": full,
            "appendage_mask": np.zeros_like(full, dtype=np.uint8),
            "body_split_applied": False,
            "body_split_reason": "empty_mask",
        }

    n, labels, stats, _ = cv2.connectedComponentsWithStats(full, connectivity=8)
    if n <= 1:
        largest = full.copy()
        largest_label = 1
    else:
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        largest = (labels == largest_label).astype(np.uint8)

    if int(largest.sum()) < max(10, int(min_body_area_px)):
        return {
            "full_mask": full,
            "body_mask": largest,
            "appendage_mask": (full & (~largest.astype(bool))).astype(np.uint8),
            "body_split_applied": False,
            "body_split_reason": "thin_or_small_body",
            "body_area_px": int(largest.sum()),
            "appendage_area_px": int((full & (~largest.astype(bool))).sum()),
        }

    dist = cv2.distanceTransform(largest.astype(np.uint8), cv2.DIST_L2, 5)
    max_radius = float(dist.max()) if dist.size else 0.0

    appendage_mask = _split_appendages_by_skeleton_radius(largest, dist, max_radius)

    if n > 1:
        for lab in range(1, n):
            if lab == largest_label:
                continue
            comp = (labels == lab).astype(np.uint8)
            if not _is_component_appendage_like(comp, body_area_px=int(largest.sum()), min_length_px=6.0):
                continue
            d = _component_distance_to_mask(comp, largest)
            if d <= max(12.0, 1.25 * max_radius):
                appendage_mask[comp > 0] = 1

    appendage_mask = _remove_tiny_components(appendage_mask, 4)
    body = (full.astype(bool) & (~appendage_mask.astype(bool))).astype(np.uint8)
    body = _fill_holes_binary(body)
    body = _largest_component(body)

    if int(body.sum()) < max(int(min_body_area_px), int(0.55 * int(largest.sum()))):
        body = largest
        appendage_mask = (full.astype(bool) & (~body.astype(bool))).astype(np.uint8)
        appendage_mask = _remove_tiny_components(appendage_mask, 4)

    return {
        "full_mask": full,
        "body_mask": body.astype(np.uint8),
        "appendage_mask": appendage_mask.astype(np.uint8),
        "body_split_applied": bool(int(appendage_mask.sum()) > 0),
        "body_split_reason": "skeleton_radius_appendages_separated" if int(appendage_mask.sum()) > 0 else "no_reliable_appendage_pixels_after_split",
        "body_max_radius_px": max_radius,
        "body_area_px": int(body.sum()),
        "appendage_area_px": int(appendage_mask.sum()),
    }


def _measure_split_appendages(appendage_mask: np.ndarray, body_mask: np.ndarray, calibration: float, unit_key: str, min_length_px: float = 8.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure appendage components separated from the body mask."""
    appendage_mask = _ensure_binary01(appendage_mask)
    body_mask = _ensure_binary01(body_mask)
    if int(appendage_mask.sum()) == 0 or int(body_mask.sum()) == 0:
        return [], []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(appendage_mask, connectivity=8)
    details: list[dict[str, Any]] = []
    viz_records: list[dict[str, Any]] = []
    for lab in range(1, n):
        comp = (labels == lab).astype(np.uint8)
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        skel = skeletonize(comp > 0).astype(np.uint8)
        path = longest_path_in_component(skel)
        raw_len = path_length(path) if len(path) >= 2 else float(area)
        comp_pt, body_pt, gap = _nearest_points_between_masks(comp, body_mask)
        total_len = float(raw_len + (0.0 if not np.isfinite(gap) else gap))
        if total_len < float(min_length_px):
            continue
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
        if len(path) >= 1:
            widths = np.array([2.0 * dist[y, x] for y, x in path], dtype=float)
            widths = widths[widths > 0]
        else:
            widths = np.array([], dtype=float)
        if widths.size == 0:
            mean_w = median_w = max_w = min_w = 0.0
        else:
            mean_w = float(np.mean(widths))
            median_w = float(np.median(widths))
            max_w = float(np.max(widths))
            min_w = float(np.min(widths))
        polyline_xy: list[tuple[float, float]] = []
        if body_pt is not None:
            polyline_xy.append(body_pt)
        if len(path) >= 1:
            path_xy = [(float(x), float(y)) for y, x in path]
            if body_pt is not None and len(path_xy) >= 2:
                d0 = math.hypot(path_xy[0][0] - body_pt[0], path_xy[0][1] - body_pt[1])
                d1 = math.hypot(path_xy[-1][0] - body_pt[0], path_xy[-1][1] - body_pt[1])
                if d1 < d0:
                    path_xy = path_xy[::-1]
            polyline_xy.extend(path_xy)
        elif comp_pt is not None:
            polyline_xy.append(comp_pt)
        detail = {
            "appendage_id": len(details) + 1,
            "area_px": int(area),
            f"area_{unit_key}2": round(float(area) * calibration * calibration, 2),
            "raw_skeleton_length_px": round(raw_len, 2),
            f"raw_skeleton_length_{unit_key}": round(raw_len * calibration, 2),
            "body_gap_px": round(float(gap), 2) if np.isfinite(gap) else None,
            f"body_gap_{unit_key}": round(float(gap) * calibration, 2) if np.isfinite(gap) else None,
            "length_px": round(total_len, 2),
            f"length_{unit_key}": round(total_len * calibration, 2),
            "mean_width_px": round(mean_w, 2),
            f"mean_width_{unit_key}": round(mean_w * calibration, 2),
            "median_width_px": round(median_w, 2),
            f"median_width_{unit_key}": round(median_w * calibration, 2),
            "max_width_px": round(max_w, 2),
            "min_width_px": round(min_w, 2),
        }
        details.append(detail)
        viz_records.append({"component_mask": comp, "polyline_xy": polyline_xy, "detail": detail})
    return details, viz_records


def contour_measurements(mask: np.ndarray) -> dict[str, Any] | None:
    mask = _ensure_binary01(mask)
    contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perimeter = float(cv2.arcLength(cnt, True))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0
    circularity = 4.0 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
    equivalent_diameter = 2.0 * math.sqrt(area / math.pi) if area > 0 else 0.0
    x, y, w, h = cv2.boundingRect(cnt)

    hull_pts = hull[:, 0, :]
    max_dist = 0.0
    feret_pair = None
    for i in range(len(hull_pts)):
        d = np.sum((hull_pts - hull_pts[i]) ** 2, axis=1)
        j = int(np.argmax(d))
        if float(d[j]) > max_dist:
            max_dist = float(d[j])
            feret_pair = (tuple(hull_pts[i]), tuple(hull_pts[j]))

    m = cv2.moments(cnt)
    if m["m00"] != 0:
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
    else:
        ys, xs = np.where(mask > 0)
        cx = float(xs.mean()) if xs.size else 0.0
        cy = float(ys.mean()) if ys.size else 0.0

    return {
        "contour": cnt,
        "area_px2": area,
        "perimeter_px": perimeter,
        "hull_area_px2": hull_area,
        "solidity": solidity,
        "circularity": circularity,
        "equivalent_diameter_px": equivalent_diameter,
        "bbox_x": int(x),
        "bbox_y": int(y),
        "bbox_width_px": int(w),
        "bbox_height_px": int(h),
        "feret_diameter_px": math.sqrt(max_dist),
        "feret_pair": feret_pair,
        "centroid_x": cx,
        "centroid_y": cy,
    }


def pca_axes(mask: np.ndarray) -> dict[str, Any] | None:
    ys, xs = np.where(mask > 0)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    if len(pts) < 3:
        return None
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    major_vec = eigvecs[:, 0]
    minor_vec = eigvecs[:, 1]
    proj_major = centered @ major_vec
    proj_minor = centered @ minor_vec
    major_len = float(proj_major.max() - proj_major.min())
    minor_len = float(proj_minor.max() - proj_minor.min())
    p1 = center + major_vec * proj_major.min()
    p2 = center + major_vec * proj_major.max()
    q1 = center + minor_vec * proj_minor.min()
    q2 = center + minor_vec * proj_minor.max()
    angle_deg = float(math.degrees(math.atan2(major_vec[1], major_vec[0])))
    return {
        "centroid_x": float(center[0]),
        "centroid_y": float(center[1]),
        "pca_major_axis_px": major_len,
        "pca_minor_axis_px": minor_len,
        "pca_aspect_ratio": major_len / minor_len if minor_len > 0 else np.nan,
        "pca_angle_deg": angle_deg,
        "major_line": (tuple(p1), tuple(p2)),
        "minor_line": (tuple(q1), tuple(q2)),
    }


def ellipse_axes(contour: np.ndarray) -> dict[str, Any]:
    if contour is None or len(contour) < 5:
        return {
            "ellipse_major_axis_px": np.nan,
            "ellipse_minor_axis_px": np.nan,
            "ellipse_aspect_ratio": np.nan,
            "ellipse_angle_deg": np.nan,
            "ellipse": None,
        }
    ellipse = cv2.fitEllipse(contour)
    (_, _), (a, b), angle = ellipse
    major = max(a, b)
    minor = min(a, b)
    return {
        "ellipse_major_axis_px": float(major),
        "ellipse_minor_axis_px": float(minor),
        "ellipse_aspect_ratio": float(major / minor) if minor > 0 else np.nan,
        "ellipse_angle_deg": float(angle),
        "ellipse": ellipse,
    }


def degree_map(skel: np.ndarray) -> np.ndarray:
    deg = np.zeros_like(skel, dtype=np.uint8)
    ys, xs = np.where(skel > 0)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    for y, x in pixels:
        c = 0
        for dy, dx in N8:
            if (y + dy, x + dx) in pixels:
                c += 1
        deg[y, x] = c
    return deg


def skeleton_stats(skel: np.ndarray) -> dict[str, Any]:
    deg = degree_map(skel)
    endpoints = np.argwhere((skel > 0) & (deg == 1))
    branchpoints = np.argwhere((skel > 0) & (deg >= 3))
    return {
        "degree_map": deg,
        "num_skeleton_pixels": int((skel > 0).sum()),
        "num_endpoints": int(len(endpoints)),
        "num_branchpoints": int(len(branchpoints)),
    }


def build_graph_from_pixels(pixel_set: set[tuple[int, int]]) -> dict[tuple[int, int], list[tuple[tuple[int, int], float]]]:
    graph: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {}
    for y, x in pixel_set:
        graph[(y, x)] = []
        for dy, dx in N8:
            q = (y + dy, x + dx)
            if q in pixel_set:
                w = math.sqrt(2) if abs(dy) + abs(dx) == 2 else 1.0
                graph[(y, x)].append((q, w))
    return graph


def shortest_paths(graph: dict, start: tuple[int, int]) -> tuple[dict, dict]:
    """Dijkstra shortest paths over 8-connected skeleton graph."""
    dist = {start: 0.0}
    parent = {start: None}
    heap = [(0.0, start)]
    while heap:
        d, p = heapq.heappop(heap)
        if d > dist.get(p, float("inf")):
            continue
        for nb, w in graph[p]:
            nd = d + w
            if nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                parent[nb] = p
                heapq.heappush(heap, (nd, nb))
    return dist, parent


def reconstruct_path(parent: dict, start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    path = []
    p = end
    while p is not None:
        path.append(p)
        if p == start:
            break
        p = parent.get(p)
    return path[::-1]


def path_length(path: list[tuple[int, int]]) -> float:
    total = 0.0
    for (y1, x1), (y2, x2) in zip(path[:-1], path[1:]):
        total += math.hypot(y2 - y1, x2 - x1)
    return float(total)


def longest_path_in_component(comp_skel: np.ndarray) -> list[tuple[int, int]]:
    ys, xs = np.where(comp_skel > 0)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    if not pixels:
        return []
    graph = build_graph_from_pixels(pixels)
    endpoints = [p for p, ns in graph.items() if len(ns) <= 1]
    if len(endpoints) >= 2:
        best_len = -1.0
        best_path: list[tuple[int, int]] = []
        for s in endpoints:
            dist, parent = shortest_paths(graph, s)
            for e in endpoints:
                if e in dist and dist[e] > best_len:
                    best_len = dist[e]
                    best_path = reconstruct_path(parent, s, e)
        return best_path
    start = next(iter(pixels))
    dist1, _ = shortest_paths(graph, start)
    a = max(dist1, key=dist1.get)
    dist2, parent2 = shortest_paths(graph, a)
    b = max(dist2, key=dist2.get)
    return reconstruct_path(parent2, a, b)


def find_boundary_hit(mask: np.ndarray, x0: float, y0: float, nx: float, ny: float, sign: int = 1, max_steps: int = 300, step: float = 0.5) -> tuple[float, float]:
    h, w = mask.shape
    last_x, last_y = float(x0), float(y0)
    for s in np.arange(step, max_steps + step, step):
        x = x0 + sign * nx * s
        y = y0 + sign * ny * s
        xi = int(round(x))
        yi = int(round(y))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            return last_x, last_y
        if mask[yi, xi] == 0:
            return last_x, last_y
        last_x, last_y = float(x), float(y)
    return last_x, last_y


def perpendicular_width_at_point(mask: np.ndarray, path: list[tuple[int, int]], idx: int, tangent_window: int = 4) -> dict[str, Any] | None:
    if len(path) < 3:
        return None
    i1 = max(0, idx - tangent_window)
    i2 = min(len(path) - 1, idx + tangent_window)
    y1, x1 = path[i1]
    y2, x2 = path[i2]
    y0, x0 = path[idx]
    tx = x2 - x1
    ty = y2 - y1
    norm = math.hypot(tx, ty)
    if norm == 0:
        return None
    nx = -ty / norm
    ny = tx / norm
    left = find_boundary_hit(mask, x0, y0, nx, ny, sign=1)
    right = find_boundary_hit(mask, x0, y0, nx, ny, sign=-1)
    lx, ly = left
    rx, ry = right
    return {
        "idx": idx,
        "center": (float(x0), float(y0)),
        "left": (float(lx), float(ly)),
        "right": (float(rx), float(ry)),
        "width_px": float(math.hypot(lx - rx, ly - ry)),
    }


def compute_width_profile(mask: np.ndarray, path: list[tuple[int, int]], dist_transform: np.ndarray, trim_fraction: float = 0.08, tangent_window: int = 4) -> tuple[list[dict], np.ndarray, np.ndarray]:
    n = len(path)
    if n < 10:
        return [], np.array([]), np.array([])
    start = max(1, int(round(trim_fraction * n)))
    end = min(n - 2, int(round((1.0 - trim_fraction) * n)))
    width_records: list[dict] = []
    dt_widths: list[float] = []
    for idx in range(start, end):
        rec = perpendicular_width_at_point(mask, path, idx, tangent_window=tangent_window)
        if rec is not None and rec["width_px"] > 0:
            y, x = path[idx]
            dt_w = 2.0 * float(dist_transform[y, x])
            rec["dt_width_px"] = dt_w
            width_records.append(rec)
            dt_widths.append(dt_w)
    if not width_records:
        return [], np.array([]), np.array([])

    widths = np.array([r["width_px"] for r in width_records], dtype=float)
    dt_widths_arr = np.array(dt_widths, dtype=float)
    if len(widths) >= 8:
        q1, q3 = np.percentile(widths, [25, 75])
        iqr = q3 - q1
        robust_upper = q3 + 1.5 * iqr
        local_upper = np.maximum(robust_upper, 2.5 * dt_widths_arr + 2.0)
        keep = widths <= local_upper
        width_records = [r for r, k in zip(width_records, keep) if k]
        dt_widths_arr = dt_widths_arr[keep]
        widths = np.array([r["width_px"] for r in width_records], dtype=float)
    return width_records, widths, dt_widths_arr


def summarize_array(values: np.ndarray | list[float]) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": 0.0, "median": 0.0, "max": 0.0, "min": 0.0, "std": 0.0, "n": 0}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
        "std": float(np.std(values)),
        "n": int(len(values)),
    }


def representative_width_records(width_records: list[dict], max_lines: int = 3) -> list[dict]:
    if not width_records:
        return []
    if len(width_records) <= max_lines:
        return width_records
    widths = np.array([r["width_px"] for r in width_records], dtype=float)
    selected_indices = set()
    median_val = np.median(widths)
    selected_indices.add(int(np.argmin(np.abs(widths - median_val))))
    selected_indices.add(int(np.argmax(widths)))
    for idx in np.linspace(0, len(width_records) - 1, max_lines, dtype=int):
        selected_indices.add(int(idx))
        if len(selected_indices) >= max_lines:
            break
    return [width_records[i] for i in sorted(selected_indices)][:max_lines]


def find_boundary_point_along_direction(mask: np.ndarray, x0: float, y0: float, dx: float, dy: float, max_steps: int = 400, step: float = 0.25) -> tuple[float, float]:
    norm = math.hypot(dx, dy)
    if norm == 0:
        return float(x0), float(y0)
    dx /= norm
    dy /= norm
    h, w = mask.shape
    last_x, last_y = float(x0), float(y0)
    for s in np.arange(step, max_steps + step, step):
        x = x0 + dx * s
        y = y0 + dy * s
        xi = int(round(x))
        yi = int(round(y))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            return float(last_x), float(last_y)
        if mask[yi, xi] == 0:
            return float(last_x), float(last_y)
        last_x, last_y = float(x), float(y)
    return float(last_x), float(last_y)


def compute_extended_centerline(mask: np.ndarray, path: list[tuple[int, int]], tangent_window: int = 5) -> dict[str, Any]:
    if len(path) < 2:
        if len(path) == 1:
            y0, x0 = path[0]
            point = (float(x0), float(y0))
            return {"start_boundary": point, "end_boundary": point, "start_extension_px": 0.0, "end_extension_px": 0.0, "raw_centerline_length_px": 0.0, "extended_centerline_length_px": 0.0, "polyline_xy": [point]}
        return {"start_boundary": None, "end_boundary": None, "start_extension_px": 0.0, "end_extension_px": 0.0, "raw_centerline_length_px": 0.0, "extended_centerline_length_px": 0.0, "polyline_xy": []}
    n = len(path)
    k = min(max(1, tangent_window), n - 1)
    y0, x0 = path[0]
    yk, xk = path[k]
    start_boundary = find_boundary_point_along_direction(mask, x0, y0, x0 - xk, y0 - yk)
    y1, x1 = path[-1]
    ym, xm = path[-1 - k]
    end_boundary = find_boundary_point_along_direction(mask, x1, y1, x1 - xm, y1 - ym)
    raw_len = path_length(path)
    start_ext = math.hypot(start_boundary[0] - x0, start_boundary[1] - y0)
    end_ext = math.hypot(end_boundary[0] - x1, end_boundary[1] - y1)
    extended_len = raw_len + start_ext + end_ext
    return {
        "start_boundary": start_boundary,
        "end_boundary": end_boundary,
        "start_extension_px": float(start_ext),
        "end_extension_px": float(end_ext),
        "raw_centerline_length_px": float(raw_len),
        "extended_centerline_length_px": float(extended_len),
        "polyline_xy": [start_boundary] + [(float(x), float(y)) for (y, x) in path] + [end_boundary],
    }


def collapse_junction_and_extract_branches(skel: np.ndarray, junction_radius: int = 8, min_branch_pixels: int = 5):
    deg = degree_map(skel)
    raw_branch = ((skel > 0) & (deg >= 3))
    if raw_branch.sum() == 0:
        path = longest_path_in_component(skel)
        return deg, [path], np.zeros_like(skel, dtype=bool), None
    junction_zone = dilation(raw_branch, disk(junction_radius))
    junction_zone = junction_zone & (skel > 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(junction_zone.astype(np.uint8), connectivity=8)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        junction_zone = labels == largest
    ys, xs = np.where(junction_zone)
    junction_center = (int(round(np.mean(ys))), int(round(np.mean(xs)))) if len(ys) else None
    remaining = ((skel > 0) & (~junction_zone)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(remaining, connectivity=8)
    branch_paths = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_branch_pixels:
            continue
        comp = (labels == i).astype(np.uint8)
        path = longest_path_in_component(comp)
        if len(path) >= min_branch_pixels:
            branch_paths.append(path)
    return deg, branch_paths, junction_zone, junction_center


def compute_dt_width_records_for_path(path: list[tuple[int, int]], dist_transform: np.ndarray, trim_fraction: float = 0.12, tangent_window: int = 4) -> tuple[list[dict], np.ndarray]:
    n = len(path)
    if n < 10:
        return [], np.array([])
    start = max(1, int(round(trim_fraction * n)))
    end = min(n - 2, int(round((1.0 - trim_fraction) * n)))
    records: list[dict] = []
    widths: list[float] = []
    for idx in range(start, end):
        y0, x0 = path[idx]
        r = float(dist_transform[y0, x0])
        if r <= 0:
            continue
        i1 = max(0, idx - tangent_window)
        i2 = min(n - 1, idx + tangent_window)
        y1, x1 = path[i1]
        y2, x2 = path[i2]
        tx = x2 - x1
        ty = y2 - y1
        norm = math.hypot(tx, ty)
        if norm == 0:
            continue
        nx = -ty / norm
        ny = tx / norm
        left = (float(x0 + nx * r), float(y0 + ny * r))
        right = (float(x0 - nx * r), float(y0 - ny * r))
        w = 2.0 * r
        records.append({"idx": idx, "center": (float(x0), float(y0)), "left": left, "right": right, "width_px": float(w)})
        widths.append(w)
    return records, np.array(widths, dtype=float)


def get_skeleton_endpoints_and_anchor(skel: np.ndarray, junction_center=None, junction_zone=None):
    deg = degree_map(skel)
    endpoint_pixels = [tuple(p) for p in np.argwhere((skel > 0) & (deg == 1))]
    ys, xs = np.where(skel > 0)
    skel_pixels = list(zip(ys.tolist(), xs.tolist()))
    if not skel_pixels:
        return [], None
    if junction_center is not None:
        jy, jx = junction_center
        anchor = min(skel_pixels, key=lambda p: (p[0] - jy) ** 2 + (p[1] - jx) ** 2)
    elif junction_zone is not None and np.any(junction_zone):
        jy, jx = np.mean(np.argwhere(junction_zone), axis=0)
        anchor = min(skel_pixels, key=lambda p: (p[0] - jy) ** 2 + (p[1] - jx) ** 2)
    else:
        max_deg = max(int(deg[y, x]) for y, x in skel_pixels)
        candidates = [(y, x) for y, x in skel_pixels if int(deg[y, x]) == max_deg]
        anchor = candidates[0]
    return endpoint_pixels, anchor


def extend_endpoint_to_boundary(mask: np.ndarray, path: list[tuple[int, int]], endpoint_side: str, tangent_window: int = 5) -> tuple[tuple[float, float] | None, float]:
    if len(path) < 2:
        if len(path) == 1:
            y, x = path[0]
            return (float(x), float(y)), 0.0
        return None, 0.0
    k = min(max(4, tangent_window), len(path) - 1)
    if endpoint_side == "start":
        y_tip, x_tip = path[0]
        y_next, x_next = path[k]
        dx = x_tip - x_next
        dy = y_tip - y_next
    else:
        y_tip, x_tip = path[-1]
        y_prev, x_prev = path[-1 - k]
        dx = x_tip - x_prev
        dy = y_tip - y_prev
    boundary = find_boundary_point_along_direction(mask, x_tip, y_tip, dx, dy)
    extension = math.hypot(boundary[0] - x_tip, boundary[1] - y_tip)
    return boundary, float(extension)


def make_width_stats_from_dt(path: list[tuple[int, int]], dist_transform: np.ndarray, tangent_window: int = 4, trim_fraction: float = 0.10):
    records, widths = compute_dt_width_records_for_path(path=path, dist_transform=dist_transform, trim_fraction=trim_fraction, tangent_window=tangent_window)
    return records, summarize_array(widths)


def build_junction_to_endpoint_branches(
    skel: np.ndarray,
    mask: np.ndarray,
    junction_center,
    junction_zone,
    dist_transform: np.ndarray,
    min_branch_length_px: float = 45.0,
    tangent_window: int = 4,
    body_score_power: float = 2.0,
):
    endpoints, anchor = get_skeleton_endpoints_and_anchor(skel=skel, junction_center=junction_center, junction_zone=junction_zone)
    if anchor is None or len(endpoints) == 0:
        return [], None
    ys, xs = np.where(skel > 0)
    pixels = set(zip(ys.tolist(), xs.tolist()))
    graph = build_graph_from_pixels(pixels)
    dist, parent = shortest_paths(graph, anchor)
    junction_point = (float(junction_center[1]), float(junction_center[0])) if junction_center is not None else (float(anchor[1]), float(anchor[0]))
    candidates = []
    for ep in endpoints:
        if ep == anchor or ep not in dist:
            continue
        path = reconstruct_path(parent, anchor, ep)
        if len(path) < 5:
            continue
        raw_len = path_length(path)
        records, stats = make_width_stats_from_dt(path=path, dist_transform=dist_transform, tangent_window=tangent_window, trim_fraction=0.10)
        radii = np.array([dist_transform[y, x] for y, x in path], dtype=float)
        max_radius = float(np.max(radii)) if len(radii) else 0.0
        median_width = stats["median"]
        score = raw_len * ((median_width + 1e-6) ** body_score_power) + 25.0 * (max_radius ** 2)
        candidates.append({"path": path, "endpoint": ep, "raw_len": raw_len, "width_records": records, "width_stats": stats, "max_radius": max_radius, "score": score})
    if not candidates:
        return [], None
    main_candidate_index = int(np.argmax([c["score"] for c in candidates]))
    branch_measurements = []
    main_idx = None
    for i, c in enumerate(candidates):
        is_main = i == main_candidate_index
        path = c["path"]
        raw_len = c["raw_len"]
        distal_boundary, distal_ext = extend_endpoint_to_boundary(mask=mask, path=path, endpoint_side="end", tangent_window=tangent_window)
        y_anchor, x_anchor = path[0]
        junction_gap = math.hypot(junction_point[0] - x_anchor, junction_point[1] - y_anchor)
        total_len = raw_len + junction_gap + distal_ext
        polyline_xy = [junction_point] + [(float(x), float(y)) for (y, x) in path]
        if distal_boundary is not None:
            polyline_xy.append(distal_boundary)
        stats = c["width_stats"]
        b = {
            "path": path,
            "length_px": float(total_len),
            "raw_centerline_length_px": float(raw_len),
            "extended_centerline_length_px": float(total_len),
            "junction_to_tip_length_px": float(total_len),
            "junction_gap_px": float(junction_gap),
            "distal_extension_px": float(distal_ext),
            "junction_extension_px": float(junction_gap),
            "start_boundary_extension_px": float(junction_gap),
            "end_boundary_extension_px": float(distal_ext),
            "junction_side": "start",
            "junction_point": junction_point,
            "distal_tip": distal_boundary,
            "junction_connected_polyline_xy": polyline_xy,
            "extended_info": {"polyline_xy": polyline_xy, "junction_point": junction_point, "distal_boundary": distal_boundary, "start_boundary": junction_point, "end_boundary": distal_boundary, "junction_to_tip_length_px": float(total_len), "extended_centerline_length_px": float(total_len), "raw_centerline_length_px": float(raw_len)},
            "width_records": c["width_records"],
            "mean_width_px": stats["mean"],
            "median_width_px": stats["median"],
            "max_width_px": stats["max"],
            "min_width_px": stats["min"],
            "std_width_px": stats["std"],
            "n_width_samples": stats["n"],
            "dt_mean_width_px": stats["mean"],
            "dt_median_width_px": stats["median"],
            "width_method": "distance_transform_local_thickness",
            "endpoint_yx": c["endpoint"],
            "body_score": float(c["score"]),
            "max_radius_px": float(c["max_radius"]),
        }
        if is_main:
            main_idx = len(branch_measurements)
            branch_measurements.append(b)
        elif total_len >= min_branch_length_px:
            branch_measurements.append(b)
    if main_idx is not None and main_idx != 0:
        main = branch_measurements[main_idx]
        others = [b for j, b in enumerate(branch_measurements) if j != main_idx]
        branch_measurements = [main] + others
        main_idx = 0
    return branch_measurements, main_idx


def decide_pipeline(contour_info: dict, pca_info: dict | None, skeleton_info: dict, mode: str = "auto", branchpoint_threshold: int = 1, compact_aspect_threshold: float = 1.8, compact_solidity_threshold: float = 0.90, compact_circularity_threshold: float = 0.65):
    """Select the measurement route from body geometry, not from raw spurs alone.

    Filled round/oval masks often produce skeleton branchpoints even when there
    is no biological branch. The earlier branchpoint-first rule therefore sent
    normal bodies to the branched pipeline. This version treats branchpoints as
    meaningful only when the contour is not compact/oval and the skeleton has a
    true multi-endpoint structure.
    """
    if mode != "auto":
        mapping = {"compact": "compact_blob", "elongated": "elongated_nonbranched", "branched": "branched_appendage"}
        selected = mapping[mode]
        return selected, {"decision_source": "manual_override", "decision_reason": f"User forced mode='{mode}'.", "rules": {}}

    num_branchpoints = int(skeleton_info.get("num_branchpoints", 0))
    num_endpoints = int(skeleton_info.get("num_endpoints", 0))
    aspect = pca_info["pca_aspect_ratio"] if pca_info is not None else np.nan
    solidity = float(contour_info.get("solidity", 0.0) or 0.0)
    circularity = float(contour_info.get("circularity", 0.0) or 0.0)

    aspect_f = float(aspect) if np.isfinite(aspect) else float("inf")
    compact_or_oval = (
        aspect_f <= 3.0
        and solidity >= 0.55
        and circularity >= 0.08
    )
    strict_compact = (
        aspect_f <= compact_aspect_threshold
        and solidity >= compact_solidity_threshold
        and circularity >= compact_circularity_threshold
    )
    meaningful_branching = (
        num_branchpoints >= int(branchpoint_threshold)
        and num_endpoints >= 3
        and not compact_or_oval
    )

    rules = {
        "num_branchpoints": num_branchpoints,
        "num_endpoints": num_endpoints,
        "branchpoint_threshold": branchpoint_threshold,
        "pca_aspect_ratio": aspect,
        "compact_aspect_threshold": compact_aspect_threshold,
        "solidity": solidity,
        "compact_solidity_threshold": compact_solidity_threshold,
        "circularity": circularity,
        "compact_circularity_threshold": compact_circularity_threshold,
        "compact_or_oval_guard": compact_or_oval,
        "strict_compact": strict_compact,
        "meaningful_branching": meaningful_branching,
    }

    if meaningful_branching:
        return "branched_appendage", {
            "decision_source": "auto_rules",
            "decision_reason": "Meaningful multi-endpoint branching was detected on a non-compact body mask, so the branched/appendage pipeline is triggered.",
            "rules": rules,
        }

    if strict_compact or compact_or_oval:
        reason = "Shape is compact/oval by contour descriptors; skeleton branchpoints, if present, are treated as medial-axis spurs rather than biological branches."
        return "compact_blob", {"decision_source": "auto_rules", "decision_reason": reason, "rules": rules}

    return "elongated_nonbranched", {
        "decision_source": "auto_rules",
        "decision_reason": "Body mask is not compact/oval and has no reliable biological branching, so elongated-body measurement is triggered.",
        "rules": rules,
    }


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _round_or_none(value: Any, ndigits: int = 2):
    try:
        v = float(value)
        if not math.isfinite(v):
            return None
        return round(v, ndigits)
    except Exception:
        return None


def _unit_fields(px_value: Any, calibration: float, unit_key: str, base_name: str) -> dict[str, Any]:
    px = _finite(px_value, 0.0)
    return {f"{base_name}_px": round(px, 2), f"{base_name}_{unit_key}": round(px * calibration, 2)}


def _branch_public_dict(b: dict, structure: str, branch_id: int, calibration: float, unit_key: str) -> dict[str, Any]:
    length_px = _finite(b.get("length_px"), 0.0)
    mean_w = _finite(b.get("mean_width_px"), 0.0)
    median_w = _finite(b.get("median_width_px"), 0.0)
    max_w = _finite(b.get("max_width_px"), 0.0)
    min_w = _finite(b.get("min_width_px"), 0.0)
    std_w = _finite(b.get("std_width_px"), 0.0)
    return {
        "structure": structure,
        "branch_id": int(branch_id),
        "length_px": round(length_px, 2),
        f"length_{unit_key}": round(length_px * calibration, 2),
        "raw_centerline_length_px": _round_or_none(b.get("raw_centerline_length_px")),
        f"raw_centerline_length_{unit_key}": _round_or_none(_finite(b.get("raw_centerline_length_px"), 0.0) * calibration),
        "junction_to_tip_length_px": _round_or_none(b.get("junction_to_tip_length_px")),
        f"junction_to_tip_length_{unit_key}": _round_or_none(_finite(b.get("junction_to_tip_length_px"), 0.0) * calibration),
        "mean_width_px": round(mean_w, 2),
        f"mean_width_{unit_key}": round(mean_w * calibration, 2),
        "median_width_px": round(median_w, 2),
        f"median_width_{unit_key}": round(median_w * calibration, 2),
        "max_width_px": round(max_w, 2),
        f"max_width_{unit_key}": round(max_w * calibration, 2),
        "min_width_px": round(min_w, 2),
        f"min_width_{unit_key}": round(min_w * calibration, 2),
        "std_width_px": round(std_w, 2),
        f"std_width_{unit_key}": round(std_w * calibration, 2),
        "n_width_samples": int(b.get("n_width_samples", 0) or 0),
        "width_method": b.get("width_method", ""),
        "junction_gap_px": _round_or_none(b.get("junction_gap_px")),
        "distal_extension_px": _round_or_none(b.get("distal_extension_px")),
        "body_score": _round_or_none(b.get("body_score"), 4),
        "max_radius_px": _round_or_none(b.get("max_radius_px")),
    }


class MeasurementService:
    """ROI-level morphology measurement service.

    The previous ellipse-only body measurement has been replaced by the supplied
    trigger-based morphology system:
      compact_blob: compact descriptors and PCA/ellipse axes
      elongated_nonbranched: extended centerline length and width profile
      branched_appendage: common junction-to-endpoint main body and appendage paths
    """

    def __init__(
        self,
        unit_name: str = "µm",
        unit_key: str = "um",
        min_area_px: int = 20,
        overlay_alpha: float = 0.45,
        draw_bbox: bool = True,
        branchpoint_threshold: int = 1,
        compact_aspect_threshold: float = 1.8,
        compact_solidity_threshold: float = 0.90,
        compact_circularity_threshold: float = 0.65,
        junction_radius: int = 8,
        min_branch_pixels: int = 5,
        body_score_power: float = 2.0,
        tangent_window: int = 4,
        min_appendage_length_px: float = 45.0,
    ):
        self.unit_name = unit_name
        self.unit_key = unit_key
        self.min_area_px = min_area_px
        self.overlay_alpha = overlay_alpha
        self.draw_bbox = draw_bbox
        self.branchpoint_threshold = branchpoint_threshold
        self.compact_aspect_threshold = compact_aspect_threshold
        self.compact_solidity_threshold = compact_solidity_threshold
        self.compact_circularity_threshold = compact_circularity_threshold
        self.junction_radius = junction_radius
        self.min_branch_pixels = min_branch_pixels
        self.body_score_power = body_score_power
        self.tangent_window = tangent_window
        self.min_appendage_length_px = min_appendage_length_px

    @staticmethod
    def _draw_mask_overlay(img: np.ndarray, roi_binary_mask: np.ndarray, offset_x: int, offset_y: int, fill_color: tuple[int, int, int], alpha: float = 0.35) -> None:
        if roi_binary_mask is None or roi_binary_mask.size == 0:
            return
        mask = roi_binary_mask > 0
        if not np.any(mask):
            return
        h, w = roi_binary_mask.shape[:2]
        y1, y2 = offset_y, min(img.shape[0], offset_y + h)
        x1, x2 = offset_x, min(img.shape[1], offset_x + w)
        if y2 <= y1 or x2 <= x1:
            return
        mask = mask[: y2 - y1, : x2 - x1]
        overlay = img.copy()
        roi = overlay[y1:y2, x1:x2]
        roi[mask] = (roi[mask] * (1 - alpha) + np.array(fill_color) * alpha).astype(np.uint8)
        overlay[y1:y2, x1:x2] = roi
        img[:] = overlay

    @staticmethod
    def _draw_line(img: np.ndarray, p1, p2, color, thickness: int = 2) -> None:
        cv2.line(img, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_polyline(img: np.ndarray, polyline_xy: list[tuple[float, float]], offset_x: int, offset_y: int, color, thickness: int = 2) -> None:
        if not polyline_xy or len(polyline_xy) < 2:
            return
        for (x1, y1), (x2, y2) in zip(polyline_xy[:-1], polyline_xy[1:]):
            cv2.line(
                img,
                (int(round(x1 + offset_x)), int(round(y1 + offset_y))),
                (int(round(x2 + offset_x)), int(round(y2 + offset_y))),
                color,
                thickness,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_width_record(img: np.ndarray, rec: dict, offset_x: int, offset_y: int, color=(255, 0, 255), thickness: int = 1) -> None:
        lx, ly = rec["left"]
        rx, ry = rec["right"]
        cv2.line(
            img,
            (int(round(lx + offset_x)), int(round(ly + offset_y))),
            (int(round(rx + offset_x)), int(round(ry + offset_y))),
            color,
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _label_position(bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = bbox
        y = y1 - 7 if y1 > 20 else min(image_shape[0] - 5, y2 + 14)
        return max(0, x1), max(12, y)

    def _common_measurements(self, contour_info: dict, pca_info: dict | None, ellipse_info: dict, skel_info: dict, selected_pipeline: str, decision: dict, calibration: float) -> dict[str, Any]:
        unit_key = self.unit_key
        common = {
            "selected_pipeline": selected_pipeline,
            "decision_source": decision.get("decision_source"),
            "decision_reason": decision.get("decision_reason"),
            "area_px": round(_finite(contour_info.get("area_px2")), 2),
            f"area_{unit_key}2": round(_finite(contour_info.get("area_px2")) * calibration * calibration, 2),
            "perimeter_px": round(_finite(contour_info.get("perimeter_px")), 2),
            f"perimeter_{unit_key}": round(_finite(contour_info.get("perimeter_px")) * calibration, 2),
            "equivalent_diameter_px": round(_finite(contour_info.get("equivalent_diameter_px")), 2),
            f"equivalent_diameter_{unit_key}": round(_finite(contour_info.get("equivalent_diameter_px")) * calibration, 2),
            "circularity": _round_or_none(contour_info.get("circularity"), 4),
            "solidity": _round_or_none(contour_info.get("solidity"), 4),
            "bbox_width_px": int(contour_info.get("bbox_width_px", 0)),
            "bbox_height_px": int(contour_info.get("bbox_height_px", 0)),
            "feret_diameter_px": round(_finite(contour_info.get("feret_diameter_px")), 2),
            f"feret_diameter_{unit_key}": round(_finite(contour_info.get("feret_diameter_px")) * calibration, 2),
            "num_skeleton_pixels": int(skel_info.get("num_skeleton_pixels", 0)),
            "num_endpoints": int(skel_info.get("num_endpoints", 0)),
            "num_branchpoints": int(skel_info.get("num_branchpoints", 0)),
            "pca_major_axis_px": _round_or_none(pca_info.get("pca_major_axis_px") if pca_info else np.nan),
            f"pca_major_axis_{unit_key}": _round_or_none(_finite(pca_info.get("pca_major_axis_px") if pca_info else np.nan) * calibration),
            "pca_minor_axis_px": _round_or_none(pca_info.get("pca_minor_axis_px") if pca_info else np.nan),
            f"pca_minor_axis_{unit_key}": _round_or_none(_finite(pca_info.get("pca_minor_axis_px") if pca_info else np.nan) * calibration),
            "pca_aspect_ratio": _round_or_none(pca_info.get("pca_aspect_ratio") if pca_info else np.nan, 4),
            "pca_angle_deg": _round_or_none(pca_info.get("pca_angle_deg") if pca_info else np.nan, 2),
            "ellipse_major_axis_px": _round_or_none(ellipse_info.get("ellipse_major_axis_px")),
            f"ellipse_major_axis_{unit_key}": _round_or_none(_finite(ellipse_info.get("ellipse_major_axis_px")) * calibration),
            "ellipse_minor_axis_px": _round_or_none(ellipse_info.get("ellipse_minor_axis_px")),
            f"ellipse_minor_axis_{unit_key}": _round_or_none(_finite(ellipse_info.get("ellipse_minor_axis_px")) * calibration),
            "ellipse_aspect_ratio": _round_or_none(ellipse_info.get("ellipse_aspect_ratio"), 4),
        }
        return common

    def _finalize_public_measurement(
        self,
        base: dict[str, Any],
        instance_id: int,
        class_name: str,
        primary_length_px: float,
        primary_width_px: float,
        primary_length_method: str,
        width_method: str,
        centroid_x: float,
        centroid_y: float,
        bbox_full: tuple[int, int, int, int],
        calibration: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        unit_key = self.unit_key
        primary_length_px = _finite(primary_length_px, 0.0)
        primary_width_px = _finite(primary_width_px, 0.0)
        aspect_ratio = primary_length_px / primary_width_px if primary_width_px > 0 else 0.0
        measurement = {
            "instance_id": int(instance_id),
            "class": class_name,
            "structure": base.get("structure", "object"),
            **base,
            "primary_length_method": primary_length_method,
            "width_method": width_method,
            "primary_length_px": round(primary_length_px, 2),
            f"primary_length_{unit_key}": round(primary_length_px * calibration, 2),
            "length_px": round(primary_length_px, 2),
            f"length_{unit_key}": round(primary_length_px * calibration, 2),
            "height_px": round(primary_length_px, 2),
            f"height_{unit_key}": round(primary_length_px * calibration, 2),
            "primary_width_px": round(primary_width_px, 2),
            f"primary_width_{unit_key}": round(primary_width_px * calibration, 2),
            "width_px": round(primary_width_px, 2),
            f"width_{unit_key}": round(primary_width_px * calibration, 2),
            "aspect_ratio": round(aspect_ratio, 2),
            "display_unit": self.unit_name,
            "centroid": {"x": int(round(centroid_x)), "y": int(round(centroid_y))},
            "bbox": [int(v) for v in bbox_full],
            f"calibration_{unit_key}_per_px": round(float(calibration), 6),
        }
        if extra:
            measurement.update(extra)
        return measurement

    def _analyze_mask(self, mask: np.ndarray, calibration: float, instance_id: int, class_name: str, offset_x: int, offset_y: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        raw_roi_mask = _ensure_binary01(mask)
        split_info = _estimate_body_and_appendage_masks(raw_roi_mask, self.min_area_px)
        full_mask = split_info.get("full_mask", raw_roi_mask).astype(np.uint8)
        body_mask = split_info.get("body_mask", _largest_component(raw_roi_mask)).astype(np.uint8)
        appendage_mask = split_info.get("appendage_mask", np.zeros_like(body_mask)).astype(np.uint8)

        if int(body_mask.sum()) < self.min_area_px:
            body_mask = _largest_component(raw_roi_mask)
        contour_info = contour_measurements(body_mask)
        if contour_info is None or contour_info["area_px2"] < self.min_area_px:
            return None, {}

        skel = skeletonize(body_mask > 0).astype(np.uint8)
        dist_transform = cv2.distanceTransform(body_mask.astype(np.uint8), cv2.DIST_L2, 5)
        pca_info = pca_axes(body_mask)
        ellipse_info = ellipse_axes(contour_info["contour"])
        skel_info = skeleton_stats(skel)
        selected_pipeline, decision = decide_pipeline(
            contour_info=contour_info,
            pca_info=pca_info,
            skeleton_info=skel_info,
            mode="auto",
            branchpoint_threshold=self.branchpoint_threshold,
            compact_aspect_threshold=self.compact_aspect_threshold,
            compact_solidity_threshold=self.compact_solidity_threshold,
            compact_circularity_threshold=self.compact_circularity_threshold,
        )

        body_aspect = _finite(ellipse_info.get("ellipse_aspect_ratio"), 0.0)
        if body_aspect <= 0 and pca_info is not None:
            body_aspect = _finite(pca_info.get("pca_aspect_ratio"), 1.0)
        body_circularity = _finite(contour_info.get("circularity"), 0.0)
        body_solidity = _finite(contour_info.get("solidity"), 0.0)
        body_endpoints = int(skel_info.get("num_endpoints", 0))
        body_branchpoints = int(skel_info.get("num_branchpoints", 0))

        meaningful_body_branching = (
            body_branchpoints >= self.branchpoint_threshold
            and body_endpoints >= 3
            and (body_solidity < 0.86 or body_aspect >= 2.3)
            and body_circularity < 0.55
        )

        measurement_shape_subtype = "compact_or_oval_body"
        if meaningful_body_branching:
            selected_pipeline = "branched_appendage"
            measurement_shape_subtype = "branched_body"
        elif body_aspect >= 2.8 and body_circularity < 0.45:
            selected_pipeline = "elongated_nonbranched"
            measurement_shape_subtype = "elongated_body"
        else:
            selected_pipeline = "compact_blob"
            measurement_shape_subtype = "round_or_oval_body" if body_aspect <= 2.8 else "irregular_compact_body"

        decision = dict(decision)
        decision["selected_pipeline_after_body_routing"] = selected_pipeline
        decision["body_routing"] = {
            "body_aspect_ratio": round(float(body_aspect), 4),
            "body_circularity": round(float(body_circularity), 4),
            "body_solidity": round(float(body_solidity), 4),
            "body_endpoints": body_endpoints,
            "body_branchpoints": body_branchpoints,
            "meaningful_body_branching": bool(meaningful_body_branching),
            "measurement_shape_subtype": measurement_shape_subtype,
            "routing_basis": "separated_body_mask_not_full_mask",
        }
        decision["decision_reason"] = (
            f"Body-aware routing selected {selected_pipeline} using the separated body mask "
            f"(AR={body_aspect:.2f}, circularity={body_circularity:.2f}, solidity={body_solidity:.2f})."
        )

        appendage_details, appendage_viz = _measure_split_appendages(
            appendage_mask=appendage_mask,
            body_mask=body_mask,
            calibration=calibration,
            unit_key=self.unit_key,
            min_length_px=max(6.0, min(18.0, self.min_appendage_length_px * 0.35)),
        )

        if appendage_details:
            decision = dict(decision)
            decision["decision_reason"] = (
                decision.get("decision_reason", "")
                + " Body/appendage split was applied; primary length and width are measured on the thick spore body only."
            ).strip()

        common = self._common_measurements(contour_info, pca_info, ellipse_info, skel_info, selected_pipeline, decision, calibration)

        full_bbox = cv2.boundingRect((full_mask * 255).astype(np.uint8))
        fx, fy, fw, fh = full_bbox
        if fw <= 0 or fh <= 0:
            x, y, bw, bh = cv2.boundingRect(contour_info["contour"])
            bbox_full = (int(x + offset_x), int(y + offset_y), int(x + bw + offset_x), int(y + bh + offset_y))
        else:
            bbox_full = (int(fx + offset_x), int(fy + offset_y), int(fx + fw + offset_x), int(fy + fh + offset_y))
        centroid_x_full = contour_info["centroid_x"] + offset_x
        centroid_y_full = contour_info["centroid_y"] + offset_y
        viz = {
            "mask": body_mask,
            "full_mask": full_mask,
            "appendage_mask": appendage_mask,
            "appendage_viz": appendage_viz,
            "contour": contour_info["contour"],
            "pca_info": pca_info,
            "ellipse_info": ellipse_info,
            "selected_pipeline": selected_pipeline,
            "body_split_info": split_info,
        }

        if selected_pipeline == "compact_blob":
            primary_length_px = _finite(ellipse_info.get("ellipse_major_axis_px"), 0.0)
            primary_width_px = _finite(ellipse_info.get("ellipse_minor_axis_px"), 0.0)
            if primary_length_px <= 0 or primary_width_px <= 0:
                primary_length_px = _finite(pca_info.get("pca_major_axis_px") if pca_info else 0.0, 0.0)
                primary_width_px = _finite(pca_info.get("pca_minor_axis_px") if pca_info else 0.0, 0.0)
            base = {**common, "structure": "oval_body" if measurement_shape_subtype == "round_or_oval_body" else "compact_body"}
            extra = {
                "measurement_shape_subtype": measurement_shape_subtype,
                "body_routing_aspect_ratio": round(float(body_aspect), 4),
                "body_routing_circularity": round(float(body_circularity), 4),
                "body_routing_solidity": round(float(body_solidity), 4),
                "mean_width_px": round(primary_width_px, 2),
                f"mean_width_{self.unit_key}": round(primary_width_px * calibration, 2),
                "median_width_px": round(primary_width_px, 2),
                f"median_width_{self.unit_key}": round(primary_width_px * calibration, 2),
                "branch_count": int(1 + len(appendage_details)) if appendage_details else 0,
                "appendage_count": int(len(appendage_details)),
                "appendage_details": appendage_details,
                "branch_details": appendage_details,
                "body_measurement_mask": "thick_body_only" if appendage_details else "full_body_mask",
                "body_split_applied": bool(split_info.get("body_split_applied", False)),
                "body_area_px": int(split_info.get("body_area_px", int(body_mask.sum()))),
                "appendage_area_px": int(split_info.get("appendage_area_px", int(appendage_mask.sum()))),
            }
            measurement = self._finalize_public_measurement(base, instance_id, class_name, primary_length_px, primary_width_px, "ellipse_major_axis", "ellipse_minor_axis", centroid_x_full, centroid_y_full, bbox_full, calibration, extra)
            return measurement, viz

        if selected_pipeline == "elongated_nonbranched":
            path = longest_path_in_component(skel)
            width_records, perp_widths, dt_widths = compute_width_profile(mask=body_mask, path=path, dist_transform=dist_transform, trim_fraction=0.08, tangent_window=self.tangent_window)
            width_stats = summarize_array(perp_widths)
            dt_stats = summarize_array(dt_widths)
            extended_info = compute_extended_centerline(mask=body_mask, path=path, tangent_window=max(4, self.tangent_window))
            primary_length_px = _finite(extended_info.get("extended_centerline_length_px"), 0.0)
            primary_width_px = width_stats["median"] or width_stats["mean"] or _finite(pca_info.get("pca_minor_axis_px") if pca_info else 0.0, 0.0)
            base = {**common, "structure": "elongated_body"}
            extra = {
                "measurement_shape_subtype": measurement_shape_subtype,
                "body_routing_aspect_ratio": round(float(body_aspect), 4),
                "body_routing_circularity": round(float(body_circularity), 4),
                "body_routing_solidity": round(float(body_solidity), 4),
                "centerline_length_px": round(_finite(extended_info.get("raw_centerline_length_px")), 2),
                f"centerline_length_{self.unit_key}": round(_finite(extended_info.get("raw_centerline_length_px")) * calibration, 2),
                "extended_centerline_length_px": round(primary_length_px, 2),
                f"extended_centerline_length_{self.unit_key}": round(primary_length_px * calibration, 2),
                "start_boundary_extension_px": round(_finite(extended_info.get("start_extension_px")), 2),
                "end_boundary_extension_px": round(_finite(extended_info.get("end_extension_px")), 2),
                "mean_width_px": round(width_stats["mean"], 2),
                f"mean_width_{self.unit_key}": round(width_stats["mean"] * calibration, 2),
                "median_width_px": round(width_stats["median"], 2),
                f"median_width_{self.unit_key}": round(width_stats["median"] * calibration, 2),
                "max_width_px": round(width_stats["max"], 2),
                f"max_width_{self.unit_key}": round(width_stats["max"] * calibration, 2),
                "min_width_px": round(width_stats["min"], 2),
                f"min_width_{self.unit_key}": round(width_stats["min"] * calibration, 2),
                "std_width_px": round(width_stats["std"], 2),
                f"std_width_{self.unit_key}": round(width_stats["std"] * calibration, 2),
                "n_width_samples": int(width_stats["n"]),
                "dt_mean_width_px": round(dt_stats["mean"], 2),
                "dt_median_width_px": round(dt_stats["median"], 2),
                "branch_count": int(1 + len(appendage_details)) if appendage_details else 0,
                "appendage_count": int(len(appendage_details)),
                "appendage_details": appendage_details,
                "branch_details": appendage_details,
                "body_measurement_mask": "thick_body_only" if appendage_details else "full_body_mask",
                "body_split_applied": bool(split_info.get("body_split_applied", False)),
                "body_area_px": int(split_info.get("body_area_px", int(body_mask.sum()))),
                "appendage_area_px": int(split_info.get("appendage_area_px", int(appendage_mask.sum()))),
            }
            viz.update({"path": path, "width_records": width_records, "extended_info": extended_info})
            measurement = self._finalize_public_measurement(base, instance_id, class_name, primary_length_px, primary_width_px, "extended_centerline", "perpendicular_width_profile", centroid_x_full, centroid_y_full, bbox_full, calibration, extra)
            return measurement, viz

        _, _, junction_zone, junction_center = collapse_junction_and_extract_branches(skel=skel, junction_radius=self.junction_radius, min_branch_pixels=self.min_branch_pixels)
        branch_measurements, main_idx = build_junction_to_endpoint_branches(
            skel=skel,
            mask=body_mask,
            junction_center=junction_center,
            junction_zone=junction_zone,
            dist_transform=dist_transform,
            min_branch_length_px=self.min_appendage_length_px,
            tangent_window=self.tangent_window,
            body_score_power=self.body_score_power,
        )
        if not branch_measurements or main_idx is None:
            path = longest_path_in_component(skel)
            extended_info = compute_extended_centerline(mask=body_mask, path=path, tangent_window=max(4, self.tangent_window))
            width_records, widths = compute_dt_width_records_for_path(path, dist_transform, trim_fraction=0.12, tangent_window=self.tangent_window)
            stats = summarize_array(widths)
            primary_length_px = _finite(extended_info.get("extended_centerline_length_px"), 0.0)
            primary_width_px = stats["median"] or stats["mean"] or _finite(pca_info.get("pca_minor_axis_px") if pca_info else 0.0, 0.0)
            base = {**common, "structure": "branched_fallback_body"}
            extra = {
                "measurement_shape_subtype": measurement_shape_subtype,
                "body_routing_aspect_ratio": round(float(body_aspect), 4),
                "body_routing_circularity": round(float(body_circularity), 4),
                "body_routing_solidity": round(float(body_solidity), 4),
                "extended_centerline_length_px": round(primary_length_px, 2),
                f"extended_centerline_length_{self.unit_key}": round(primary_length_px * calibration, 2),
                "mean_width_px": round(stats["mean"], 2),
                f"mean_width_{self.unit_key}": round(stats["mean"] * calibration, 2),
                "median_width_px": round(stats["median"], 2),
                f"median_width_{self.unit_key}": round(stats["median"] * calibration, 2),
                "branch_count": int(1 + len(appendage_details)) if appendage_details else 0,
                "appendage_count": int(len(appendage_details)),
                "appendage_details": appendage_details,
                "branch_details": appendage_details,
                "body_measurement_mask": "thick_body_only" if appendage_details else "full_body_mask",
                "body_split_applied": bool(split_info.get("body_split_applied", False)),
                "body_area_px": int(split_info.get("body_area_px", int(body_mask.sum()))),
                "appendage_area_px": int(split_info.get("appendage_area_px", int(appendage_mask.sum()))),
            }
            viz.update({"junction_zone": junction_zone, "junction_center": junction_center, "path": path, "width_records": width_records, "extended_info": extended_info})
            measurement = self._finalize_public_measurement(base, instance_id, class_name, primary_length_px, primary_width_px, "extended_centerline_fallback", "distance_transform_local_thickness", centroid_x_full, centroid_y_full, bbox_full, calibration, extra)
            return measurement, viz

        main_body = branch_measurements[main_idx]
        primary_length_px = _finite(main_body.get("junction_to_tip_length_px", main_body.get("length_px")), 0.0)
        primary_width_px = _finite(main_body.get("median_width_px"), 0.0) or _finite(main_body.get("mean_width_px"), 0.0)
        branch_details = []
        for i, b in enumerate(branch_measurements):
            structure = "main_body" if i == main_idx else f"appendage_{i}"
            branch_details.append(_branch_public_dict(b, structure, i + 1, calibration, self.unit_key))
        if appendage_details:
            branch_details.extend(appendage_details)
        base = {**common, "structure": "main_body"}
        extra = {
            "measurement_shape_subtype": measurement_shape_subtype,
            "body_routing_aspect_ratio": round(float(body_aspect), 4),
            "body_routing_circularity": round(float(body_circularity), 4),
            "body_routing_solidity": round(float(body_solidity), 4),
            "branch_count": int(len(branch_measurements) + len(appendage_details)),
            "appendage_count": int(max(0, len(branch_measurements) - 1) + len(appendage_details)),
            "appendage_details": appendage_details,
            "body_measurement_mask": "thick_body_only" if appendage_details else "body_mask",
            "body_split_applied": bool(split_info.get("body_split_applied", False)),
            "body_area_px": int(split_info.get("body_area_px", int(body_mask.sum()))),
            "appendage_area_px": int(split_info.get("appendage_area_px", int(appendage_mask.sum()))),
            "main_body_length_px": round(primary_length_px, 2),
            f"main_body_length_{self.unit_key}": round(primary_length_px * calibration, 2),
            "main_body_mean_width_px": round(_finite(main_body.get("mean_width_px")), 2),
            f"main_body_mean_width_{self.unit_key}": round(_finite(main_body.get("mean_width_px")) * calibration, 2),
            "main_body_median_width_px": round(_finite(main_body.get("median_width_px")), 2),
            f"main_body_median_width_{self.unit_key}": round(_finite(main_body.get("median_width_px")) * calibration, 2),
            "mean_width_px": round(_finite(main_body.get("mean_width_px")), 2),
            f"mean_width_{self.unit_key}": round(_finite(main_body.get("mean_width_px")) * calibration, 2),
            "median_width_px": round(_finite(main_body.get("median_width_px")), 2),
            f"median_width_{self.unit_key}": round(_finite(main_body.get("median_width_px")) * calibration, 2),
            "max_width_px": round(_finite(main_body.get("max_width_px")), 2),
            f"max_width_{self.unit_key}": round(_finite(main_body.get("max_width_px")) * calibration, 2),
            "min_width_px": round(_finite(main_body.get("min_width_px")), 2),
            f"min_width_{self.unit_key}": round(_finite(main_body.get("min_width_px")) * calibration, 2),
            "std_width_px": round(_finite(main_body.get("std_width_px")), 2),
            f"std_width_{self.unit_key}": round(_finite(main_body.get("std_width_px")) * calibration, 2),
            "n_width_samples": int(main_body.get("n_width_samples", 0) or 0),
            "junction_to_tip_length_px": round(primary_length_px, 2),
            f"junction_to_tip_length_{self.unit_key}": round(primary_length_px * calibration, 2),
            "junction_gap_px": _round_or_none(main_body.get("junction_gap_px")),
            "distal_extension_px": _round_or_none(main_body.get("distal_extension_px")),
            "width_method": main_body.get("width_method", "distance_transform_local_thickness"),
            "branch_details": branch_details,
        }
        viz.update({"junction_zone": junction_zone, "junction_center": junction_center, "branch_measurements": branch_measurements, "main_idx": main_idx})
        measurement = self._finalize_public_measurement(base, instance_id, class_name, primary_length_px, primary_width_px, "junction_to_endpoint_main_body", "distance_transform_local_thickness", centroid_x_full, centroid_y_full, bbox_full, calibration, extra)
        return measurement, viz

    def _draw_viz(self, full_annotated_image: np.ndarray, roi_binary_mask: np.ndarray, viz: dict, measurement: dict, offset_x: int, offset_y: int, fill_color: tuple[int, int, int]) -> None:
        contour = viz.get("contour")
        selected_pipeline = viz.get("selected_pipeline")
        self._draw_mask_overlay(full_annotated_image, roi_binary_mask, offset_x, offset_y, fill_color, self.overlay_alpha)
        if contour is not None:
            cv2.drawContours(full_annotated_image, [contour + np.array([[offset_x, offset_y]])], -1, (255, 255, 255), 1)

        for av in viz.get("appendage_viz", []) or []:
            poly = av.get("polyline_xy")
            if poly:
                self._draw_polyline(full_annotated_image, poly, offset_x, offset_y, (0, 165, 255), 2)

        if selected_pipeline == "compact_blob":
            pca_info = viz.get("pca_info")
            ellipse_info = viz.get("ellipse_info") or {}
            if pca_info is not None:
                p1, p2 = pca_info["major_line"]
                q1, q2 = pca_info["minor_line"]
                self._draw_line(full_annotated_image, (p1[0] + offset_x, p1[1] + offset_y), (p2[0] + offset_x, p2[1] + offset_y), (255, 255, 0), 2)
                self._draw_line(full_annotated_image, (q1[0] + offset_x, q1[1] + offset_y), (q2[0] + offset_x, q2[1] + offset_y), (255, 0, 255), 2)
            if ellipse_info.get("ellipse") is not None:
                (cx, cy), axes, angle = ellipse_info["ellipse"]
                cv2.ellipse(full_annotated_image, ((cx + offset_x, cy + offset_y), axes, angle), (0, 255, 255), 1)

        elif selected_pipeline == "elongated_nonbranched":
            ext = viz.get("extended_info")
            if ext and len(ext.get("polyline_xy", [])) >= 2:
                self._draw_polyline(full_annotated_image, ext["polyline_xy"], offset_x, offset_y, (255, 255, 0), 2)
                for key in ["start_boundary", "end_boundary"]:
                    p = ext.get(key)
                    if p is not None:
                        cv2.circle(full_annotated_image, (int(round(p[0] + offset_x)), int(round(p[1] + offset_y))), 3, (0, 0, 255), -1)
            for rec in representative_width_records(viz.get("width_records", []), max_lines=3):
                self._draw_width_record(full_annotated_image, rec, offset_x, offset_y, color=(255, 0, 255), thickness=1)

        else:
            junction_zone = viz.get("junction_zone")
            if junction_zone is not None and np.any(junction_zone):
                zone = junction_zone > 0
                y1, y2 = offset_y, min(full_annotated_image.shape[0], offset_y + zone.shape[0])
                x1, x2 = offset_x, min(full_annotated_image.shape[1], offset_x + zone.shape[1])
                z = zone[: y2 - y1, : x2 - x1]
                roi = full_annotated_image[y1:y2, x1:x2]
                roi[z] = (255, 0, 0)
            branches = viz.get("branch_measurements", [])
            main_idx = viz.get("main_idx")
            appendage_colors = [(0, 255, 255), (255, 0, 255), (0, 165, 255), (255, 120, 0), (0, 255, 120), (180, 180, 180)]
            for i, b in enumerate(branches):
                if i == main_idx:
                    continue
                color = appendage_colors[i % len(appendage_colors)]
                poly = b.get("junction_connected_polyline_xy") or b.get("extended_info", {}).get("polyline_xy")
                if poly:
                    self._draw_polyline(full_annotated_image, poly, offset_x, offset_y, color, 2)
            if main_idx is not None and 0 <= main_idx < len(branches):
                body = branches[main_idx]
                ext = body.get("extended_info", {})
                poly = ext.get("polyline_xy") or body.get("junction_connected_polyline_xy")
                if poly:
                    self._draw_polyline(full_annotated_image, poly, offset_x, offset_y, (255, 255, 0), 2)
                    for key in ["start_boundary", "end_boundary", "junction_point", "distal_boundary"]:
                        p = ext.get(key)
                        if p is not None:
                            cv2.circle(full_annotated_image, (int(round(p[0] + offset_x)), int(round(p[1] + offset_y))), 3, (0, 0, 255), -1)
                for rec in representative_width_records(body.get("width_records", []), max_lines=3):
                    self._draw_width_record(full_annotated_image, rec, offset_x, offset_y, color=(255, 0, 255), thickness=1)
            junction_center = viz.get("junction_center")
            if junction_center is not None:
                jy, jx = junction_center
                cv2.circle(full_annotated_image, (int(round(jx + offset_x)), int(round(jy + offset_y))), 4, (255, 255, 255), -1)
                cv2.circle(full_annotated_image, (int(round(jx + offset_x)), int(round(jy + offset_y))), 2, (255, 0, 0), -1)

        bbox = measurement.get("bbox") or [offset_x, offset_y, offset_x + roi_binary_mask.shape[1], offset_y + roi_binary_mask.shape[0]]
        if self.draw_bbox:
            cv2.rectangle(full_annotated_image, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), fill_color, 1)
        centroid = measurement.get("centroid", {})
        if centroid:
            cv2.circle(full_annotated_image, (int(centroid.get("x", 0)), int(centroid.get("y", 0))), 3, (0, 0, 255), -1)
        label = f"#{measurement.get('instance_id')} {measurement.get('class')} | L:{measurement.get(f'length_{self.unit_key}', 0):.1f}{self.unit_key} W:{measurement.get(f'width_{self.unit_key}', 0):.1f}{self.unit_key}"
        if measurement.get("appendage_count", 0):
            label += f" A:{measurement.get('appendage_count')}"
        label_x, label_y = self._label_position(tuple(int(v) for v in bbox), full_annotated_image.shape)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.rectangle(full_annotated_image, (label_x - 2, label_y - th - 4), (min(full_annotated_image.shape[1] - 1, label_x + tw + 2), label_y + baseline), fill_color, -1)
        cv2.putText(full_annotated_image, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1, cv2.LINE_AA)

    def measure_and_draw(
        self,
        full_annotated_image: np.ndarray,
        roi_binary_mask: np.ndarray,
        class_name: str,
        instance_id: int,
        offset_x: int,
        offset_y: int,
        image_width_px: int,
        scale_bar_um: float,
        draw_color: tuple[int, int, int] = (255, 255, 255),
        fill_color: tuple[int, int, int] = (0, 200, 255),
    ) -> dict | None:
        calibration = compute_calibration(image_width_px, scale_bar_um)
        mask = _ensure_binary01(roi_binary_mask)
        if int(mask.sum()) < self.min_area_px:
            return None
        measurement, viz = self._analyze_mask(mask, calibration, instance_id, class_name, offset_x, offset_y)
        if measurement is None:
            return None
        self._draw_viz(full_annotated_image, mask, viz, measurement, offset_x, offset_y, fill_color)
        return measurement
