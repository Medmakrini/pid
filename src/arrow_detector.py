"""
Arrow Detector Module (improved)
Detects flow arrows using OpenCV:
  1) robust triangle-head detection (approxPolyDP + convex hull checks)
  2) associate heads to nearest line segments (HoughLinesP)
  3) fallback "block-arrow" detection for wide arrows

All outputs are image-pixel coordinates (x1,y1,x2,y2).
"""

from __future__ import annotations
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import math
import logging

from .utils import validate_bbox, calculate_iou

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _clip_box(b, w, h):
    x1, y1, x2, y2 = b
    return [
        float(max(0, min(x1, w - 1))),
        float(max(0, min(y1, h - 1))),
        float(max(0, min(x2, w - 1))),
        float(max(0, min(y2, h - 1))),
    ]


class ArrowDetector:
    """
    OpenCV-based arrow detector for P&ID diagrams.
    """

    def __init__(
        self,
        # scale-aware knobs
        min_head_px: int = 8,          # ~ triangle head min size in px (will be scaled)
        max_head_px: int = 80,         # ~ triangle head max size in px (scaled)
        min_line_len_px: int = 60,     # minimum leader length (scaled)
        line_gap_px: int = 10,         # max gap for Hough segments (scaled)
        head_line_link_radius: int = 24,  # search radius to link a line to head (scaled)

        # block arrows (fat)
        min_block_w: int = 80,         # min width for block arrows (scaled)
        min_block_aspect: float = 2.2, # width/height
        max_block_aspect: float = 18.0,

        confidence: float = 0.90,
    ):
        self.min_head_px = min_head_px
        self.max_head_px = max_head_px
        self.min_line_len_px = min_line_len_px
        self.line_gap_px = line_gap_px
        self.head_line_link_radius = head_line_link_radius

        self.min_block_w = min_block_w
        self.min_block_aspect = min_block_aspect
        self.max_block_aspect = max_block_aspect

        self.confidence = confidence

    # -------- public API --------
    def detect(
        self,
        image: np.ndarray,
        existing_detections: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect arrows in image using OpenCV (image in RGB or BGR).
        """
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image[...,0].mean() != image[...,2].mean() else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        H, W = gray.shape[:2]

        # scale knobs to image size (so it works for 150–600 DPI renderings)
        scale = max(1.0, min(W, H) / 1200.0)  # 1200px side ~ baseline
        min_head = int(self.min_head_px * scale)
        max_head = int(self.max_head_px * scale)
        min_len  = int(self.min_line_len_px * scale)
        gap      = int(self.line_gap_px * scale)
        link_r   = int(self.head_line_link_radius * scale)
        min_block_w = int(self.min_block_w * scale)

        # 1) Preprocess – thin-structure friendly
        blur = cv2.GaussianBlur(gray, (3,3), 0)
        # Adaptive threshold keeps thin leaders; invert to white-on-black
        thr = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 10
        )

        # a bit of thinning to clean noisy edges
        thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)), iterations=1)

        # 2) detect triangular heads
        heads = self._find_triangle_heads(thr, min_head, max_head)
        # 3) detect candidate leader lines
        lines = self._find_lines(thr, min_len, gap)

        # 4) associate each head with the closest line tip heading into it
        line_arrows = self._link_heads_to_lines(heads, lines, link_r, W, H)

        # 5) detect large block arrows (rectangle + wedge)
        block_arrows = self._detect_block_arrows(gray, thr, min_block_w)

        all_arrows = line_arrows + block_arrows

        # 6) deduplicate vs YOLO if provided
        if existing_detections:
            all_arrows = self._remove_duplicates(all_arrows, existing_detections, iou_threshold=0.45)

        logger.info(f"Detected {len(all_arrows)} arrows (OpenCV)")
        return all_arrows

    # -------- internals --------

    def _find_triangle_heads(self, bin_inv: np.ndarray, min_px: int, max_px: int) -> List[Tuple[np.ndarray, Tuple[int,int,int,int]]]:
        """
        Find ~triangular contours (arrow heads) on a binary inverted image.
        Returns list of (contour, bbox).
        """
        contours, _ = cv2.findContours(bin_inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        heads: List[Tuple[np.ndarray, Tuple[int,int,int,int]]] = []

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_px or h < min_px or w > max_px*2 or h > max_px*2:
                continue

            area = cv2.contourArea(c)
            if area < (min_px*min_px*0.2):  # reject tiny noise
                continue

            # polygon approximation
            eps = 0.06 * cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, eps, True)

            if len(approx) == 3:
                # Check triangular "quality": hull similarity & acute angle
                hull = cv2.convexHull(c)
                hull_area = cv2.contourArea(hull) + 1e-6
                solidity = float(area) / hull_area
                if solidity < 0.85:  # triangle should be compact
                    continue

                # acute apex angle helps filter random triangles from text
                if not self._has_acute_vertex(approx, max_angle_deg=70):
                    continue

                heads.append((approx, (x, y, w, h)))

        return heads

    def _has_acute_vertex(self, tri: np.ndarray, max_angle_deg=70) -> bool:
        pts = [tuple(p[0]) for p in tri]
        # compute all three internal angles
        def angle(a, b, c):
            v1 = np.array(a) - np.array(b)
            v2 = np.array(c) - np.array(b)
            cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            ang = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
            return ang
        angs = [angle(pts[(i+1)%3], pts[i], pts[(i+2)%3]) for i in range(3)]
        return min(angs) <= max_angle_deg

    def _find_lines(self, bin_inv: np.ndarray, min_len: int, max_gap: int) -> List[Tuple[int,int,int,int]]:
        """
        Probabilistic Hough for thin leader lines.
        Returns list of line segments (x1,y1,x2,y2).
        """
        edges = cv2.Canny(bin_inv, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi/180, threshold=60,
            minLineLength=int(min_len), maxLineGap=int(max_gap)
        )
        out: List[Tuple[int,int,int,int]] = []
        if lines is not None:
            for l in lines:
                x1,y1,x2,y2 = [int(v) for v in l[0]]
                out.append((x1,y1,x2,y2))
        return out

    def _line_endpoints(self, line: Tuple[int,int,int,int]) -> Tuple[Tuple[int,int], Tuple[int,int]]:
        x1,y1,x2,y2 = line
        return (x1,y1), (x2,y2)

    def _link_heads_to_lines(
        self,
        heads: List[Tuple[np.ndarray, Tuple[int,int,int,int]]],
        lines: List[Tuple[int,int,int,int]],
        radius: int, W: int, H: int
    ) -> List[Dict[str,Any]]:
        """
        Create arrow bbox from a triangle head and the closest line endpoint within `radius`.
        """
        results: List[Dict[str,Any]] = []

        # precompute line endpoints
        endpoints = []
        for ln in lines:
            p1, p2 = self._line_endpoints(ln)
            endpoints.append((ln, p1))
            endpoints.append((ln, p2))

        for approx, (x,y,w,h) in heads:
            head_center = tuple(np.mean(approx.reshape(-1,2), axis=0).astype(int))
            best = None
            best_d = 1e9
            for ln, pt in endpoints:
                d = math.hypot(pt[0]-head_center[0], pt[1]-head_center[1])
                if d < best_d and d <= radius:
                    best = (ln, pt)
                    best_d = d

            if best is None:
                # triangle without an attached line -> still mark small head box
                x1,y1,x2,y2 = x, y, x+w, y+h
                bbox = _clip_box((x1,y1,x2,y2), W, H)
                if validate_bbox(bbox):
                    results.append({
                        'class_name': 'arrow_line',
                        'bbox': bbox,
                        'confidence': self.confidence - 0.15,
                        'method': 'opencv',
                        'is_instrument': False
                    })
                continue

            ln, pt = best
            # build a bbox combining head and a short segment of the line near the head
            # take 20px (scaled by radius) along the line towards the head center
            x1,y1,x2,y2 = ln
            # choose the endpoint closer to the head and create a short expanded box
            end = pt
            pad = max(4, int(radius * 0.45))
            x_min = min(x, end[0]) - pad
            y_min = min(y, end[1]) - pad
            x_max = max(x + w, end[0]) + pad
            y_max = max(y + h, end[1]) + pad

            bbox = _clip_box((x_min,y_min,x_max,y_max), W, H)
            if validate_bbox(bbox):
                results.append({
                    'class_name': 'arrow_line',
                    'bbox': bbox,
                    'confidence': self.confidence,
                    'method': 'opencv',
                    'is_instrument': False
                })

        return results

    def _detect_block_arrows(self, gray: np.ndarray, bin_inv: np.ndarray, min_w: int) -> List[Dict[str,Any]]:
        """
        Detect block/solid arrows (fat rectangle body + wedge head).
        Returns list of detections with class 'arrow_block'.
        """
        contours, _ = cv2.findContours(bin_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Dict[str,Any]] = []

        H, W = gray.shape[:2]
        for c in contours:
            x,y,w,h = cv2.boundingRect(c)
            if w < min_w or h < 10:
                continue

            aspect = w / float(h)
            if not (self.min_block_aspect <= aspect <= self.max_block_aspect):
                continue

            # mask the region and look for a wedge at one end
            region = bin_inv[y:y+h, x:x+w]
            # split left/right 20% to find head
            k = max(1, int(0.2 * w))
            left = region[:, :k]
            right = region[:, -k:]

            def has_wedge(patch):
                cnts, _ = cv2.findContours(patch, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for cc in cnts:
                    if cv2.contourArea(cc) < 12: 
                        continue
                    eps = 0.05 * cv2.arcLength(cc, True)
                    approx = cv2.approxPolyDP(cc, eps, True)
                    if len(approx) == 3:
                        return True
                return False

            if has_wedge(left) or has_wedge(right):
                bbox = _clip_box((x, y, x+w, y+h), W, H)
                if validate_bbox(bbox):
                    dets.append({
                        'class_name': 'arrow_block',
                        'bbox': bbox,
                        'confidence': self.confidence - 0.05,
                        'method': 'opencv',
                        'is_instrument': False
                    })
        return dets

    def _remove_duplicates(
        self,
        arrows: List[Dict[str, Any]],
        existing_detections: List[Dict[str, Any]],
        iou_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        filtered = []
        for ar in arrows:
            dup = False
            for ex in existing_detections:
                try:
                    iou = calculate_iou(ar['bbox'], ex['bbox'])
                except Exception:
                    continue
                if iou >= iou_threshold:
                    dup = True
                    break
            if not dup:
                filtered.append(ar)
        removed = len(arrows) - len(filtered)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate arrows (IOU>{iou_threshold})")
        return filtered


# -------- convenience + merge helpers --------

def detect_arrows_in_image(
    image: np.ndarray,
    existing_detections: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    det = ArrowDetector()
    return det.detect(image, existing_detections)


def merge_yolo_and_arrow_detections(
    yolo_detections: List[Dict[str, Any]],
    arrow_detections: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, d in enumerate(yolo_detections):
        d = dict(d)
        d['id'] = d.get('id', f"yolo_{i}")
        out.append(d)
    for i, d in enumerate(arrow_detections):
        d = dict(d)
        d['id'] = d.get('id', f"arrow_{i}")
        out.append(d)
    logger.info(f"Merged {len(yolo_detections)} YOLO + {len(arrow_detections)} arrow detections")
    return out


def filter_flow_arrows_only(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    arrow_keywords = ('arrow', 'Arrow', 'flow', 'Flow')
    keep = []
    for d in detections:
        name = d.get('class_name', '')
        if any(k in name for k in arrow_keywords):
            keep.append(d)
    return keep
