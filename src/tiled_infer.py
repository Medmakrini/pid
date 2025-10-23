# src/tiled_infer.py
from __future__ import annotations
from typing import List, Dict, Any, Iterable, Tuple
import numpy as np

def _tile_origins(W: int, H: int, patch: int, stride: int) -> Iterable[Tuple[int, int]]:
    xs = list(range(0, max(1, W - patch + 1), stride))
    ys = list(range(0, max(1, H - patch + 1), stride))
    if xs[-1] != W - patch: xs.append(max(0, W - patch))
    if ys[-1] != H - patch: ys.append(max(0, H - patch))
    for y in ys:
        for x in xs:
            yield x, y

def _clip_box(b, w, h):
    x1, y1, x2, y2 = b
    return [max(0, min(x1, w-1)), max(0, min(y1, h-1)), max(0, min(x2, w-1)), max(0, min(y2, h-1))]

def _iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, x2-x1), max(0.0, y2-y1)
    inter = iw*ih
    if inter <= 0: return 0.0
    area_a = max(0.0, ax2-ax1) * max(0.0, ay2-ay1)
    area_b = max(0.0, bx2-bx1) * max(0.0, by2-by1)
    denom = area_a + area_b - inter
    return inter/denom if denom > 0 else 0.0

def _nms_classwise(dets: List[Dict[str, Any]], iou_thr: float) -> List[Dict[str, Any]]:
    if not dets: return []
    out: List[Dict[str, Any]] = []
    by_cls: Dict[str, List[Dict[str, Any]]] = {}
    for d in dets:
        by_cls.setdefault(d.get("class_name","unk"), []).append(d)
    for items in by_cls.values():
        items.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
        keep, suppressed = [], [False]*len(items)
        for i in range(len(items)):
            if suppressed[i]: continue
            keep.append(items[i]); bi = items[i]["bbox"]
            for j in range(i+1, len(items)):
                if suppressed[j]: continue
                if _iou_xyxy(bi, items[j]["bbox"]) >= iou_thr:
                    suppressed[j] = True
        out.extend(keep)
    return out

def run_yolo_tiled(
    image_rgb: np.ndarray,
    detector,
    patch: int,
    stride: int,
    conf: float,
    iou: float,
    merge_iou: float,
) -> List[Dict[str, Any]]:
    H, W = image_rgb.shape[:2]
    merged: List[Dict[str, Any]] = []
    for x0, y0 in _tile_origins(W, H, patch, stride):
        x1, y1 = min(x0+patch, W), min(y0+patch, H)
        crop = image_rgb[y0:y1, x0:x1, :]
        if crop.size == 0: continue
        dets = detector.detect(crop, conf_threshold=conf, iou_threshold=iou)
        for d in dets:
            x1b, y1b, x2b, y2b = d["bbox"]
            outd = dict(d)
            outd["bbox"] = [x1b+x0, y1b+y0, x2b+x0, y2b+y0]
            merged.append(outd)
    for d in merged:
        d["bbox"] = _clip_box(d["bbox"], W, H)
    return _nms_classwise(merged, merge_iou)
