"""
YOLO Detector Module
Handles YOLOv8 inference for P&ID symbol detection
"""

from __future__ import annotations
from ultralytics import YOLO
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import torch

from .utils import validate_bbox, validate_confidence

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_device(preferred: Optional[str] = None) -> str:
    """
    Decide best runtime device.
    Priority:
      1) explicit preferred (if available)
      2) CUDA
      3) MPS (Apple Silicon)
      4) CPU
    """
    pref = (preferred or "").lower().strip()
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda"
    if pref == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    if pref == "cpu":
        return "cpu"

    # Auto
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YOLODetector:
    """
    YOLO-based P&ID symbol detector.
    Handles model loading, inference, and result processing.
    """

    # Class names from your data.yaml (ensure order matches training)
    CLASS_NAMES = [
        'Gate_Valve',
        'Ball_Valve',
        'Globe_valve_NO',
        'Gate_valve_NO',
        'Butterfly_valve',
        'Plug valve',
        'Check_valve',
        'Diaphragm_valve',
        'Needle_valve',
        'Half_Filled_Gate_Valve',
        'Gate_Valve_NC',
        'Globle_valve_NC',
        'Control_Valve',
        'Rotary_Valve',
        'Ball_valve_NC',
        'Paddle_blind',
        'Spectacle_blind_Closed',
        'Spectacle_blind_Open',
        'Reducer',
        'Flange_or_Nozzle',
        'Rupture_disk',
        'Pipe_Insulation_or_Tracing',
        'Flow_Arrow',
        'sight_glass',
        'Instrument_Field',
        'Instrument_Panel',
        'Instrument_Aux_Panel',
        'box'
    ]

    # Instrument-related classes (circles/bubbles that contain tags)
    INSTRUMENT_CLASSES = [
        'Instrument_Field',
        'Instrument_Panel',
        'Instrument_Aux_Panel'
    ]

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.05,
        iou_threshold: float = 0.35,
        device: Optional[str] = None  # 'cuda' | 'mps' | 'cpu' | None(auto)
    ):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to trained YOLO model (.pt file)
            conf_threshold: Confidence threshold for detections (0-1)
            iou_threshold: IoU threshold for NMS
            device: Preferred device ('cuda', 'cpu', or 'mps'), or None for auto
        """
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = _resolve_device(device)
        self.model = None

        # Load model
        self._load_model()

    def _load_model(self) -> None:
        """Load YOLO model from file."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        try:
            logger.info(f"Loading YOLO model from {self.model_path}")
            self.model = YOLO(str(self.model_path))

            # Try moving the model to device (some backends ignore this; safe to try)
            try:
                self.model.to(self.device)
            except Exception:
                pass

            logger.info(f"Model loaded on device: {self.device}")
            logger.info(f"Detector knows {len(self.CLASS_NAMES)} classes (ensure order matches training)")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def detect(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Run YOLO detection on an image.

        Args:
            image: Input image as numpy array (RGB)
            conf_threshold: Override default confidence threshold
            iou_threshold: Override default IoU threshold

        Returns:
            List of detections with format:
            [
                {
                    'class_id': 24,
                    'class_name': 'Instrument_Field',
                    'bbox': [x1, y1, x2, y2],
                    'confidence': 0.92,
                    'is_instrument': True
                }
            ]
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        conf = conf_threshold if conf_threshold is not None else self.conf_threshold
        iou = iou_threshold if iou_threshold is not None else self.iou_threshold

        try:
            results = self.model.predict(
                image,
                conf=conf,
                iou=iou,
                verbose=False,
                device=self.device  # <-- critical on macOS
            )

            detections = self._parse_results(results[0])
            logger.info(f"Detected {len(detections)} symbols")
            return detections

        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return []

    def _parse_results(self, result) -> List[Dict[str, Any]]:
        """
        Parse YOLO results into structured format.
        """
        detections: List[Dict[str, Any]] = []

        if getattr(result, "boxes", None) is None or len(result.boxes) == 0:
            return detections

        # Guard against tensors without .cpu() on some backends
        def _to_np(x):
            try:
                return x.cpu().numpy()
            except Exception:
                try:
                    return x.numpy()
                except Exception:
                    return np.asarray(x)

        boxes = _to_np(result.boxes.xyxy)   # [x1, y1, x2, y2]
        confidences = _to_np(result.boxes.conf)
        class_ids = _to_np(result.boxes.cls).astype(int)

        for i in range(len(boxes)):
            bbox = boxes[i].tolist()
            conf = float(confidences[i])
            class_id = int(class_ids[i])

            if not validate_bbox(bbox) or not validate_confidence(conf):
                continue

            # Map class id → name
            if 0 <= class_id < len(self.CLASS_NAMES):
                class_name = self.CLASS_NAMES[class_id]
            else:
                logger.warning(f"Unknown class ID: {class_id}")
                class_name = f"unknown_{class_id}"

            is_instrument = class_name in self.INSTRUMENT_CLASSES

            detections.append({
                'class_id': class_id,
                'class_name': class_name,
                'bbox': bbox,
                'confidence': conf,
                'is_instrument': is_instrument
            })

        return detections

    def detect_batch(
        self,
        images: List[np.ndarray],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None
    ) -> List[List[Dict[str, Any]]]:
        """Run YOLO detection on multiple images."""
        all_detections: List[List[Dict[str, Any]]] = []
        for i, image in enumerate(images):
            logger.info(f"Processing image {i+1}/{len(images)}")
            all_detections.append(self.detect(image, conf_threshold, iou_threshold))
        return all_detections

    def get_instruments_only(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter detections to only include instrument symbols."""
        return [d for d in detections if d['is_instrument']]

    def get_valves_only(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter detections to only include valves."""
        valve_keywords = ['valve', 'Valve']
        return [d for d in detections if any(k in d['class_name'] for k in valve_keywords)]

    def filter_by_class(self, detections: List[Dict[str, Any]], class_names: List[str]) -> List[Dict[str, Any]]:
        """Filter detections by specific class names."""
        return [d for d in detections if d['class_name'] in class_names]

    def filter_by_confidence(self, detections: List[Dict[str, Any]], min_confidence: float) -> List[Dict[str, Any]]:
        """Filter detections by minimum confidence."""
        return [d for d in detections if d['confidence'] >= min_confidence]

    def get_detection_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, int]:
        """Get summary of detections by class."""
        summary: Dict[str, int] = {}
        for det in detections:
            summary[det['class_name']] = summary.get(det['class_name'], 0) + 1
        return dict(sorted(summary.items()))

    def visualize_detections(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        show_labels: bool = True,
        show_conf: bool = True
    ) -> np.ndarray:
        """Draw detections on image for visualization."""
        import cv2
        vis_image = image.copy()

        # Deterministic color map
        rng = np.random.default_rng(42)
        colors = {cn: tuple(int(v) for v in rng.integers(0, 255, size=3)) for cn in self.CLASS_NAMES}

        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            class_name = det['class_name']
            conf = det['confidence']
            color = colors.get(class_name, (0, 255, 0))

            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            if show_labels:
                label = f"{class_name} {conf:.2f}" if show_conf else class_name
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(vis_image, (x1, y1 - h - 8), (x1 + w + 2, y1), color, -1)
                cv2.putText(vis_image, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return vis_image


# ==================== HELPER FUNCTIONS ====================

def load_detector(
    model_path: str,
    conf_threshold: float = 0.5,
    device: Optional[str] = None
) -> YOLODetector:
    """Load YOLO detector with default settings."""
    return YOLODetector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        device=device  # None -> auto (prefers cuda, then mps, then cpu)
    )


def detect_symbols_in_image(
    image: np.ndarray,
    model_path: str,
    conf_threshold: float = 0.5,
    device: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Convenience function to detect symbols in a single image."""
    detector = load_detector(model_path, conf_threshold, device=device)
    return detector.detect(image)
