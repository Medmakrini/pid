"""
Utility functions for PID Symbol & Text Analyzer
Provides helper functions for coordinate transformations, bbox operations, and text processing
"""

import re
import json
import hashlib
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np


# ==================== COORDINATE TRANSFORMATIONS ====================

def image_to_pdf_coords(
    bbox: List[float],
    image_size: Tuple[int, int],
    pdf_size: Tuple[float, float]
) -> List[float]:
    """
    Convert bounding box coordinates from image space to PDF space.
    
    Args:
        bbox: [x1, y1, x2, y2] in image coordinates
        image_size: (width, height) of the image
        pdf_size: (width, height) of the PDF page
    
    Returns:
        [x1, y1, x2, y2] in PDF coordinates
    """
    img_w, img_h = image_size
    pdf_w, pdf_h = pdf_size
    
    # Calculate scaling factors
    scale_x = pdf_w / img_w
    scale_y = pdf_h / img_h
    
    # Transform coordinates
    x1, y1, x2, y2 = bbox
    pdf_bbox = [
        x1 * scale_x,
        y1 * scale_y,
        x2 * scale_x,
        y2 * scale_y
    ]
    
    return pdf_bbox


def pdf_to_image_coords(
    bbox: List[float],
    pdf_size: Tuple[float, float],
    image_size: Tuple[int, int]
) -> List[float]:
    """
    Convert bounding box coordinates from PDF space to image space.
    
    Args:
        bbox: [x1, y1, x2, y2] in PDF coordinates
        pdf_size: (width, height) of the PDF page
        image_size: (width, height) of the image
    
    Returns:
        [x1, y1, x2, y2] in image coordinates
    """
    pdf_w, pdf_h = pdf_size
    img_w, img_h = image_size
    
    # Calculate scaling factors
    scale_x = img_w / pdf_w
    scale_y = img_h / pdf_h
    
    # Transform coordinates
    x1, y1, x2, y2 = bbox
    img_bbox = [
        x1 * scale_x,
        y1 * scale_y,
        x2 * scale_x,
        y2 * scale_y
    ]
    
    return img_bbox


# ==================== BOUNDING BOX OPERATIONS ====================

def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        IoU score (0.0 to 1.0)
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection area
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union area
    bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = bbox1_area + bbox2_area - intersection_area
    
    if union_area == 0:
        return 0.0
    
    return intersection_area / union_area


def calculate_overlap_percentage(bbox1: List[float], bbox2: List[float]) -> float:
    """
    Calculate what percentage of bbox2 overlaps with bbox1.
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        Overlap percentage (0.0 to 1.0)
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection area
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    if bbox2_area == 0:
        return 0.0
    
    return intersection_area / bbox2_area


def get_bbox_center(bbox: List[float]) -> Tuple[float, float]:
    """
    Get the center point of a bounding box.
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        (center_x, center_y)
    """
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    return center_x, center_y


def is_point_inside_bbox(point: Tuple[float, float], bbox: List[float]) -> bool:
    """
    Check if a point is inside a bounding box.
    
    Args:
        point: (x, y)
        bbox: [x1, y1, x2, y2]
    
    Returns:
        True if point is inside bbox
    """
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def calculate_distance(bbox1: List[float], bbox2: List[float]) -> float:
    """
    Calculate Euclidean distance between centers of two bounding boxes.
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        Distance between centers
    """
    center1 = get_bbox_center(bbox1)
    center2 = get_bbox_center(bbox2)
    
    dx = center1[0] - center2[0]
    dy = center1[1] - center2[1]
    
    return np.sqrt(dx**2 + dy**2)


def get_bbox_dimensions(bbox: List[float]) -> Tuple[float, float]:
    """
    Get width and height of a bounding box.
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        (width, height)
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    return width, height


def expand_bbox(bbox: List[float], factor: float) -> List[float]:
    """
    Expand a bounding box by a factor.
    
    Args:
        bbox: [x1, y1, x2, y2]
        factor: Expansion factor (e.g., 1.5 means 150% of original size)
    
    Returns:
        Expanded bbox [x1, y1, x2, y2]
    """
    center_x, center_y = get_bbox_center(bbox)
    width, height = get_bbox_dimensions(bbox)
    
    new_width = width * factor
    new_height = height * factor
    
    return [
        center_x - new_width / 2,
        center_y - new_height / 2,
        center_x + new_width / 2,
        center_y + new_height / 2
    ]


# ==================== TEXT PROCESSING ====================

def clean_text(text: str) -> str:
    """
    Clean and normalize text extracted from PDF/OCR.
    
    Args:
        text: Raw text string
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    # Remove special characters that are OCR artifacts
    text = text.replace("~", "").replace("|", "").replace("_", "")
    
    return text.strip()


def extract_instrument_tag(text: str) -> Optional[str]:
    """
    Extract and validate instrument tag from text.
    Common formats: PSV-016B, LIT-207, LAHH-207, etc.
    
    Args:
        text: Text containing potential instrument tag
    
    Returns:
        Cleaned instrument tag or None if not found
    """
    if not text:
        return None
    
    # Remove whitespace and newlines
    text = text.replace(" ", "").replace("\n", "").replace("\r", "")
    
    # Pattern: 2-4 letters, optional dash, 3-4 digits, optional letter
    patterns = [
        r'^([A-Z]{2,4})-?(\d{3,4})([A-Z]?)$',  # PSV-016B, LIT207A
        r'^([A-Z]{2,4})[-_]?(\d{3,4})[-_]?([A-Z]?)$',  # Allow underscore
    ]
    
    for pattern in patterns:
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            # Reconstruct with proper format
            prefix = match.group(1).upper()
            number = match.group(2)
            suffix = match.group(3).upper() if match.group(3) else ""
            return f"{prefix}-{number}{suffix}"
    
    return None


def is_instrument_symbol(class_name: str) -> bool:
    """
    Check if a detected class is an instrument symbol (circle/bubble).
    
    Args:
        class_name: YOLO class name
    
    Returns:
        True if it's an instrument symbol
    """
    instrument_keywords = [
        'instrument', 'circle', 'bubble', 'transmitter',
        'controller', 'indicator', 'switch', 'alarm'
    ]
    
    class_lower = class_name.lower()
    return any(keyword in class_lower for keyword in instrument_keywords)


def concatenate_text_fragments(
    text_fragments: List[str],
    remove_spaces: bool = False
) -> str:
    """
    Concatenate multiple text fragments intelligently.
    
    Args:
        text_fragments: List of text strings
        remove_spaces: Whether to remove all spaces (for instrument tags)
    
    Returns:
        Combined text
    """
    if not text_fragments:
        return ""
    
    # Clean each fragment
    cleaned = [clean_text(t) for t in text_fragments if t]
    
    if remove_spaces:
        return "".join(cleaned)
    else:
        return " ".join(cleaned)


# ==================== GEOMETRY HELPERS ====================

def calculate_relative_position(
    text_bbox: List[float],
    symbol_bbox: List[float]
) -> str:
    """
    Determine relative position of text to symbol (top, bottom, left, right).
    
    Args:
        text_bbox: [x1, y1, x2, y2]
        symbol_bbox: [x1, y1, x2, y2]
    
    Returns:
        Position string: 'top', 'bottom', 'left', 'right', 'inside'
    """
    text_center = get_bbox_center(text_bbox)
    symbol_center = get_bbox_center(symbol_bbox)
    
    # Check if inside first
    if is_point_inside_bbox(text_center, symbol_bbox):
        return 'inside'
    
    dx = text_center[0] - symbol_center[0]
    dy = text_center[1] - symbol_center[1]
    
    # Determine primary direction
    if abs(dx) > abs(dy):
        return 'right' if dx > 0 else 'left'
    else:
        return 'bottom' if dy > 0 else 'top'


def calculate_alignment_score(
    text_bbox: List[float],
    symbol_bbox: List[float]
) -> float:
    """
    Calculate how well aligned text is with symbol (0.0 to 1.0).
    Higher score means better alignment (horizontally or vertically).
    
    Args:
        text_bbox: [x1, y1, x2, y2]
        symbol_bbox: [x1, y1, x2, y2]
    
    Returns:
        Alignment score (0.0 to 1.0)
    """
    text_center = get_bbox_center(text_bbox)
    symbol_center = get_bbox_center(symbol_bbox)
    
    dx = abs(text_center[0] - symbol_center[0])
    dy = abs(text_center[1] - symbol_center[1])
    
    # Get symbol dimensions for normalization
    symbol_width, symbol_height = get_bbox_dimensions(symbol_bbox)
    
    # Calculate horizontal and vertical alignment
    h_alignment = 1.0 - min(dx / (symbol_width + 1e-6), 1.0)
    v_alignment = 1.0 - min(dy / (symbol_height + 1e-6), 1.0)
    
    # Return the better alignment score
    return max(h_alignment, v_alignment)


# ==================== FILE OPERATIONS ====================

def generate_file_hash(file_path: Path) -> str:
    """
    Generate MD5 hash for a file (for caching results).
    
    Args:
        file_path: Path to file
    
    Returns:
        MD5 hash string
    """
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_json(data: Any, file_path: Path) -> None:
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        file_path: Output file path
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(file_path: Path) -> Any:
    """
    Load data from JSON file.
    
    Args:
        file_path: Input file path
    
    Returns:
        Loaded data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ==================== VALIDATION ====================

def validate_bbox(bbox: List[float]) -> bool:
    """
    Validate that a bounding box has correct format and values.
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        True if valid
    """
    if not bbox or len(bbox) != 4:
        return False
    
    x1, y1, x2, y2 = bbox
    
    # Check that coordinates are valid
    if x2 <= x1 or y2 <= y1:
        return False
    
    # Check for negative or extremely large values
    if any(coord < 0 or coord > 1e6 for coord in bbox):
        return False
    
    return True


def validate_confidence(confidence: float) -> bool:
    """
    Validate confidence score.
    
    Args:
        confidence: Confidence value
    
    Returns:
        True if valid (between 0 and 1)
    """
    return 0.0 <= confidence <= 1.0


# ==================== DEBUGGING HELPERS ====================

def format_bbox(bbox: List[float], precision: int = 2) -> str:
    """
    Format bounding box for display.
    
    Args:
        bbox: [x1, y1, x2, y2]
        precision: Decimal places
    
    Returns:
        Formatted string
    """
    return f"[{bbox[0]:.{precision}f}, {bbox[1]:.{precision}f}, {bbox[2]:.{precision}f}, {bbox[3]:.{precision}f}]"


def print_detection_summary(detections: List[Dict]) -> None:
    """
    Print summary of detections for debugging.
    
    Args:
        detections: List of detection dictionaries
    """
    print(f"\n{'='*60}")
    print(f"Detection Summary: {len(detections)} objects detected")
    print(f"{'='*60}")
    
    # Count by class
    class_counts = {}
    for det in detections:
        class_name = det.get('class', 'unknown')
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("\nDetections by class:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")
    
    print(f"{'='*60}\n")