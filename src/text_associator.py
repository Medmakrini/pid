"""
Text Associator Module
Intelligently associates text with detected symbols
Handles inside text (instrument tags) and nearby text (labels)
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import logging

from .utils import (
    get_bbox_center,
    is_point_inside_bbox,
    calculate_distance,
    calculate_overlap_percentage,
    expand_bbox,
    calculate_relative_position,
    calculate_alignment_score,
    clean_text,
    extract_instrument_tag,
    concatenate_text_fragments
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextAssociator:
    """
    Associates text boxes with detected symbols.
    Handles both inside text (e.g., instrument tags) and nearby text (e.g., labels).
    """
    
    def __init__(
        self,
        search_radius_multiplier: float = 1.5,
        min_text_confidence: float = 0.6,
        max_nearby_texts: int = 5
    ):
        """
        Initialize text associator.
        
        Args:
            search_radius_multiplier: How far to search for nearby text (relative to symbol size)
            min_text_confidence: Minimum confidence for text boxes
            max_nearby_texts: Maximum number of nearby texts to associate
        """
        self.search_radius_multiplier = search_radius_multiplier
        self.min_text_confidence = min_text_confidence
        self.max_nearby_texts = max_nearby_texts
    
    def associate_all(
        self,
        symbols: List[Dict[str, Any]],
        text_boxes: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Associate text with all detected symbols.
        
        Args:
            symbols: List of symbol detections (from YOLO/OpenCV)
            text_boxes: List of text boxes (from PDF/OCR)
        
        Returns:
            List of symbols with associated text
        """
        # Filter text boxes by confidence
        filtered_text = [
            t for t in text_boxes
            if t.get('confidence', 1.0) >= self.min_text_confidence
        ]
        
        logger.info(f"Associating text with {len(symbols)} symbols")
        logger.info(f"Using {len(filtered_text)} text boxes (filtered by confidence)")
        
        results = []
        used_text_indices = set()
        
        for i, symbol in enumerate(symbols):
            # Associate text with this symbol
            symbol_with_text = self.associate_text_with_symbol(
                symbol,
                filtered_text,
                used_text_indices
            )
            
            # Add unique ID
            symbol_with_text['id'] = f"symbol_{i}"
            
            results.append(symbol_with_text)
        
        # Log summary
        symbols_with_inside_text = sum(1 for s in results if s.get('text_inside'))
        symbols_with_nearby_text = sum(1 for s in results if s.get('text_nearby'))
        
        logger.info(f"Symbols with inside text: {symbols_with_inside_text}")
        logger.info(f"Symbols with nearby text: {symbols_with_nearby_text}")
        
        return results
    
    def associate_text_with_symbol(
        self,
        symbol: Dict[str, Any],
        text_boxes: List[Dict[str, Any]],
        used_text_indices: set
    ) -> Dict[str, Any]:
        """
        Associate text with a single symbol.
        
        Args:
            symbol: Symbol detection
            text_boxes: All available text boxes
            used_text_indices: Set of already-used text box indices
        
        Returns:
            Symbol with associated text added
        """
        symbol_bbox = symbol['bbox']
        is_instrument = symbol.get('is_instrument', False)
        
        # Find inside text
        inside_texts = self._find_inside_text(
            symbol_bbox,
            text_boxes,
            used_text_indices
        )
        
        # Find nearby text
        nearby_texts = self._find_nearby_text(
            symbol_bbox,
            text_boxes,
            used_text_indices,
            is_instrument
        )
        
        # Process inside text
        inside_text_clean = None
        inside_text_raw = []
        
        if inside_texts:
            inside_text_raw = [t['text'] for t in inside_texts]
            
            # For instruments, try to extract tag
            if is_instrument:
                inside_text_clean = self._extract_instrument_tag_from_fragments(inside_text_raw)
            else:
                inside_text_clean = concatenate_text_fragments(inside_text_raw, remove_spaces=False)
        
        # Add text to symbol
        result = symbol.copy()
        result['text_inside'] = inside_text_raw
        result['text_inside_clean'] = inside_text_clean
        result['text_nearby'] = nearby_texts
        
        # Create combined description
        result['description'] = self._create_description(
            symbol['class_name'],
            inside_text_clean,
            nearby_texts
        )
        
        return result
    
    def _find_inside_text(
        self,
        symbol_bbox: List[float],
        text_boxes: List[Dict[str, Any]],
        used_indices: set
    ) -> List[Dict[str, Any]]:
        """
        Find text boxes whose centers are inside the symbol.
        
        Args:
            symbol_bbox: Symbol bounding box
            text_boxes: All text boxes
            used_indices: Already used text indices
        
        Returns:
            List of inside text boxes
        """
        inside_texts = []
        
        for i, text_box in enumerate(text_boxes):
            # Skip if already used
            if i in used_indices:
                continue
            
            text_bbox = text_box['bbox']
            text_center = get_bbox_center(text_bbox)
            
            # Check if center is inside symbol
            if is_point_inside_bbox(text_center, symbol_bbox):
                inside_texts.append({
                    'text': text_box['text'],
                    'bbox': text_bbox,
                    'confidence': text_box.get('confidence', 1.0)
                })
                used_indices.add(i)
            
            # Also check for high overlap (>70%)
            elif calculate_overlap_percentage(symbol_bbox, text_bbox) > 0.7:
                inside_texts.append({
                    'text': text_box['text'],
                    'bbox': text_bbox,
                    'confidence': text_box.get('confidence', 1.0)
                })
                used_indices.add(i)
        
        return inside_texts
    
    def _find_nearby_text(
        self,
        symbol_bbox: List[float],
        text_boxes: List[Dict[str, Any]],
        used_indices: set,
        is_instrument: bool
    ) -> List[Dict[str, Any]]:
        """
        Find text boxes near the symbol (but not inside).
        
        Args:
            symbol_bbox: Symbol bounding box
            text_boxes: All text boxes
            used_indices: Already used text indices
            is_instrument: Whether symbol is an instrument
        
        Returns:
            List of nearby text boxes with scores
        """
        # Expand search area
        search_bbox = expand_bbox(symbol_bbox, self.search_radius_multiplier)
        
        nearby_candidates = []
        
        for i, text_box in enumerate(text_boxes):
            # Skip if already used
            if i in used_indices:
                continue
            
            text_bbox = text_box['bbox']
            text_center = get_bbox_center(text_bbox)
            
            # Skip if inside symbol (should be handled by inside text)
            if is_point_inside_bbox(text_center, symbol_bbox):
                continue
            
            # Check if in search area
            if not is_point_inside_bbox(text_center, search_bbox):
                continue
            
            # Calculate score
            score = self._calculate_proximity_score(
                symbol_bbox,
                text_bbox,
                is_instrument
            )
            
            # Get relative position
            position = calculate_relative_position(text_bbox, symbol_bbox)
            
            nearby_candidates.append({
                'text': text_box['text'],
                'bbox': text_bbox,
                'confidence': text_box.get('confidence', 1.0),
                'position': position,
                'score': score,
                'index': i
            })
        
        # Sort by score (highest first)
        nearby_candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # Take top N
        top_nearby = nearby_candidates[:self.max_nearby_texts]
        
        # Mark as used
        for text in top_nearby:
            used_indices.add(text['index'])
        
        # Remove index from output
        return [{k: v for k, v in t.items() if k != 'index'} for t in top_nearby]
    
    def _calculate_proximity_score(
        self,
        symbol_bbox: List[float],
        text_bbox: List[float],
        is_instrument: bool
    ) -> float:
        """
        Calculate how well text is associated with symbol.
        Higher score = better match.
        
        Args:
            symbol_bbox: Symbol bounding box
            text_bbox: Text bounding box
            is_instrument: Whether symbol is instrument
        
        Returns:
            Score (0.0 to 1.0)
        """
        # Calculate distance (normalized)
        distance = calculate_distance(symbol_bbox, text_bbox)
        
        # Get symbol dimensions for normalization
        from .utils import get_bbox_dimensions
        symbol_width, symbol_height = get_bbox_dimensions(symbol_bbox)
        max_dimension = max(symbol_width, symbol_height)
        
        # Normalize distance (closer = better)
        normalized_distance = distance / (max_dimension * self.search_radius_multiplier + 1e-6)
        distance_score = max(0.0, 1.0 - normalized_distance)
        
        # Calculate alignment score
        alignment_score = calculate_alignment_score(text_bbox, symbol_bbox)
        
        # Get position
        position = calculate_relative_position(text_bbox, symbol_bbox)
        
        # Position preference (for instruments, prefer top labels)
        position_weight = 1.0
        if is_instrument:
            if position == 'top':
                position_weight = 1.2  # Prefer text above instruments
            elif position == 'bottom':
                position_weight = 0.8  # Less prefer text below
        
        # Combined score
        score = (distance_score * 0.6 + alignment_score * 0.4) * position_weight
        
        return min(1.0, score)
    
    def _extract_instrument_tag_from_fragments(
        self,
        text_fragments: List[str]
    ) -> Optional[str]:
        """
        Extract instrument tag from multiple text fragments.
        Example: ['PSV', '016', 'B'] -> 'PSV-016B'
        
        Args:
            text_fragments: List of text strings
        
        Returns:
            Cleaned instrument tag or concatenated text
        """
        if not text_fragments:
            return None
        
        # Try direct extraction from each fragment
        for fragment in text_fragments:
            tag = extract_instrument_tag(fragment)
            if tag:
                return tag
        
        # Try concatenating fragments
        concatenated = concatenate_text_fragments(text_fragments, remove_spaces=True)
        tag = extract_instrument_tag(concatenated)
        if tag:
            return tag
        
        # Try with different separators
        for separator in ['', '-', '_']:
            combined = separator.join(text_fragments)
            tag = extract_instrument_tag(combined)
            if tag:
                return tag
        
        # Return raw concatenation if no tag pattern found
        return concatenate_text_fragments(text_fragments, remove_spaces=False)
    
    def _create_description(
        self,
        class_name: str,
        inside_text: Optional[str],
        nearby_texts: List[Dict[str, Any]]
    ) -> str:
        """
        Create human-readable description of symbol.
        
        Args:
            class_name: Symbol class name
            inside_text: Cleaned inside text
            nearby_texts: List of nearby text boxes
        
        Returns:
            Description string
        """
        parts = [class_name.replace('_', ' ')]
        
        if inside_text:
            parts.append(f"({inside_text})")
        
        if nearby_texts:
            # Get top 2 nearby texts
            top_texts = [t['text'] for t in nearby_texts[:2]]
            if top_texts:
                parts.append(f"- {', '.join(top_texts)}")
        
        return ' '.join(parts)
    
    def filter_symbols_with_tags(
        self,
        symbols: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Filter symbols that have instrument tags.
        
        Args:
            symbols: List of symbols with associated text
        
        Returns:
            Symbols with valid instrument tags
        """
        tagged_symbols = []
        
        for symbol in symbols:
            inside_text = symbol.get('text_inside_clean')
            
            if inside_text and extract_instrument_tag(inside_text):
                tagged_symbols.append(symbol)
        
        return tagged_symbols
    
    def group_by_class(
        self,
        symbols: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group symbols by class name.
        
        Args:
            symbols: List of symbols
        
        Returns:
            Dictionary with class names as keys
        """
        groups = {}
        
        for symbol in symbols:
            class_name = symbol['class_name']
            
            if class_name not in groups:
                groups[class_name] = []
            
            groups[class_name].append(symbol)
        
        return groups


# ==================== HELPER FUNCTIONS ====================

def associate_text_with_detections(
    detections: List[Dict[str, Any]],
    text_boxes: List[Dict[str, Any]],
    search_radius: float = 1.5
) -> List[Dict[str, Any]]:
    """
    Convenience function to associate text with all detections.
    
    Args:
        detections: Symbol detections
        text_boxes: Text boxes from PDF/OCR
        search_radius: Search radius multiplier
    
    Returns:
        Detections with associated text
    """
    associator = TextAssociator(search_radius_multiplier=search_radius)
    return associator.associate_all(detections, text_boxes)


def extract_instrument_tags(
    symbols: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """
    Extract all instrument tags from symbols.
    
    Args:
        symbols: List of symbols with text
    
    Returns:
        List of {tag, class_name, description} dicts
    """
    tags = []
    
    for symbol in symbols:
        inside_text = symbol.get('text_inside_clean')
        
        if inside_text:
            tag = extract_instrument_tag(inside_text)
            
            if tag:
                tags.append({
                    'tag': tag,
                    'class_name': symbol['class_name'],
                    'description': symbol.get('description', ''),
                    'bbox': symbol['bbox']
                })
    
    return tags


def create_summary_table(
    symbols: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Create a summary table for display.
    
    Args:
        symbols: List of symbols with text
    
    Returns:
        List of table rows
    """
    table = []
    
    for i, symbol in enumerate(symbols):
        row = {
            'id': symbol.get('id', f"symbol_{i}"),
            'class': symbol['class_name'],
            'confidence': f"{symbol['confidence']:.2f}",
            'inside_text': symbol.get('text_inside_clean', ''),
            'nearby_text': ', '.join([t['text'] for t in symbol.get('text_nearby', [])[:3]]),
            'description': symbol.get('description', ''),
            'bbox': symbol['bbox']
        }
        
        table.append(row)
    
    return table


def export_to_csv_format(
    symbols: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """
    Export symbols to CSV-friendly format.
    
    Args:
        symbols: List of symbols with text
    
    Returns:
        List of dictionaries for CSV export
    """
    csv_data = []
    
    for i, symbol in enumerate(symbols):
        nearby_texts = symbol.get('text_nearby', [])
        
        csv_data.append({
            'ID': symbol.get('id', f"symbol_{i}"),
            'Class': symbol['class_name'],
            'Confidence': symbol['confidence'],
            'Tag/Label': symbol.get('text_inside_clean', ''),
            'Position': ', '.join([t['position'] for t in nearby_texts]),
            'Nearby Text': '; '.join([t['text'] for t in nearby_texts]),
            'Bbox X1': symbol['bbox'][0],
            'Bbox Y1': symbol['bbox'][1],
            'Bbox X2': symbol['bbox'][2],
            'Bbox Y2': symbol['bbox'][3]
        })
    
    return csv_data