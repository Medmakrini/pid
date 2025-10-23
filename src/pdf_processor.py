"""
PDF Processor Module
Handles PDF text extraction (native and OCR), page rendering, and text coordinate extraction
"""

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import io
import logging

from .utils import clean_text, validate_bbox

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Main class for PDF processing operations.
    Handles text extraction, page rendering, and OCR fallback.
    """
    
    def __init__(self, pdf_path: str, dpi: int = 200, tesseract_cmd: Optional[str] = None):
        """
        Initialize PDF processor.
        
        Args:
            pdf_path: Path to PDF file
            dpi: Resolution for rendering pages (default: 200)
            tesseract_cmd: Path to Tesseract executable (optional)
        """
        self.pdf_path = Path(pdf_path)
        self.dpi = dpi
        self.doc = None
        self.has_native_text = False
        self.page_count = 0
        
        # Set Tesseract command if provided
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        
        # Open PDF document
        self._open_pdf()
    
    def _open_pdf(self) -> None:
        """Open PDF document and check for native text."""
        try:
            self.doc = fitz.open(self.pdf_path)
            self.page_count = len(self.doc)
            logger.info(f"Opened PDF: {self.pdf_path.name} ({self.page_count} pages)")
            
            # Check if PDF has native text
            self.has_native_text = self._check_native_text()
            
        except Exception as e:
            logger.error(f"Error opening PDF: {e}")
            raise
    
    def _check_native_text(self) -> bool:
        """
        Check if PDF has native text layer (not just scanned images).
        
        Returns:
            True if PDF has native text
        """
        if not self.doc:
            return False
        
        # Check first few pages for text
        pages_to_check = min(3, self.page_count)
        
        for page_num in range(pages_to_check):
            page = self.doc[page_num]
            text = page.get_text("text").strip()
            
            # If we find substantial text, it has native text
            if len(text) > 50:  # Arbitrary threshold
                logger.info(f"PDF has native text layer")
                return True
        
        logger.info(f"PDF appears to be scanned (no native text found)")
        return False
    
    def get_page_image(self, page_num: int) -> np.ndarray:
        """
        Render PDF page as image.
        
        Args:
            page_num: Page number (0-indexed)
        
        Returns:
            Image as numpy array (RGB)
        """
        if not self.doc or page_num >= self.page_count:
            raise ValueError(f"Invalid page number: {page_num}")
        
        page = self.doc[page_num]
        
        # Calculate zoom factor from DPI
        # Default is 72 DPI, so zoom = target_dpi / 72
        zoom = self.dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        
        # Render page to pixmap
        pix = page.get_pixmap(matrix=mat)
        
        # Convert to numpy array
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        
        # Convert RGBA to RGB if necessary
        if pix.n == 4:
            img = img[:, :, :3]
        
        return img
    
    def get_page_size(self, page_num: int) -> Tuple[float, float]:
        """
        Get PDF page dimensions.
        
        Args:
            page_num: Page number (0-indexed)
        
        Returns:
            (width, height) in PDF points
        """
        if not self.doc or page_num >= self.page_count:
            raise ValueError(f"Invalid page number: {page_num}")
        
        page = self.doc[page_num]
        rect = page.rect
        return rect.width, rect.height
    
    def extract_text_with_boxes(self, page_num: int) -> List[Dict[str, Any]]:
        """
        Extract text with bounding boxes from PDF page.
        Uses native text if available, otherwise falls back to OCR.
        
        Args:
            page_num: Page number (0-indexed)
        
        Returns:
            List of text boxes with format:
            [
                {
                    'text': 'sample text',
                    'bbox': [x1, y1, x2, y2],
                    'confidence': 0.95,
                    'method': 'native' or 'ocr'
                }
            ]
        """
        if self.has_native_text:
            return self._extract_native_text(page_num)
        else:
            return self._extract_ocr_text(page_num)
    
    def _extract_native_text(self, page_num: int) -> List[Dict[str, Any]]:
        """
        Extract text using PyMuPDF's native text extraction.
        
        Args:
            page_num: Page number (0-indexed)
        
        Returns:
            List of text boxes
        """
        page = self.doc[page_num]
        
        # Get text with detailed information (words with bounding boxes)
        text_data = page.get_text("dict")
        
        text_boxes = []
        
        # Parse text blocks
        for block in text_data.get("blocks", []):
            # Skip image blocks
            if block.get("type") != 0:
                continue
            
            # Process lines
            for line in block.get("lines", []):
                # Process spans (individual text segments)
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    
                    if not text:
                        continue
                    
                    # Get bounding box
                    bbox = span.get("bbox", [0, 0, 0, 0])
                    
                    if not validate_bbox(bbox):
                        continue
                    
                    text_boxes.append({
                        'text': clean_text(text),
                        'bbox': list(bbox),
                        'confidence': 1.0,  # Native text has perfect confidence
                        'method': 'native',
                        'font_size': span.get("size", 0),
                        'font_name': span.get("font", "")
                    })
        
        logger.info(f"Extracted {len(text_boxes)} text boxes (native) from page {page_num}")
        return text_boxes
    
    def _extract_ocr_text(self, page_num: int) -> List[Dict[str, Any]]:
        """
        Extract text using Tesseract OCR.
        
        Args:
            page_num: Page number (0-indexed)
        
        Returns:
            List of text boxes
        """
        # Get page as image
        img = self.get_page_image(page_num)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(img)
        
        # Get OCR data with bounding boxes
        try:
            ocr_data = pytesseract.image_to_data(
                pil_img,
                output_type=pytesseract.Output.DICT,
                config='--psm 6'  # Assume uniform block of text
            )
        except Exception as e:
            logger.error(f"OCR failed: {e}")
            return []
        
        text_boxes = []
        
        # Get page and image sizes for coordinate transformation
        pdf_width, pdf_height = self.get_page_size(page_num)
        img_height, img_width = img.shape[:2]
        
        # Scale factors
        scale_x = pdf_width / img_width
        scale_y = pdf_height / img_height
        
        # Parse OCR results
        n_boxes = len(ocr_data['text'])
        for i in range(n_boxes):
            text = ocr_data['text'][i].strip()
            conf = float(ocr_data['conf'][i])
            
            # Skip empty text or low confidence
            if not text or conf < 0:
                continue
            
            # Get bounding box (in image coordinates)
            x = ocr_data['left'][i]
            y = ocr_data['top'][i]
            w = ocr_data['width'][i]
            h = ocr_data['height'][i]
            
            # Convert to PDF coordinates
            bbox = [
                x * scale_x,
                y * scale_y,
                (x + w) * scale_x,
                (y + h) * scale_y
            ]
            
            if not validate_bbox(bbox):
                continue
            
            text_boxes.append({
                'text': clean_text(text),
                'bbox': bbox,
                'confidence': conf / 100.0,  # Convert to 0-1 range
                'method': 'ocr'
            })
        
        logger.info(f"Extracted {len(text_boxes)} text boxes (OCR) from page {page_num}")
        return text_boxes
    
    def process_all_pages(self) -> Dict[int, Dict[str, Any]]:
        """
        Process all pages in the PDF.
        
        Returns:
            Dictionary with page data:
            {
                0: {
                    'image': np.ndarray,
                    'text_boxes': List[Dict],
                    'page_size': (width, height)
                }
            }
        """
        results = {}
        
        for page_num in range(self.page_count):
            logger.info(f"Processing page {page_num + 1}/{self.page_count}")
            
            results[page_num] = {
                'image': self.get_page_image(page_num),
                'text_boxes': self.extract_text_with_boxes(page_num),
                'page_size': self.get_page_size(page_num),
                'has_native_text': self.has_native_text
            }
        
        return results
    
    def get_text_by_region(
        self,
        page_num: int,
        bbox: List[float],
        overlap_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Get all text boxes that overlap with a given region.
        
        Args:
            page_num: Page number (0-indexed)
            bbox: Region bounding box [x1, y1, x2, y2]
            overlap_threshold: Minimum overlap percentage (0-1)
        
        Returns:
            List of text boxes in the region
        """
        from .utils import calculate_overlap_percentage
        
        all_text = self.extract_text_with_boxes(page_num)
        
        region_text = []
        for text_box in all_text:
            overlap = calculate_overlap_percentage(bbox, text_box['bbox'])
            
            if overlap >= overlap_threshold:
                region_text.append({
                    **text_box,
                    'overlap': overlap
                })
        
        return region_text
    
    def save_page_image(self, page_num: int, output_path: str) -> None:
        """
        Save rendered page as image file.
        
        Args:
            page_num: Page number (0-indexed)
            output_path: Output file path
        """
        img = self.get_page_image(page_num)
        pil_img = Image.fromarray(img)
        pil_img.save(output_path)
        logger.info(f"Saved page {page_num} to {output_path}")
    
    def close(self):
        """Close the underlying document safely."""
        # mark-closed flag prevents double-closing
        if getattr(self, "_closed", False):
            return

        doc = getattr(self, "doc", None)
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
            self.doc = None

        self._closed = True
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
    
    def __del__(self):
        # Never raise from a destructor
        try:
            self.close()
        except Exception:
            pass


# ==================== HELPER FUNCTIONS ====================

def check_pdf_has_text(pdf_path: str) -> bool:
    """
    Quick check if PDF has native text (without full processing).
    
    Args:
        pdf_path: Path to PDF file
    
    Returns:
        True if PDF has native text
    """
    try:
        with PDFProcessor(pdf_path) as processor:
            return processor.has_native_text
    except Exception as e:
        logger.error(f"Error checking PDF text: {e}")
        return False


def extract_page_text(pdf_path: str, page_num: int) -> List[Dict[str, Any]]:
    """
    Extract text from a single PDF page.
    
    Args:
        pdf_path: Path to PDF file
        page_num: Page number (0-indexed)
    
    Returns:
        List of text boxes
    """
    with PDFProcessor(pdf_path) as processor:
        return processor.extract_text_with_boxes(page_num)


def render_page_to_image(
    pdf_path: str,
    page_num: int,
    dpi: int = 200
) -> np.ndarray:
    """
    Render PDF page to image.
    
    Args:
        pdf_path: Path to PDF file
        page_num: Page number (0-indexed)
        dpi: Resolution
    
    Returns:
        Image as numpy array
    """
    with PDFProcessor(pdf_path, dpi=dpi) as processor:
        return processor.get_page_image(page_num)