import cv2
import numpy as np
from pdf2image import convert_from_path
from pathlib import Path

def create_arrow_template_from_pdf(pdf_path, output_dir="arrow_templates", dpi=300):
    """
    Interactive tool to help create clean arrow templates from PDF.
    Extracts just the arrow shapes without text.
    """
    
    Path(output_dir).mkdir(exist_ok=True)
    
    # Convert PDF to image
    print("Converting PDF to image...")
    images = convert_from_path(pdf_path, dpi=dpi)
    page_img = np.array(images[0])
    page_img = cv2.cvtColor(page_img, cv2.COLOR_RGB2BGR)
    
    print(f"Image size: {page_img.shape[1]}x{page_img.shape[0]}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(page_img, cv2.COLOR_BGR2GRAY)
    
    # Apply binary threshold to isolate black lines
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    # Find contours (all shapes in the image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} shapes/objects")
    
    # Filter contours that might be arrows (based on aspect ratio and size)
    arrow_candidates = []
    
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        aspect_ratio = w / h if h > 0 else 0
        
        # Arrow characteristics:
        # - Horizontal: aspect ratio > 2
        # - Vertical: aspect ratio < 0.5
        # - Reasonable size (not too small, not too big)
        
        if area > 500 and area < 100000:  # Filter by area
            if aspect_ratio > 2.0 or aspect_ratio < 0.5:  # Elongated shape
                arrow_candidates.append({
                    'contour': contour,
                    'bbox': (x, y, w, h),
                    'area': area,
                    'aspect_ratio': aspect_ratio
                })
    
    print(f"Found {len(arrow_candidates)} potential arrows")
    
    # Create templates from candidates
    templates_created = 0
    
    # Sort by area (larger first)
    arrow_candidates.sort(key=lambda x: x['area'], reverse=True)
    
    for i, candidate in enumerate(arrow_candidates[:50]):  # Process top 50 candidates
        x, y, w, h = candidate['bbox']
        
        # Add padding around the arrow
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(page_img.shape[1], x + w + padding)
        y2 = min(page_img.shape[0], y + h + padding)
        
        # Extract the region
        arrow_region = page_img[y1:y2, x1:x2]
        
        # Convert to grayscale
        arrow_gray = cv2.cvtColor(arrow_region, cv2.COLOR_BGR2GRAY)
        
        # Apply binary threshold to get clean black/white
        _, arrow_binary = cv2.threshold(arrow_gray, 240, 255, cv2.THRESH_BINARY)
        
        # Save the template
        template_path = f"{output_dir}/candidate_{i:03d}_w{w}_h{h}_ar{candidate['aspect_ratio']:.2f}.png"
        cv2.imwrite(template_path, arrow_binary)
        templates_created += 1
    
    print(f"\n✓ Created {templates_created} template candidates in '{output_dir}/' folder")
    print("\nNext steps:")
    print("1. Open the folder and review the templates")
    print("2. Find templates that show ONLY arrow shapes (no text)")
    print("3. Choose 2-3 good ones (left arrow, right arrow, etc.)")
    print("4. Rename them to: arrow_left.png, arrow_right.png, etc.")
    print("5. Delete the rest")
    
    return templates_created


def create_synthetic_arrow_templates(output_dir="arrow_templates"):
    """
    Create synthetic arrow templates based on common PID arrow styles.
    These are generic arrows that should match most PID drawings.
    """
    
    Path(output_dir).mkdir(exist_ok=True)
    
    # Template 1: Right-pointing arrow (thick line style)
    width, height = 300, 150
    img_right = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Draw arrow shaft (horizontal line)
    cv2.line(img_right, (20, height//2), (width-80, height//2), (0, 0, 0), 8)
    
    # Draw arrow head (triangle)
    pts = np.array([
        [width-80, height//2-40],
        [width-20, height//2],
        [width-80, height//2+40]
    ], np.int32)
    cv2.fillPoly(img_right, [pts], (0, 0, 0))
    
    cv2.imwrite(f"{output_dir}/synthetic_arrow_right.png", img_right)
    
    # Template 2: Left-pointing arrow
    img_left = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    cv2.line(img_left, (80, height//2), (width-20, height//2), (0, 0, 0), 8)
    
    pts = np.array([
        [80, height//2-40],
        [20, height//2],
        [80, height//2+40]
    ], np.int32)
    cv2.fillPoly(img_left, [pts], (0, 0, 0))
    
    cv2.imwrite(f"{output_dir}/synthetic_arrow_left.png", img_left)
    
    # Template 3: Thin line style right arrow
    img_right_thin = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    cv2.line(img_right_thin, (20, height//2), (width-60, height//2), (0, 0, 0), 3)
    
    pts = np.array([
        [width-60, height//2-25],
        [width-15, height//2],
        [width-60, height//2+25]
    ], np.int32)
    cv2.fillPoly(img_right_thin, [pts], (0, 0, 0))
    
    cv2.imwrite(f"{output_dir}/synthetic_arrow_right_thin.png", img_right_thin)
    
    # Template 4: Thin line style left arrow
    img_left_thin = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    cv2.line(img_left_thin, (60, height//2), (width-20, height//2), (0, 0, 0), 3)
    
    pts = np.array([
        [60, height//2-25],
        [15, height//2],
        [60, height//2+25]
    ], np.int32)
    cv2.fillPoly(img_left_thin, [pts], (0, 0, 0))
    
    cv2.imwrite(f"{output_dir}/synthetic_arrow_left_thin.png", img_left_thin)
    
    print(f"✓ Created 4 synthetic arrow templates in '{output_dir}/' folder")
    print("\nThese are generic arrows. Try them first!")
    print("If they don't work well, extract real arrows from your PDF.")


def extract_arrow_shape_only(image_path, output_path):
    """
    Takes an image with text and arrow, removes text, keeps only arrow shape.
    """
    
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Binary threshold
    _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    
    # Find all contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create mask for arrow (largest elongated shape)
    arrow_mask = np.zeros_like(binary)
    
    max_area = 0
    arrow_contour = None
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        aspect_ratio = w / h if h > 0 else 0
        
        # Look for elongated shapes (arrows are wider than tall)
        if aspect_ratio > 2.0 and area > max_area:
            max_area = area
            arrow_contour = contour
    
    if arrow_contour is not None:
        # Draw only the arrow shape
        cv2.drawContours(arrow_mask, [arrow_contour], -1, 255, -1)
        
        # Create clean white background
        result = np.ones_like(img) * 255
        result[arrow_mask == 255] = 0
        
        cv2.imwrite(output_path, result)
        print(f"✓ Extracted arrow shape to: {output_path}")
        return True
    else:
        print("✗ Could not find arrow shape")
        return False


# Main execution
if __name__ == "__main__":
    
    print("="*60)
    print("ARROW TEMPLATE CREATOR")
    print("="*60)
    
    # Option 1: Create synthetic templates (RECOMMENDED)
    print("\n[Option 1] Creating synthetic arrow templates...")
    create_synthetic_arrow_templates("arrow_templates")
    
    # Option 2: Extract from PDF
    print("\n[Option 2] Extracting arrow candidates from PDF...")
    try:
        pdf_file = "e64d1e6b-f742-453a-87e7-0c2dbefbee91.pdf"
        create_arrow_template_from_pdf(pdf_file, "arrow_templates", dpi=300)
    except Exception as e:
        print(f"Could not extract from PDF: {e}")
    
    print("\n" + "="*60)
    print("DONE! Now use these templates with the detection script.")
    print("="*60)