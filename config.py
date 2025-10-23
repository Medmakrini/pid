import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Base paths
    BASE_DIR = Path(__file__).parent
    MODEL_PATH = os.getenv('MODEL_PATH', 'models/pid_yolov8l.pt')
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
    RESULTS_FOLDER = os.getenv('RESULTS_FOLDER', 'results')
    
    # Model settings
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', 0.5))
    IOU_THRESHOLD = float(os.getenv('IOU_THRESHOLD', 0.45))
    
    # Server settings
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', 8000))
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    WORKERS = int(os.getenv('WORKERS', 4))
    
    # File upload
    MAX_FILE_SIZE = int(os.getenv('MAX_FILE_SIZE', 50000000))
    
    # OCR settings
    TESSERACT_CMD = os.getenv('TESSERACT_CMD', None)
    OCR_LANG = os.getenv('OCR_LANG', 'eng')
    OCR_DPI = int(os.getenv('OCR_DPI', 300))
    
    # Arrow detection
    ARROW_MIN_LENGTH = int(os.getenv('ARROW_MIN_LENGTH', 80))
    ARROW_MIN_ASPECT_RATIO = float(os.getenv('ARROW_MIN_ASPECT_RATIO', 2.5))
    
    # Text association
    TEXT_SEARCH_RADIUS_MULTIPLIER = float(os.getenv('TEXT_SEARCH_RADIUS_MULTIPLIER', 1.5))
    MIN_TEXT_CONFIDENCE = float(os.getenv('MIN_TEXT_CONFIDENCE', 0.6))



    # Tiled inference
    TILED_INFERENCE = True                 # enable globally
    PATCH_SIZE = 1280
    PATCH_STRIDE = 640
    MERGE_NMS_IOU = 0.55
    # Render DPI for PDF → image
    IMAGE_DPI = int(os.getenv("IMAGE_DPI", "300"))


config = Config()
