"""
Main FastAPI Application
P&ID Symbol & Text Analyzer Backend
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import shutil
import json
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
import cv2
import numpy as np
from io import BytesIO

from config import config
from src.pdf_processor import PDFProcessor
from src.yolo_detector import YOLODetector
from src.arrow_detector import ArrowDetector, merge_yolo_and_arrow_detections
from src.text_associator import TextAssociator, create_summary_table, export_to_csv_format
from src.tiled_infer import run_yolo_tiled
from src.utils import (
    generate_file_hash,
    save_json,
    load_json,
    image_to_pdf_coords,
    pdf_to_image_coords,
    calculate_iou,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="PID Symbol & Text Analyzer",
    description="Automated P&ID digitization through YOLO + OCR",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static
app.mount("/static", StaticFiles(directory="static"), name="static")

# Ensure directories
Path(config.UPLOAD_FOLDER).mkdir(exist_ok=True, parents=True)
Path(config.RESULTS_FOLDER).mkdir(exist_ok=True, parents=True)

# Globals
yolo_detector: Optional[YOLODetector] = None
arrow_detector: Optional[ArrowDetector] = None
text_associator: Optional[TextAssociator] = None

# In-memory jobs (replace with Redis/DB in prod)
jobs: Dict[str, Dict[str, Any]] = {}


# ==================== STARTUP / SHUTDOWN ====================

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global yolo_detector, arrow_detector, text_associator

    logger.info("Starting PID Analyzer API...")

    if not Path(config.MODEL_PATH).exists():
        logger.error(f"Model not found: {config.MODEL_PATH}")
        logger.warning("API will start but analysis will fail without model")
    else:
        try:
            logger.info("Loading YOLO model...")
            yolo_detector = YOLODetector(
                model_path=config.MODEL_PATH,
                conf_threshold=config.CONFIDENCE_THRESHOLD,
                iou_threshold=config.IOU_THRESHOLD,
                # device auto-resolves (cuda/mps/cpu) in YOLODetector
            )
            logger.info("✓ YOLO model loaded")

            arrow_detector = ArrowDetector(
                min_line_len_px=config.ARROW_MIN_LENGTH,            # was min_length
                min_block_aspect=config.ARROW_MIN_ASPECT_RATIO,     # was min_aspect_ratio
                # max_block_aspect=config.ARROW_MAX_ASPECT_RATIO,   # if you have it
                confidence=0.90
            )

            logger.info("✓ Arrow detector initialized")

            text_associator = TextAssociator(
                search_radius_multiplier=config.TEXT_SEARCH_RADIUS_MULTIPLIER,
                min_text_confidence=config.MIN_TEXT_CONFIDENCE
            )
            logger.info("✓ Text associator initialized")

        except Exception as e:
            logger.error(f"Error loading models: {e}")

    logger.info("API ready!")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down PID Analyzer API...")


# ==================== ROUTES ====================

@app.get("/")
async def root():
    """Root endpoint - serves the web UI."""
    return FileResponse("templates/index.html")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": yolo_detector is not None,
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload PDF file for analysis and return job_id."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    job_id = str(uuid.uuid4())
    upload_path = Path(config.UPLOAD_FOLDER) / f"{job_id}.pdf"

    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"File uploaded: {file.filename} -> {job_id}")

        jobs[job_id] = {
            "job_id": job_id,
            "filename": file.filename,
            "status": "uploaded",
            "upload_time": datetime.now().isoformat(),
            "file_path": str(upload_path),
        }

        return {"job_id": job_id, "filename": file.filename, "message": "File uploaded successfully"}

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/analyze/{job_id}")
async def analyze_pdf(job_id: str, background_tasks: BackgroundTasks):
    """Run the full pipeline on an uploaded PDF."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job["status"] == "processing":
        return {"message": "Analysis already in progress"}

    if job["status"] == "completed":
        return {"message": "Analysis already completed", "results": job.get("results")}

    job["status"] = "processing"
    job["start_time"] = datetime.now().isoformat()

    try:
        results = await run_analysis(job["file_path"], job_id)

        job["status"] = "completed"
        job["end_time"] = datetime.now().isoformat()
        job["results"] = results

        results_path = Path(config.RESULTS_FOLDER) / f"{job_id}.json"
        save_json(results, results_path)

        logger.info(f"Analysis completed for job {job_id}")

        return {"job_id": job_id, "status": "completed", "results": results}

    except Exception as e:
        logger.error(f"Analysis error for job {job_id}: {e}")
        job["status"] = "failed"
        job["error"] = str(e)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


async def run_analysis(pdf_path: str, job_id: str) -> Dict[str, Any]:
    """Run the full analysis pipeline on one PDF."""
    if yolo_detector is None:
        raise RuntimeError("YOLO model not loaded")

    logger.info(f"Starting analysis for {pdf_path}")

    results: Dict[str, Any] = {"job_id": job_id, "pdf_path": pdf_path, "pages": []}

    # Open PDF (ensure PDFProcessor has safe close/__del__ as patched)
    with PDFProcessor(pdf_path, dpi=config.IMAGE_DPI) as processor:
        logger.info(f"Processing {processor.page_count} pages")

        for page_num in range(processor.page_count):
            logger.info(f"Processing page {page_num + 1}/{processor.page_count}")

            # Page data
            page_img = processor.get_page_image(page_num)  # RGB np.ndarray
            text_boxes = processor.extract_text_with_boxes(page_num)  # PDF coords (native) or already converted OCR
            page_size: Tuple[float, float] = processor.get_page_size(page_num)  # (W_pdf, H_pdf)

            img_h, img_w = page_img.shape[:2]

            # --- YOLO detection (tiled or single) in IMAGE coords ---
            if getattr(config, "TILED_INFERENCE", False):
                yolo_detections_img = run_yolo_tiled(
                    image_rgb=page_img,
                    detector=yolo_detector,
                    patch=config.PATCH_SIZE,
                    stride=config.PATCH_STRIDE,
                    conf=config.CONFIDENCE_THRESHOLD,
                    iou=config.IOU_THRESHOLD,
                    merge_iou=config.MERGE_NMS_IOU,
                )
            else:
                yolo_detections_img = yolo_detector.detect(page_img)

            # --- Arrow detection (image coords) ---
            arrow_detections_img = arrow_detector.detect(page_img, yolo_detections_img)

            # --- Merge YOLO + arrows (image coords) ---
            all_detections_img = merge_yolo_and_arrow_detections(yolo_detections_img, arrow_detections_img)

            # --- Attach both coord systems; keep 'bbox' in PDF for associator ---
            for det in all_detections_img:
                bbox_img = det["bbox"]
                det["bbox_image"] = bbox_img
                det["bbox_pdf"] = image_to_pdf_coords(bbox_img, (img_w, img_h), page_size)
                det["bbox"] = det["bbox_pdf"]  # associator expects PDF space

            # --- Associate text in PDF space ---
            symbols_with_text = text_associator.associate_all(all_detections_img, text_boxes)

            # --- RE-ATTACH exact image-space boxes after association (robust overlay) ---
            # Build list of (pdf_box, img_box) from source detections
            src_pdf_img_pairs = [(d["bbox_pdf"], d["bbox_image"]) for d in all_detections_img]

            for sym in symbols_with_text:
                sym_pdf = sym.get("bbox")
                if not sym_pdf:
                    continue
                best_iou, best_img = 0.0, None
                for pdf_box, img_box in src_pdf_img_pairs:
                    iou = calculate_iou(sym_pdf, pdf_box)
                    if iou > best_iou:
                        best_iou, best_img = iou, img_box
                if best_img is not None:
                    sym["bbox_image"] = best_img
                # keep explicit pdf box too
                sym["bbox_pdf"] = sym_pdf

            # Summary table
            summary_table = create_summary_table(symbols_with_text)

            # Save page image (for visualization)
            page_img_path = Path(config.RESULTS_FOLDER) / f"{job_id}_page_{page_num}.png"
            cv2.imwrite(str(page_img_path), cv2.cvtColor(page_img, cv2.COLOR_RGB2BGR))

            # Add page to results (store page_size so PDF→image conversion is possible later)
            results["pages"].append({
                "page_number": page_num,
                "page_size": page_size,
                "total_symbols": len(symbols_with_text),
                "total_text_boxes": len(text_boxes),
                "has_native_text": processor.has_native_text,
                "symbols": [{**s, "page_size": page_size} for s in symbols_with_text],
                "summary_table": summary_table,
                "image_path": str(page_img_path),
            })

    logger.info(f"Analysis completed: {len(results['pages'])} pages processed")
    return results


@app.get("/results/{job_id}")
async def get_results(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != "completed":
        return {
            "job_id": job_id,
            "status": job["status"],
            "message": f"Job is {job['status']}",
        }

    return {"job_id": job_id, "status": "completed", "results": job.get("results")}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "filename": job.get("filename"),
        "upload_time": job.get("upload_time"),
        "start_time": job.get("start_time"),
        "end_time": job.get("end_time"),
        "error": job.get("error"),
    }


@app.get("/image/{job_id}/{page_num}")
async def get_page_image(job_id: str, page_num: int):
    image_path = Path(config.RESULTS_FOLDER) / f"{job_id}_page_{page_num}.png"
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(image_path, media_type="image/png")


@app.get("/image/{job_id}/{page_num}/annotated")
async def get_annotated_image(job_id: str, page_num: int):
    if job_id not in jobs or jobs[job_id]["status"] != "completed":
        raise HTTPException(status_code=404, detail="Results not found")

    results = jobs[job_id]["results"]
    if page_num >= len(results["pages"]):
        raise HTTPException(status_code=404, detail="Page not found")

    page_data = results["pages"][page_num]

    # Load raster image for drawing
    image_path = Path(page_data["image_path"])
    img = cv2.imread(str(image_path))
    if img is None:
        raise HTTPException(status_code=404, detail="Image not found")

    # Draw bboxes
    annotated = draw_detections(img, page_data["symbols"])

    # Encode as PNG
    ok, buffer = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image")
    return StreamingResponse(BytesIO(buffer.tobytes()), media_type="image/png")


@app.get("/export/{job_id}/csv")
async def export_csv(job_id: str):
    if job_id not in jobs or jobs[job_id]["status"] != "completed":
        raise HTTPException(status_code=404, detail="Results not found")

    results = jobs[job_id]["results"]

    # Flatten all symbols
    all_symbols: List[Dict[str, Any]] = []
    for page in results["pages"]:
        for symbol in page["symbols"]:
            sym = dict(symbol)
            sym["page"] = page["page_number"]
            all_symbols.append(sym)

    csv_data = export_to_csv_format(all_symbols)

    # Generate CSV
    import csv
    from io import StringIO

    output = StringIO()
    if csv_data:
        writer = csv.DictWriter(output, fieldnames=csv_data[0].keys())
        writer.writeheader()
        writer.writerows(csv_data)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={job_id}_results.csv"},
    )


@app.get("/export/{job_id}/json")
async def export_json(job_id: str):
    if job_id not in jobs or jobs[job_id]["status"] != "completed":
        raise HTTPException(status_code=404, detail="Results not found")

    results = jobs[job_id]["results"]
    return StreamingResponse(
        iter([json.dumps(results, indent=2)]),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={job_id}_results.json"},
    )


@app.delete("/job/{job_id}")
async def delete_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    upload_path = Path(config.UPLOAD_FOLDER) / f"{job_id}.pdf"
    results_path = Path(config.RESULTS_FOLDER) / f"{job_id}.json"

    if upload_path.exists():
        upload_path.unlink()
    if results_path.exists():
        results_path.unlink()

    for img_path in Path(config.RESULTS_FOLDER).glob(f"{job_id}_page_*.png"):
        img_path.unlink()

    del jobs[job_id]
    logger.info(f"Deleted job {job_id}")
    return {"message": "Job deleted successfully"}


# ==================== HELPER FUNCTIONS ====================

def draw_detections(image: np.ndarray, symbols: List[Dict[str, Any]]) -> np.ndarray:
    """
    Draw bounding boxes on a rendered page image.

    Priority:
      1) bbox_image (pixels)  -> exact detector pixels
      2) bbox_pdf + page_size -> convert to pixels
      3) legacy bbox          -> assume pixels
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]

    # Simple color map
    colors = {
        "Instrument_Field": (0, 255, 0),
        "Instrument_Panel": (0, 255, 255),
        "arrow_block": (255, 0, 0),
        "arrow_line": (255, 128, 0),
    }

    for s in symbols:
        # Choose coords robustly
        if "bbox_image" in s:
            x1, y1, x2, y2 = map(int, s["bbox_image"])
        elif "bbox_pdf" in s and "page_size" in s:
            # NOTE: pdf_to_image_coords signature: (bbox, pdf_size, image_size)
            x1, y1, x2, y2 = map(int, pdf_to_image_coords(s["bbox_pdf"], s["page_size"], (w, h)))
        else:
            x1, y1, x2, y2 = map(int, s.get("bbox", [0, 0, 0, 0]))

        cls = s.get("class_name", "symbol")
        color = colors.get(cls, (255, 255, 0))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = s.get("text_inside_clean") or cls
        label_y = max(12, y1 - 5)
        cv2.putText(
            annotated,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return annotated


# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG
    )
