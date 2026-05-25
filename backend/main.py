import base64
import logging
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

import image_processor
import ocr_engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Image-to-Text OCR API",
    description="API for document image auto-cropping, deskewing, and multi-engine OCR text extraction.",
    version="1.0.0"
)

# Enable CORS for React Native Web / local development frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {
        "status": "online",
        "api": "Image-to-Text OCR API",
        "engines": {
            "easyocr_available": ocr_engine.EASYOCR_AVAILABLE,
            "pytesseract_available": ocr_engine.PYTESSERACT_AVAILABLE
        }
    }

@app.post("/api/preprocess")
async def preprocess_endpoint(
    file: UploadFile = File(...),
    auto_crop: bool = Form(True),
    deskew: bool = Form(True)
):
    """
    Upload an image, apply OpenCV auto-crop and/or deskew, and return the processed image bytes.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
        
    try:
        image_bytes = await file.read()
        processed_img, metadata = image_processor.preprocess_image(
            image_bytes, auto_crop=auto_crop, deskew=deskew
        )
        
        # Convert processed CV2 image back to bytes
        output_bytes = image_processor.cv2_to_bytes(processed_img, ext=".jpg")
        
        # Set custom headers for metadata
        headers = {
            "Access-Control-Expose-Headers": "X-Metadata",
            "X-Metadata": base64.b64encode(
                str(metadata).encode()
            ).decode()
        }
        
        return Response(content=output_bytes, media_type="image/jpeg", headers=headers)
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ocr")
async def ocr_endpoint(
    file: UploadFile = File(...),
    engine: str = Form("auto")
):
    """
    Upload an image and run OCR extraction directly.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
        
    try:
        image_bytes = await file.read()
        cv2_img = image_processor.bytes_to_cv2(image_bytes)
        
        # Run OCR
        text, word_details, engine_used = ocr_engine.extract_text(cv2_img, engine_type=engine)
        
        return {
            "text": text,
            "engine": engine_used,
            "words": word_details
        }
    except Exception as e:
        logger.error(f"Error running OCR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/process-all")
async def process_all_endpoint(
    file: UploadFile = File(...),
    auto_crop: bool = Form(True),
    deskew: bool = Form(True),
    engine: str = Form("auto")
):
    """
    Comprehensive endpoint: Preprocesses image, performs OCR, and returns the result.
    The preprocessed image is returned as a base64 Data URL.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image.")
        
    try:
        image_bytes = await file.read()
        
        # 1. Preprocess
        processed_img, metadata = image_processor.preprocess_image(
            image_bytes, auto_crop=auto_crop, deskew=deskew
        )
        
        # 2. Run OCR
        text, word_details, engine_used = ocr_engine.extract_text(processed_img, engine_type=engine)
        
        # 3. Encode image to base64
        output_bytes = image_processor.cv2_to_bytes(processed_img, ext=".jpg")
        base64_image = base64.b64encode(output_bytes).decode("utf-8")
        image_data_url = f"data:image/jpeg;base64,{base64_image}"
        
        return {
            "text": text,
            "engine": engine_used,
            "metadata": metadata,
            "processed_image": image_data_url,
            "words": word_details
        }
    except Exception as e:
        logger.error(f"Error processing image and OCR: {e}")
        raise HTTPException(status_code=500, detail=str(e))
