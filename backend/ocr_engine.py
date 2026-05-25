import logging
import requests
import json
import cv2
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy loading flags for local engines
EASYOCR_AVAILABLE = False
PYTESSERACT_AVAILABLE = False

try:
    import easyocr
    EASYOCR_AVAILABLE = True
    logger.info("EasyOCR dependency detected. Will initialize lazily on first OCR call.")
except ImportError:
    logger.info("EasyOCR dependency not found. EasyOCR mode will be unavailable.")

try:
    import pytesseract
    # Check if tesseract binary is actually in path
    try:
        pytesseract.get_tesseract_version()
        PYTESSERACT_AVAILABLE = True
        logger.info("Tesseract binary detected. Pytesseract mode will be available.")
    except Exception:
        logger.info("Tesseract binary not found in PATH. Pytesseract will be unavailable.")
except ImportError:
    logger.info("pytesseract python wrapper not found. Pytesseract will be unavailable.")

# Global state for lazy-loaded EasyOCR reader
_easyocr_reader = None

def get_easyocr_reader():
    """Lazily initialize the EasyOCR reader to speed up FastAPI startup."""
    global _easyocr_reader
    if _easyocr_reader is None:
        if not EASYOCR_AVAILABLE:
            raise RuntimeError("EasyOCR is not installed or available.")
        logger.info("Initializing EasyOCR Reader (English)...")
        # Downloads/loads model files on first invocation
        _easyocr_reader = easyocr.Reader(['en'], gpu=False)
    return _easyocr_reader

def extract_text_easyocr(image: np.ndarray) -> tuple[str, list]:
    """Extract text using local EasyOCR reader."""
    reader = get_easyocr_reader()
    # EasyOCR expects RGB or grayscale. OpenCV reads BGR, so convert.
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = reader.readtext(rgb_image)
    
    full_text = []
    word_details = []
    
    for bbox, text, prob in results:
        full_text.append(text)
        # Convert bounding box to simple [x, y, w, h] format
        pts = np.array(bbox, dtype=np.int32)
        x = int(np.min(pts[:, 0]))
        y = int(np.min(pts[:, 1]))
        w = int(np.max(pts[:, 0]) - x)
        h = int(np.max(pts[:, 1]) - y)
        
        word_details.append({
            "text": text,
            "confidence": float(prob),
            "bounding_box": [x, y, w, h]
        })
        
    return "\n".join(full_text), word_details

def extract_text_tesseract(image: np.ndarray) -> tuple[str, list]:
    """Extract text using local Pytesseract."""
    if not PYTESSERACT_AVAILABLE:
        raise RuntimeError("Pytesseract is not available on this system.")
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Run pytesseract OCR to get full text
    full_text = pytesseract.image_to_string(rgb_image)
    
    # Run pytesseract OCR to get bounding boxes (TSV data format)
    data = pytesseract.image_to_data(rgb_image, output_type=pytesseract.Output.DICT)
    
    word_details = []
    n_boxes = len(data['text'])
    for i in range(n_boxes):
        text = data['text'][i].strip()
        confidence = float(data['conf'][i]) / 100.0 if 'conf' in data else 1.0
        if text:  # Keep only non-empty words
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            word_details.append({
                "text": text,
                "confidence": confidence,
                "bounding_box": [x, y, w, h]
            })
            
    return full_text.strip(), word_details

def extract_text_cloud(image: np.ndarray, api_key: str = "donotdelete") -> tuple[str, list]:
    """
    Extract text using Cloud OCR (OCR.space free API tier).
    Works without any local dependencies or binaries.
    """
    try:
        # Encode OpenCV image to JPEG bytes
        success, encoded_img = cv2.imencode(".jpg", image)
        if not success:
            raise ValueError("Could not encode image for cloud OCR.")
        image_bytes = encoded_img.tobytes()
        
        # Call OCR.space API
        # OCR.space supports a default api_key (e.g. K81234567888957 or 'donotdelete')
        # We use a reliable public key or the default.
        url = "https://api.ocr.space/parse/image"
        files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
        data = {
            "apikey": api_key,
            "language": "eng",
            "isOverlayRequired": "true"
        }
        
        logger.info("Sending request to Cloud OCR API (OCR.space)...")
        response = requests.post(url, files=files, data=data, timeout=15)
        response_json = response.json()
        
        if response_json.get("OCRExitCode") != 1:
            error_message = response_json.get("ErrorMessage", ["Unknown OCR.space API error"])[0]
            raise RuntimeError(f"Cloud OCR API Error: {error_message}")
            
        parsed_results = response_json.get("ParsedResults", [])
        if not parsed_results:
            return "", []
            
        full_text = parsed_results[0].get("ParsedText", "")
        
        # Extract word-level details
        word_details = []
        text_overlay = parsed_results[0].get("TextOverlay", {})
        lines = text_overlay.get("Lines", [])
        
        for line in lines:
            words = line.get("Words", [])
            for w in words:
                text = w.get("WordText", "")
                left = int(w.get("Left", 0))
                top = int(w.get("Top", 0))
                width = int(w.get("Width", 0))
                height = int(w.get("Height", 0))
                
                word_details.append({
                    "text": text,
                    "confidence": 1.0, # OCR.space free tier doesn't return character-level confidence
                    "bounding_box": [left, top, width, height]
                })
                
        return full_text, word_details
    except Exception as e:
        logger.error(f"Cloud OCR extraction failed: {e}")
        # Re-raise to let the main router handle fallbacks
        raise e

def extract_text_mock(image: np.ndarray) -> tuple[str, list]:
    """
    Mock OCR engine returning a template text.
    Ensures zero dependency execution.
    """
    logger.info("Running OCR in Mock mode...")
    mock_text = (
        "IMAGE-TO-TEXT CONVERTER PROTOTYPE\n\n"
        "This is a demonstration of the Google Lens style prototype app.\n"
        "No backend dependencies or external network queries are active.\n\n"
        "Key Features:\n"
        "1. Real-time Camera Capture\n"
        "2. OpenCV Image Preprocessing (Auto-Crop & Deskew)\n"
        "3. Multi-Engine OCR Fallback Pipeline\n"
        "4. Copy, Edit & Native Share System\n\n"
        "Ready for local execution and internship review!"
    )
    
    # Generate some mock word details (simulate text layout)
    word_details = []
    lines = mock_text.split("\n")
    h, w = image.shape[:2]
    
    y_offset = int(h * 0.1)
    line_h = int(h * 0.08)
    
    for line in lines:
        words = line.split(" ")
        x_offset = int(w * 0.1)
        for word in words:
            if not word:
                continue
            word_w = int(w * 0.08)
            word_details.append({
                "text": word,
                "confidence": 0.99,
                "bounding_box": [x_offset, y_offset, word_w, line_h - 10]
            })
            x_offset += word_w + 10
        y_offset += line_h
        
    return mock_text, word_details

def extract_text(image: np.ndarray, engine_type: str = "auto") -> tuple[str, list, str]:
    """
    Unified entrypoint for OCR text extraction.
    Automatically handles engine fallbacks if 'auto' or default is selected.
    Returns: (extracted_text, word_details, actual_engine_used)
    """
    engine_type = engine_type.lower()
    
    if engine_type == "easyocr":
        if EASYOCR_AVAILABLE:
            try:
                text, details = extract_text_easyocr(image)
                return text, details, "EasyOCR"
            except Exception as e:
                logger.error(f"EasyOCR failed: {e}. Falling back to Cloud OCR.")
        else:
            logger.warning("EasyOCR requested but unavailable. Falling back.")
            
    if engine_type == "tesseract":
        if PYTESSERACT_AVAILABLE:
            try:
                text, details = extract_text_tesseract(image)
                return text, details, "Tesseract"
            except Exception as e:
                logger.error(f"Pytesseract failed: {e}. Falling back to Cloud OCR.")
        else:
            logger.warning("Pytesseract requested but unavailable. Falling back.")

    if engine_type == "cloud":
        try:
            text, details = extract_text_cloud(image)
            return text, details, "Cloud OCR"
        except Exception as e:
            logger.error(f"Cloud OCR failed: {e}. Falling back to Mock.")

    # Auto-mode execution hierarchy
    if engine_type == "auto" or engine_type not in ["easyocr", "tesseract", "cloud", "mock"]:
        # 1. Try EasyOCR
        if EASYOCR_AVAILABLE:
            try:
                text, details = extract_text_easyocr(image)
                return text, details, "EasyOCR (Auto)"
            except Exception as e:
                logger.error(f"EasyOCR auto-attempt failed: {e}")
                
        # 2. Try Pytesseract
        if PYTESSERACT_AVAILABLE:
            try:
                text, details = extract_text_tesseract(image)
                return text, details, "Tesseract (Auto)"
            except Exception as e:
                logger.error(f"Pytesseract auto-attempt failed: {e}")
                
        # 3. Try Cloud OCR
        try:
            text, details = extract_text_cloud(image)
            return text, details, "Cloud OCR (Auto)"
        except Exception as e:
            logger.error(f"Cloud OCR auto-attempt failed: {e}")

    # Fallback / Mock execution
    text, details = extract_text_mock(image)
    return text, details, "Mock Engine"
