import cv2
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def bytes_to_cv2(image_bytes: bytes) -> np.ndarray:
    """Convert raw image bytes to an OpenCV BGR image."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes into an image.")
    return image

def cv2_to_bytes(image: np.ndarray, ext: str = ".jpg") -> bytes:
    """Convert an OpenCV image back to raw bytes."""
    success, encoded_img = cv2.imencode(ext, image)
    if not success:
        raise ValueError("Could not encode image to bytes.")
    return encoded_img.tobytes()

def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points for perspective transform:
    [top-left, top-right, bottom-right, bottom-left]
    """
    pts = pts.reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has the minimum sum, bottom-right has the maximum sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right has the minimum difference, bottom-left has the maximum difference
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect

def get_perspective_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply perspective transform to warp the document contour to a flat sheet."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Compute width of the new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # Compute height of the new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # Set destination points for the top-down view
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # Compute perspective transform matrix and warp image
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def auto_crop_document(image: np.ndarray) -> np.ndarray:
    """
    Detect the document boundary, crop it, and warp perspective.
    Falls back to the original image if no quadrilateral is found.
    """
    try:
        orig = image.copy()
        height, width = image.shape[:2]
        
        # 1. Preprocess: Grayscale, Blur, Canny Edges
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Using Otsu's thresholding to generate edge inputs or adaptive Canny
        edged = cv2.Canny(blurred, 75, 200)
        
        # Dilate edges to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edged, kernel, iterations=2)

        # 2. Find contours
        contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        doc_contour = None
        for c in contours:
            # Approximate the contour
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)

            # If our approximated contour has four points, we've found our document
            if len(approx) == 4:
                # Ensure the contour area is reasonably large (e.g., > 10% of total image)
                if cv2.contourArea(c) > (width * height * 0.1):
                    doc_contour = approx
                    break

        if doc_contour is not None:
            logger.info("Document boundary successfully detected. Warping perspective...")
            return get_perspective_transform(orig, doc_contour)
        else:
            logger.info("No clear 4-point document contour found. Skipping auto-crop.")
            return orig
    except Exception as e:
        logger.error(f"Error during auto-crop: {e}")
        return image

def compute_skew_angle(image: np.ndarray) -> float:
    """
    Compute skew angle of text lines in the image.
    Uses horizontal text alignments/contours to find the overall slant.
    """
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Binarize text (white text on black background)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        
        # Dilate text lines horizontally to merge characters into words/lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        # Find contours of lines
        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        angles = []
        for c in contours:
            if cv2.contourArea(c) < 100:  # Skip small noise
                continue
            
            # Fit a minAreaRect
            rect = cv2.minAreaRect(c)
            angle = rect[-1]
            
            # OpenCV minAreaRect returns angle in range [-90, 0) or [0, 90] depending on version
            # Let's adjust to get the skew relative to horizontal
            if angle < -45:
                angle = -(90 + angle)
            elif angle > 45:
                angle = 90 - angle
            
            angles.append(angle)
            
        if not angles:
            return 0.0
            
        # Use median angle to ignore outliers
        median_angle = float(np.median(angles))
        return median_angle
    except Exception as e:
        logger.error(f"Error computing skew angle: {e}")
        return 0.0

def deskew_image(image: np.ndarray) -> np.ndarray:
    """Detect skew angle and rotate image to straighten it."""
    try:
        angle = compute_skew_angle(image)
        # Avoid rotating for tiny angles (less than 0.5 deg) or extreme angles
        if abs(angle) < 0.5 or abs(angle) > 45:
            logger.info(f"Skew angle ({angle:.2f} deg) is negligible or extreme. Skipping deskew.")
            return image
            
        logger.info(f"Deskewing image by {angle:.2f} degrees...")
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Perform rotation
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        # Add white padding to empty space
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        return rotated
    except Exception as e:
        logger.error(f"Error during deskew: {e}")
        return image

def preprocess_image(image_bytes: bytes, auto_crop: bool = True, deskew: bool = True) -> tuple[np.ndarray, dict]:
    """
    Run full preprocessing pipeline on raw image bytes.
    Returns the processed OpenCV image and metadata metrics.
    """
    img = bytes_to_cv2(image_bytes)
    h_orig, w_orig = img.shape[:2]
    
    metadata = {
        "original_width": w_orig,
        "original_height": h_orig,
        "auto_crop_applied": False,
        "deskew_applied": False,
        "skew_angle": 0.0
    }
    
    if auto_crop:
        cropped = auto_crop_document(img)
        # Check if the shape changed (if it changed, crop was applied)
        if cropped.shape != img.shape:
            img = cropped
            metadata["auto_crop_applied"] = True
            
    if deskew:
        angle = compute_skew_angle(img)
        metadata["skew_angle"] = angle
        if abs(angle) >= 0.5 and abs(angle) <= 45:
            img = deskew_image(img)
            metadata["deskew_applied"] = True
            
    h_proc, w_proc = img.shape[:2]
    metadata["processed_width"] = w_proc
    metadata["processed_height"] = h_proc
    
    return img, metadata
