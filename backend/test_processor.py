import sys
import os
import cv2
import numpy as np

# Add backend directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import image_processor

def create_mock_skewed_document() -> bytes:
    """Create a simulated image representing a sheet of paper skewed on a dark surface."""
    # 1. Start with a dark background (table surface)
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    img[:, :] = (30, 30, 30) # Dark gray

    # 2. Draw a white skewed rectangle (the sheet of paper)
    doc_w, doc_h = 350, 500
    pts = np.array([
        [-doc_w//2, -doc_h//2],
        [doc_w//2, -doc_h//2],
        [doc_w//2, doc_h//2],
        [-doc_w//2, doc_h//2]
    ], dtype=np.float32)

    # Rotate corners by 15 degrees skew
    angle = 15.0
    rad = np.radians(angle)
    c, s = np.cos(rad), np.sin(rad)
    R = np.array([[c, -s], [s, c]])
    rotated_pts = np.dot(pts, R.T)

    # Translate to image center
    center = np.array([400, 400])
    final_pts = (rotated_pts + center).astype(np.int32)

    # Draw the document shape
    cv2.fillPoly(img, [final_pts], (255, 255, 255))

    # 3. Add simulated text rows (black thin lines) inside the paper
    text_c = np.array([400, 400])
    line_w, line_h = 240, 8
    
    for y_offset in range(-200, 200, 40):
        line_pts = np.array([
            [-line_w//2, y_offset],
            [line_w//2, y_offset],
            [line_w//2, y_offset + line_h],
            [-line_w//2, y_offset + line_h]
        ], dtype=np.float32)
        
        rot_line = np.dot(line_pts, R.T) + text_c
        cv2.fillPoly(img, [rot_line.astype(np.int32)], (50, 50, 50))

    # Encode to jpeg bytes
    _, encoded = cv2.imencode('.jpg', img)
    return encoded.tobytes()

def create_mock_skewed_text_page() -> bytes:
    """Create a simulated cropped white page with text lines skewed at 15 degrees."""
    paper = np.ones((600, 450, 3), dtype=np.uint8) * 255 # clean white page
    
    # Draw horizontal text blocks
    for y in range(60, 540, 40):
        # Draw paragraph-like lines of different lengths
        cv2.rectangle(paper, (40, y), (360, y + 8), (40, 40, 40), -1)
        cv2.rectangle(paper, (40, y + 15), (280, y + 21), (60, 60, 60), -1)
        
    # Rotate the text sheet by -12 degrees to simulate skew
    angle = -12.0
    (h, w) = paper.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    paper_rotated = cv2.warpAffine(paper, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    
    _, encoded = cv2.imencode('.jpg', paper_rotated)
    return encoded.tobytes()

def run_test():
    test_dir = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # TEST 1: Auto-Crop (Perspective Warp)
    # ==========================================
    print("Generating simulated skewed document image...")
    image_bytes = create_mock_skewed_document()
    
    orig_path = os.path.join(test_dir, "test_input_skewed.jpg")
    with open(orig_path, "wb") as f:
        f.write(image_bytes)
    print(f"Saved test input image to: {orig_path}")

    print("\n--- TEST 1: Auto-Crop & Warping ---")
    processed_crop, metadata_crop = image_processor.preprocess_image(
        image_bytes, auto_crop=True, deskew=False
    )
    
    print(f"Original Size: {metadata_crop['original_width']}x{metadata_crop['original_height']}")
    print(f"Processed Size: {metadata_crop['processed_width']}x{metadata_crop['processed_height']}")
    print(f"Auto-Crop Applied: {metadata_crop['auto_crop_applied']}")
    print(f"Post-crop Skew Angle: {metadata_crop['skew_angle']:.2f} degrees (should be near 0 due to warping)")
    
    assert metadata_crop['auto_crop_applied'] is True, "Pipeline failed to detect and warp crop the document boundary."
    
    out_crop_path = os.path.join(test_dir, "test_output_cropped.jpg")
    cv2.imwrite(out_crop_path, processed_crop)
    print(f"Saved cropped document to: {out_crop_path}")

    # ==========================================
    # TEST 2: Deskew Only (Text alignment)
    # ==========================================
    print("\nGenerating simulated skewed text page...")
    page_bytes = create_mock_skewed_text_page()
    
    page_path = os.path.join(test_dir, "test_input_page.jpg")
    with open(page_path, "wb") as f:
        f.write(page_bytes)
    print(f"Saved test text page to: {page_path}")

    print("\n--- TEST 2: Deskewing (Cropped Page) ---")
    processed_skew, metadata_skew = image_processor.preprocess_image(
        page_bytes, auto_crop=False, deskew=True
    )
    
    print(f"Deskew Applied: {metadata_skew['deskew_applied']}")
    print(f"Detected Skew Angle: {metadata_skew['skew_angle']:.2f} degrees (should be around 12 degrees)")
    
    assert metadata_skew['deskew_applied'] is True, "Pipeline failed to deskew the page."
    # We rotated by -12.0 degrees, so the text skew angle is around 12.0 or -12.0 degrees depending on axis convention
    assert abs(abs(metadata_skew['skew_angle']) - 12.0) < 3.0, f"Detected skew angle ({metadata_skew['skew_angle']:.2f}) was inaccurate (expected ~12.0°)."

    out_skew_path = os.path.join(test_dir, "test_output_deskewed.jpg")
    cv2.imwrite(out_skew_path, processed_skew)
    print(f"Saved deskewed document to: {out_skew_path}")

    print("\nALL TESTS PASSED: Preprocessing algorithms verified successfully!")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"\nFAILURE: Test encountered an error: {e}")
        sys.exit(1)
