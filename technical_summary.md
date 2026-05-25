# Technical Summary: LensOCR Prototype

### Overview & Objectives
LensOCR is a lightweight, mobile-first prototype designed to replicate "Google Lens" document scanning workflows. It provides cross-platform camera capture/gallery upload, applies automatic computer vision preprocessing (document boundary rectification, text straightening), extracts characters, and returns editable text with clipboard, share, and speech capabilities.

---

### 🏛️ System Architecture & Data Flow
The system uses a decoupled, hybrid client-server structure:
* **Frontend**: React Native Expo (compiled for Web and Mobile). Serves as the user interaction layer. It uses `expo-image-manipulator` for local edits, manages screen states using custom state-based navigation, and caches history records in local storage using `AsyncStorage`.
* **Backend**: Python FastAPI. Performs heavy calculations (OpenCV image manipulations) and local OCR engines.
* **Unified API Payload**: The API features a custom `/api/process-all` route that processes the image and returns a single JSON object containing: the extracted text, word bounding boxes, processing metadata, and the final cropped document encoded as a Base64 Data URL. This reduces network roundtrips to one single POST request.

---

### 👁️ OpenCV Image Preprocessing Pipeline
Image preprocessing is critical for maximizing OCR accuracy. LensOCR implements a custom OpenCV pipeline (`image_processor.py`) consisting of:
1. **Otsu Binarization & Blur**: Images are converted to grayscale and blurred with a 5x5 Gaussian kernel to filter out high-frequency sensors and background noise.
2. **Auto-Cropping (Document Quad Detection)**: Canny Edge detection generates boundary coordinates. Contour analysis detects the largest quadrilateral contour utilizing `approxPolyDP` (approximating contours as a polygon with a threshold of 2% of the perimeter). If its area is > 10% of the image, the corners are ordered and warped using a **Perspective Transform matrix** ($3 \times 3$ matrix mapping the skewed page corners to a flat rectangular target sheet).
3. **Deskewing (Rotation Correction)**: To correct slant, the image is binarized using `THRESH_BINARY_INV`, and dilated with a horizontal kernel (`15x3` grid, 2 iterations) to merge individual letters into horizontal line strips. Contours are computed, and a rotated bounding box (`minAreaRect`) is fitted to each line. The median of these bounding angles represents the text skew. If it's between $0.5^{\circ}$ and $45^{\circ}$, the image is rotated using an affine transformation matrix centered on the page.

---

### ⚙️ OCR Engine Comparative Analysis

| Feature / Metric | EasyOCR (Local PyTorch) | Tesseract (Local Binary) | Cloud OCR.space API |
| :--- | :--- | :--- | :--- |
| **Accuracy** | High (Deep learning-based, handles curved/blurry text well) | Medium (Highly layout-sensitive, requires clean upright text) | High (Commercial-grade, handles multi-lingual text well) |
| **Client Resource Usage**| None (Server-side model evaluation) | None (Server-side command execution) | Minimal (Direct HTTP call from client) |
| **Server Resource Usage**| High (PyTorch GPU/CPU inference, takes ~2GB RAM) | Low (Fast C++ binary command execution) | None (Outsourced execution) |
| **Offline Execution** | Yes (Can be run locally offline) | Yes (Requires native OS compilation) | No (Requires persistent connection) |
| **Setup Complexity** | Low (Python package install) | High (Requires installing native binaries) | Very Low (HTTP request, zero local setup) |

*Decision Rationale*: For the local backend, **EasyOCR** is prioritized because it installs cleanly via pip without OS-level installations. To ensure zero-dependency startup, a **Cloud OCR direct fallback** is integrated directly in the React Native client, ensuring the app runs immediately even if the Python backend is absent.

---

### 🚀 Production Scaling & Roadmap
To scale LensOCR from a prototype to a production-grade application, the following enhancements are planned:
1. **On-Device Local Inference (Offline Mobile)**: Port text extraction directly to the phone hardware by embedding `@react-native-ml-kit/text-recognition` (on iOS/Android) or compiling **Tesseract.js** in a WebView (on Web). This eliminates server hosting costs and network latencies.
2. **Deep-Learning Document Segmentation**: Replace basic Canny/contour-based document cropping with a lightweight segmentation model (e.g. U-Net or MobileNet-SSD document edge localizers) to robustly detect sheets of paper on complex backgrounds (like white sheets on light tables).
3. **Security & GDPR Compliance**: Implement HTTPS/TLS transport encryption for uploads. Apply automatic client-side blurring for faces or credit card numbers before upload to ensure privacy.
