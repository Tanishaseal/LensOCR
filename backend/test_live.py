"""
test_live.py - End-to-end live test for the LensOCR FastAPI backend.
Sends the pre-generated skewed test image to the running Uvicorn server
using multipart/form-data (matching the actual FastAPI endpoint signatures).
"""
import sys
import os
import json
import urllib.request
import urllib.parse
import uuid

BASE_URL = "http://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# Minimal multipart/form-data encoder (stdlib only, no requests library)
# ---------------------------------------------------------------------------
def encode_multipart(fields: dict, files: dict) -> tuple:
    """
    Returns (body_bytes, content_type_header_value).
    fields: {name: str_value}
    files:  {name: (filename, bytes, content_type)}
    """
    boundary = uuid.uuid4().hex
    ctype = "multipart/form-data; boundary=" + boundary
    parts = []

    for name, value in fields.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    for name, (filename, data, mime) in files.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: {mime}\r\n\r\n"
            ).encode("utf-8")
            + data
            + b"\r\n"
        )

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), ctype


def get(path):
    url = BASE_URL + path
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def post_multipart(path, fields, files):
    """POST multipart and parse JSON response."""
    body, ctype = encode_multipart(fields, files)
    req = urllib.request.Request(
        BASE_URL + path,
        data=body,
        headers={"Content-Type": ctype},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def post_multipart_raw(path, fields, files):
    """POST multipart and return (raw_bytes, content_type)."""
    body, ctype = encode_multipart(fields, files)
    req = urllib.request.Request(
        BASE_URL + path,
        data=body,
        headers={"Content-Type": ctype},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read(), resp.headers.get("Content-Type", "")


def separator(title=""):
    print("\n" + "=" * 60)
    if title:
        print("  " + title)
        print("=" * 60)


def main():
    test_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(test_dir, "test_input_skewed.jpg")

    if not os.path.exists(img_path):
        print("ERROR: test_input_skewed.jpg not found -- run test_processor.py first.")
        sys.exit(1)

    raw = open(img_path, "rb").read()

    # ── TEST 1: Health Check ─────────────────────────────────────────────────
    separator("TEST 1: GET / -- Health Check")
    try:
        health = get("/")
        print("  status              : " + health["status"])
        print("  api                 : " + health["api"])
        print("  easyocr_available   : " + str(health["engines"]["easyocr_available"]))
        print("  tesseract_available : " + str(health["engines"]["pytesseract_available"]))
        assert health["status"] == "online", "Server not online!"
        print("\n  [PASS]")
    except Exception as exc:
        print("  [FAIL]: " + str(exc))
        sys.exit(1)

    # ── TEST 2: POST /api/process-all (mock engine) ──────────────────────────
    separator("TEST 2: POST /api/process-all -- Mock Engine (auto-crop + deskew)")
    try:
        resp = post_multipart(
            "/api/process-all",
            fields={"auto_crop": "true", "deskew": "true", "engine": "mock"},
            files={"file": ("test.jpg", raw, "image/jpeg")},
        )

        assert "text" in resp,            "Missing 'text'"
        assert "processed_image" in resp, "Missing 'processed_image'"
        assert "metadata" in resp,        "Missing 'metadata'"
        assert "words" in resp,           "Missing 'words'"

        meta = resp["metadata"]
        print("  Engine used         : " + str(resp["engine"]))
        print("  Original size       : "
              + str(meta.get("original_width")) + "x" + str(meta.get("original_height")))
        print("  Processed size      : "
              + str(meta.get("processed_width")) + "x" + str(meta.get("processed_height")))
        print("  Auto-crop applied   : " + str(meta.get("auto_crop_applied")))
        print("  Deskew applied      : " + str(meta.get("deskew_applied")))
        print("  Skew angle          : " + str(round(meta.get("skew_angle", 0.0), 2)) + " deg")
        print("  Word count          : " + str(len(resp["words"])))
        print("  Base64 image chars  : " + str(len(resp["processed_image"])))
        preview = resp["text"][:250].strip().replace("\n", "\n  ")
        print("\n  --- Extracted text (first 250 chars) ---")
        print("  " + preview)
        print("\n  [PASS]")
    except Exception as exc:
        print("  [FAIL]: " + str(exc))
        sys.exit(1)

    # ── TEST 3: POST /api/preprocess (standalone) ────────────────────────────
    separator("TEST 3: POST /api/preprocess -- Standalone Preprocessor")
    try:
        data, content_type = post_multipart_raw(
            "/api/preprocess",
            fields={"auto_crop": "true", "deskew": "false"},
            files={"file": ("test.jpg", raw, "image/jpeg")},
        )
        assert len(data) > 1000, "Response too small to be a valid JPEG"
        assert "image" in content_type, "Expected image content-type, got: " + content_type
        print("  Content-Type        : " + content_type)
        print("  Response size       : " + str(len(data)) + " bytes (JPEG)")
        # Verify JPEG magic bytes
        assert data[:2] == b'\xff\xd8', "Response is not a valid JPEG"
        print("  JPEG magic bytes    : FF D8 (valid)")
        print("\n  [PASS]")
    except Exception as exc:
        print("  [FAIL]: " + str(exc))
        sys.exit(1)

    # ── TEST 4: POST /api/ocr (mock engine) ──────────────────────────────────
    separator("TEST 4: POST /api/ocr -- OCR-only endpoint")
    try:
        resp = post_multipart(
            "/api/ocr",
            fields={"engine": "mock"},
            files={"file": ("test.jpg", raw, "image/jpeg")},
        )

        assert "text" in resp,   "Missing 'text'"
        assert "engine" in resp, "Missing 'engine'"
        assert "words" in resp,  "Missing 'words'"

        print("  Engine used   : " + str(resp["engine"]))
        print("  Words found   : " + str(len(resp["words"])))
        print("  Text (50 ch)  : " + resp["text"][:50].strip())
        print("\n  [PASS]")
    except Exception as exc:
        print("  [FAIL]: " + str(exc))
        sys.exit(1)

    separator("ALL LIVE TESTS PASSED")
    print("  Backend  -> http://127.0.0.1:8000")
    print("  Frontend -> http://localhost:8081  (Expo web)")
    print()


if __name__ == "__main__":
    main()
