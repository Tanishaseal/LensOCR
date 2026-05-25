import sys
import os
from fastapi.testclient import TestClient

# Add backend directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import app

client = TestClient(app)

def test_api_endpoints():
    test_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(test_dir, "test_input_skewed.jpg")
    
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found. Run test_processor.py first.")
        sys.exit(1)
        
    with open(img_path, "rb") as f:
        file_bytes = f.read()

    print("Testing GET / ...")
    response_root = client.get("/")
    assert response_root.status_code == 200
    print("GET / passed:", response_root.json())

    print("\nTesting POST /api/process-all (Unified preprocessor + OCR)...")
    response_process = client.post(
        "/api/process-all",
        files={"file": ("test.jpg", file_bytes, "image/jpeg")},
        data={"auto_crop": "true", "deskew": "true", "engine": "mock"}
    )
    
    assert response_process.status_code == 200, f"Failed with status: {response_process.status_code}"
    
    data = response_process.json()
    assert "text" in data, "Response missing 'text' field"
    assert "processed_image" in data, "Response missing 'processed_image' field"
    assert "metadata" in data, "Response missing 'metadata' field"
    assert "words" in data, "Response missing 'words' field"
    
    print("POST /api/process-all passed!")
    print(f"  Engine Used: {data['engine']}")
    print(f"  Processed image size: {len(data['processed_image'])} characters (Base64)")
    print(f"  Extracted text sample:\n{data['text'][:120]}...")
    
    print("\nSUCCESS: All FastAPI endpoints verified successfully!")

if __name__ == "__main__":
    try:
        test_api_endpoints()
    except Exception as e:
        print(f"\nFAILURE: API test encountered an error: {e}")
        sys.exit(1)
