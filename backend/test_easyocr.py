import easyocr
import traceback
try:
    print("Downloading EasyOCR model...")
    reader = easyocr.Reader(['en'], gpu=False)
    print("EasyOCR model downloaded and initialized successfully!")
except Exception as e:
    print("Error initializing EasyOCR:")
    traceback.print_exc()
