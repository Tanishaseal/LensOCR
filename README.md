# LensOCR

LensOCR is a simple Image-to-Text Converter app. It lets you take a photo of a document (or pick one from your gallery) and turns it into text you can edit, copy, or listen to!

## Features
- **Scan & Extract:** Take a photo or upload an image to get the text.
- **Edit & Adjust:** Manually crop and rotate images before extracting text.
- **Text-to-Speech:** Listen to the extracted text out loud.
- **Share & Copy:** Easily copy the text or share it to other apps.
- **Offline History:** See your past scans anytime.

## How to Run

There are three ways to use the app (configurable in Settings):
1. **Mock Mode:** Easiest! Just needs Node.js. Gives an instant preview without needing a backend server.
2. **Cloud Mode:** Needs Node.js and internet. Uses a free cloud service to read text.
3. **Hybrid Mode:** Full local experience. Needs Python and Node.js.

### Quick Setup (Frontend only for Mock/Cloud mode)
1. Go to the frontend folder: `cd frontend`
2. Install dependencies: `npm install`
3. Start the app: `npm run web` (or `npx expo start` for mobile)

*(For Hybrid Mode, you'll also need to run the Python backend in the `backend/` folder using `uvicorn main:app --port 8000` after installing `requirements.txt`.)*
