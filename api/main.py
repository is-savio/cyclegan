"""
api/main.py — FastAPI endpoint for CycleGAN image translation.
Run: uvicorn main:app --reload --port 8000  (from inside api/)
"""
import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from inference import translate_image

app = FastAPI()

# Allows your frontend (running on a different port/origin) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # fine for local/demo use; restrict in a real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/translate")
async def translate(image: UploadFile = File(...), direction: str = Form(...)):
    if direction not in ("AtoB", "BtoA"):
        raise HTTPException(status_code=400, detail="direction must be 'AtoB' or 'BtoA'")

    image_bytes = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read uploaded file as an image")

    result_image = translate_image(pil_image, direction=direction)

    buffer = io.BytesIO()
    result_image.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="image/png")