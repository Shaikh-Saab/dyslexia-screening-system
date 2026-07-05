"""
FastAPI backend for the AI-Based Early Risk Assessment System for
Learning Disabilities (Dyslexia Screening).

Run:
    uvicorn app.main:app --reload

Then open http://127.0.0.1:8000 for the web interface,
or http://127.0.0.1:8000/docs for the interactive API docs.
"""

from __future__ import annotations

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import ScreeningService

app = FastAPI(
    title="Dyslexia Early Risk Screening API",
    description=(
        "AI-based early risk assessment of dyslexia using deep-learning "
        "handwriting analysis (CNN) and writing-pattern analysis (BERT/NLP). "
        "Screening tool only — not a medical diagnosis."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ScreeningService()

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


@app.get("/health")
def health():
    return {
        "status": "ok",
        "cnn_loaded": service.cnn is not None,
        "text_model_loaded": service.text_model is not None,
    }


@app.post("/api/screen")
async def screen(
    handwriting_image: UploadFile | None = File(default=None),
    text_sample: str | None = Form(default=None),
):
    """Screen a submission. Accepts a handwriting image, a text sample, or both."""
    image_bytes = None
    if handwriting_image is not None:
        if handwriting_image.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(415, f"Unsupported image type: {handwriting_image.content_type}")
        image_bytes = await handwriting_image.read()
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image too large (max 10 MB).")

    try:
        return service.screen(image_bytes=image_bytes, text=text_sample)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:  # pragma: no cover
        raise HTTPException(500, f"Screening failed: {exc}")


# Serve the web interface
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
