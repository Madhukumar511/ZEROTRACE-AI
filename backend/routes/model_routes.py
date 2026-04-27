"""
backend/routes/model_routes.py

API endpoint for local model loading:
  POST /api/load-local-model   — multipart file upload

Returns: { success, model_name, params_b, warning?, error? }
"""

from __future__ import annotations

import asyncio
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, File, UploadFile

from backend.services.model_loader import load_local_model_file

router = APIRouter()

# One background thread for blocking I/O (torch.load, file parsing)
_executor = ThreadPoolExecutor(max_workers=1)

# Uploads directory — created by main.py at startup
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"


# ---------------------------------------------------------------------------
# POST /api/load-local-model
# ---------------------------------------------------------------------------

@router.post("/api/load-local-model")
async def upload_local_model(model_file: UploadFile = File(...)):
    """
    Accept any supported model file, save it to /uploads/, parse it,
    update global state, then delete the temp file.

    Supported formats:
      .gguf  .safetensors  .pt  .pth  .bin  .onnx
      .pkl  .pickle  .tflite  .keras  .h5  .zip
    """
    filename  = model_file.filename or "uploaded_model"
    save_path = UPLOADS_DIR / filename

    # Stream to disk
    try:
        with open(save_path, "wb") as out:
            shutil.copyfileobj(model_file.file, out)
    except Exception as exc:
        return {"success": False, "error": f"Failed to save uploaded file: {exc}"}

    # Parse in a thread so the FastAPI event loop stays responsive
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            _executor,
            load_local_model_file,
            str(save_path),
            filename,
        )
    finally:
        # Always clean up the uploaded temp file
        try:
            os.remove(save_path)
        except OSError:
            pass

    return result
