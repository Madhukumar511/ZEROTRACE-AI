"""
backend/main.py
FastAPI application entry point.

Run from the project root (zzz/) with:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.engine_routes import router as engine_router
from backend.routes.model_routes import router as model_router

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Zerotrace AI — Local Profiling Engine",
    description=(
        "Energy profiling, optimization strategy evaluation, and deployment "
        "code generation for ML models. Supports local uploads and HuggingFace Hub."
    ),
    version="2.0.0",
)

# Allow the frontend (file:// or localhost:*) to reach the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Startup: ensure uploads/ and temp_models/ directories exist
# ---------------------------------------------------------------------------

UPLOADS_DIR = Path(__file__).resolve().parent.parent / "uploads"
TEMP_MODELS_DIR = Path(__file__).resolve().parent.parent / "temp_models"

@app.on_event("startup")
def _create_uploads_dir():
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n✅  Zerotrace AI backend online.")
    print(f"    Uploads directory: {UPLOADS_DIR}")
    print(f"    Temp models directory: {TEMP_MODELS_DIR}")
    print(f"    Docs:              http://127.0.0.1:8000/docs\n")

# ---------------------------------------------------------------------------
# Mount routers
# ---------------------------------------------------------------------------

app.include_router(model_router)
app.include_router(engine_router)


# ---------------------------------------------------------------------------
# Direct run (python backend/main.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
