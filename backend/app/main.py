import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.projects import router as projects_router

app = FastAPI(
    title="TeachFlow AI API",
    description="Automated Educational Annotation & Synchronized Video Generation Pipeline",
    version="1.0.0",
)

_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
if not _raw_origins or _raw_origins == "*":
    _allowed_origins = ["*"]
    _allow_credentials = False
else:
    _allowed_origins = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]
    _allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(projects_router)

frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend_dist.is_dir():
    index_html = frontend_dist / "index.html"

    @app.exception_handler(404)
    async def spa_404_handler(request, exc):
        if not request.url.path.startswith("/api") and index_html.is_file():
            return FileResponse(index_html)
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
