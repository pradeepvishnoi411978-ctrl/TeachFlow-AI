import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


@app.get("/")
def root():
    return {
        "name": "TeachFlow AI",
        "tagline": "From Teacher's Voice to Visual Learning.",
        "docs": "/docs",
    }
