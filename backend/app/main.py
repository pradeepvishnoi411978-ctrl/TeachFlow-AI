from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.projects import router as projects_router
from app.config import settings

app = FastAPI(
    title="TeachFlow AI API",
    description="Automated Educational Annotation & Synchronized Video Generation Pipeline",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects_router)


@app.get("/")
def root():
    return {
        "name": "TeachFlow AI",
        "tagline": "From Teacher's Voice to Visual Learning.",
        "docs": "/docs",
    }
