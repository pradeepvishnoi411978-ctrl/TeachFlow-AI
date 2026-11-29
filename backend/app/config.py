from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    LLM_API_KEY: Optional[str] = None
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LLM_MODEL: str = "gpt-4o-mini"

    OPENAI_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    NVIDIA_API_KEY: Optional[str] = None
    NVIDIA_BASE_URL: str = "https://integrate.api.nvidia.com/v1"
    NVIDIA_MODEL: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"

    # Speech-to-text
    WHISPER_MODEL: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"

    # Server
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def projects_dir(self) -> Path:
        path = ROOT_DIR / "projects"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def exports_dir(self) -> Path:
        path = ROOT_DIR / "exports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def assets_dir(self) -> Path:
        return ROOT_DIR / "assets"

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    def resolve_llm_config(self) -> Optional[dict]:
        """Resolve an active OpenAI-compatible Vision/Reasoning LLM endpoint if configured."""
        if self.LLM_API_KEY:
            return {
                "api_key": self.LLM_API_KEY,
                "base_url": self.LLM_BASE_URL.rstrip("/"),
                "model": self.LLM_MODEL,
                "provider": "custom",
                "supports_vision": True,
            }
        if self.OPENAI_API_KEY:
            return {
                "api_key": self.OPENAI_API_KEY,
                "base_url": "https://api.openai.com/v1",
                "model": self.LLM_MODEL or "gpt-4o-mini",
                "provider": "openai",
                "supports_vision": True,
            }
        if self.GEMINI_API_KEY:
            return {
                "api_key": self.GEMINI_API_KEY,
                "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
                "model": "gemini-2.0-flash",
                "provider": "gemini",
                "supports_vision": True,
            }
        if self.NVIDIA_API_KEY:
            return {
                "api_key": self.NVIDIA_API_KEY,
                "base_url": self.NVIDIA_BASE_URL.rstrip("/"),
                "model": self.NVIDIA_MODEL,
                "provider": "nvidia",
                "supports_vision": True,
            }
        return None


settings = Settings()
