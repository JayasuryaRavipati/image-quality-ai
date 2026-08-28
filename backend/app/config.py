from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IQ_", env_file=".env", extra="ignore")

    app_name: str = "Image Quality & Defect Detection API"
    environment: str = "development"
    database_url: str = f"sqlite:///{BASE_DIR / 'data' / 'app.db'}"
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    model_path: Path = BASE_DIR / "models" / "quality_model.joblib"
    max_upload_mb: float = 20.0
    max_batch_files: int = 12
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://localhost:8080"
    log_level: str = "INFO"
    inference_workers: int = 2

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


settings = Settings()
