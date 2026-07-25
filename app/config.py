"""
Centralized application configuration.

All settings are sourced from environment variables (see .env.example),
with sane defaults for local development. Config is selected via the
FLASK_ENV environment variable and applied in the app factory.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file if present (no-op in production
# environments where real env vars are injected by the platform).
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration shared by all environments."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-me")

    # --- Model settings ---
    MODEL_PATH = os.environ.get(
        "MODEL_PATH", str(BASE_DIR / "models" / "dr_effnet_model.h5")
    )
    IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", 224))
    CLASS_NAMES = [
        "No_DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative_DR",
    ]

    # --- Upload settings ---
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER", str(BASE_DIR / "app" / "static" / "uploads")
    )
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
    MAX_CONTENT_LENGTH_MB = int(os.environ.get("MAX_CONTENT_LENGTH_MB", 10))
    MAX_CONTENT_LENGTH = MAX_CONTENT_LENGTH_MB * 1024 * 1024  # bytes, enforced by Flask

    # --- Server ---
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", 5000))

    @staticmethod
    def init_app(app):
        """Hook for environment-specific setup (e.g., logging handlers)."""
        # Ensure the upload directory exists at startup.
        Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False

    @staticmethod
    def init_app(app):
        Config.init_app(app)
        if app.config["SECRET_KEY"] == "dev-secret-key-change-me":
            raise RuntimeError(
                "SECRET_KEY must be set to a secure value in production "
                "(set the SECRET_KEY environment variable)."
            )


class TestingConfig(Config):
    TESTING = True
    DEBUG = True
    UPLOAD_FOLDER = str(BASE_DIR / "tests" / "tmp_uploads")
    # Tests should not require a real trained model file on disk.
    MODEL_PATH = os.environ.get("TEST_MODEL_PATH", Config.MODEL_PATH)


config_by_name = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
    "default": DevelopmentConfig,
}


def get_config(env_name: str | None = None):
    """Resolve a config class from an environment name (falls back to FLASK_ENV)."""
    env_name = env_name or os.environ.get("FLASK_ENV", "default")
    return config_by_name.get(env_name, DevelopmentConfig)
