
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")


class Settings:
    APP_NAME = "E.V.E."

    LLM_API_KEY = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or ""
    )

    LLM_BASE_URL = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or "https://api.deepseek.com"
    ).rstrip("/")

    LLM_MODEL = (
        os.getenv("LLM_MODEL")
        or os.getenv("DEEPSEEK_MODEL")
        or "deepseek-chat"
    )

    FALLBACK_MODEL = os.getenv(
        "FALLBACK_MODEL", ""
    ).strip()

    REQUEST_TIMEOUT = 30
    MAX_COMPLETION_TOKENS = 400
    MAX_HISTORY_MESSAGES = 6

    RL_MAX = int(os.getenv("RL_MAX", "6"))
    RL_WINDOW = int(os.getenv("RL_WINDOW", "60"))

    GLOBAL_RL_MAX = int(
        os.getenv("GLOBAL_RL_MAX", "20")
    )

    ALLOWED_ORIGINS = [
        origin.strip().rstrip("/")
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,"
            "http://127.0.0.1:5173,"
            "https://orangecato.github.io"
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
