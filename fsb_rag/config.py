from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

SOURCE_URL = "https://www.fsb.org/uploads/P151026-1.pdf"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    openrouter_api_key: str = ""
    answer_model: str = "nvidia/nemotron-3.5-lightning:free"
    fallback_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    daily_cap: int = 40
    per_visitor_cap: int = 5

    pdf_path: Path = ROOT / "data" / "fsb_sound_practices.pdf"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"


settings = Settings()
