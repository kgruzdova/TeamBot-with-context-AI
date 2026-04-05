import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    pinecone_api_key: str
    pinecone_index_name: str
    openai_api_key: str
    openai_base_url: str
    openai_chat_model: str
    openai_embedding_model: str
    embedding_dimension: int
    pinecone_namespace_prefix: str
    retrieval_top_k: int
    generation_temperature: float


def _get_env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        if default is None:
            raise RuntimeError(f"Missing required environment variable: {name}")
        return default
    return value.strip().strip("\"'")


def _get_env_int(name: str, default: int) -> int:
    return int(_get_env(name, str(default)))


def _get_env_float(name: str, default: float) -> float:
    return float(_get_env(name, str(default)))


def load_settings() -> Settings:
    # Always load .env from project root (directory of this file).
    env_path = Path(__file__).resolve().with_name(".env")
    load_dotenv(dotenv_path=env_path, override=False)

    return Settings(
        telegram_bot_token=_get_env("TELEGRAM_BOT_TOKEN"),
        pinecone_api_key=_get_env("PINECONE_API_KEY"),
        pinecone_index_name=_get_env("PINECONE_INDEX_NAME", "longtermmemory"),
        openai_api_key=_get_env("OPENAI_API_KEY"),
        openai_base_url=_get_env("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1"),
        openai_chat_model=_get_env("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        openai_embedding_model=_get_env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        embedding_dimension=_get_env_int("EMBEDDING_DIMENSION", 1536),
        pinecone_namespace_prefix=_get_env("PINECONE_NAMESPACE_PREFIX", "TEAMBot"),
        retrieval_top_k=_get_env_int("RETRIEVAL_TOP_K", 8),
        generation_temperature=_get_env_float("GENERATION_TEMPERATURE", 0.2),
    )

