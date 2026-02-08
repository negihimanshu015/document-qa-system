"""Application configuration loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os


class SettingsError(RuntimeError):
    """Raised when configuration is missing or invalid."""


def _maybe_load_dotenv() -> None:
    """Optionally load a local `.env` file when python-dotenv is installed."""

    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return

    load_dotenv(override=False)


def _env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value if value else None


def _required(name: str) -> str:
    value = _env(name)
    if value is None:
        raise SettingsError(f"Missing required environment variable: {name}")
    return value


def _as_bool(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    if v in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise SettingsError(f"Invalid boolean value: {value!r}")


def _as_int(value: str | None, *, default: int, min_value: int | None = None) -> int:
    if value is None:
        result = default
    else:
        try:
            result = int(value)
        except ValueError as exc:
            raise SettingsError(f"Invalid integer value: {value!r}") from exc

    if min_value is not None and result < min_value:
        raise SettingsError(f"Integer value must be >= {min_value}. Got {result}.")
    return result


def _as_float(
    value: str | None, *, default: float, min_value: float | None = None, max_value: float | None = None
) -> float:
    if value is None:
        result = default
    else:
        try:
            result = float(value)
        except ValueError as exc:
            raise SettingsError(f"Invalid float value: {value!r}") from exc

    if min_value is not None and result < min_value:
        raise SettingsError(f"Float value must be >= {min_value}. Got {result}.")
    if max_value is not None and result > max_value:
        raise SettingsError(f"Float value must be <= {max_value}. Got {result}.")
    return result


def _as_path(value: str | None, *, default: str) -> Path:
    raw = value if value is not None else default
    p = Path(raw).expanduser()
    return p


def _as_csv(value: str | None, *, default: list[str]) -> list[str]:
    if value is None:
        return default
    items = [v.strip() for v in value.split(",")]
    return [v for v in items if v]


@dataclass(frozen=True, slots=True)
class Settings:
    # LLM (Gemini)
    gemini_api_key: str
    gemini_model: str = "gemini-pro"
    max_tokens: int = 8192
    temperature: float = 0.1

    # API server
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = False

    # Storage
    storage_type: str = "local"
    storage_path: Path = Path("./data/documents")
    vector_store_path: Path = Path("./data/vectors")
    mongo_uri: str | None = None
    mongo_database: str = "doc_qa"

    # Security / limits
    app_api_key: str | None = None
    max_file_size_mb: int = 50
    allowed_file_types: tuple[str, ...] = ("pdf",)

    # arXiv function calling
    arxiv_api_enabled: bool = True

    # Logging
    log_level: str = "INFO"
    log_file: str | None = None
    log_max_bytes: int = 10_485_760  # 10MB
    log_backup_count: int = 3

    @staticmethod
    def from_env() -> "Settings":
        _maybe_load_dotenv()

        allowed = tuple(_as_csv(_env("ALLOWED_FILE_TYPES"), default=["pdf"]))
        if not allowed:
            raise SettingsError("ALLOWED_FILE_TYPES must contain at least one entry.")

        return Settings(
            gemini_api_key=_required("GEMINI_API_KEY"),
            app_api_key=_env("APP_API_KEY"),
            gemini_model=_env("GEMINI_MODEL"),
            max_tokens=_as_int(_env("MAX_TOKENS"), default=8192, min_value=1),
            temperature=_as_float(_env("TEMPERATURE"), default=0.1, min_value=0.0, max_value=2.0),
            api_host=_env("API_HOST") or "0.0.0.0",
            api_port=_as_int(_env("API_PORT"), default=8000, min_value=1),
            api_reload=_as_bool(_env("API_RELOAD"), default=False),
            storage_type=_env("STORAGE_TYPE") or "local",
            storage_path=_as_path(_env("STORAGE_PATH"), default="./data/documents"),
            vector_store_path=_as_path(_env("VECTOR_STORE_PATH"), default="./data/vectors"),
            # Support both naming conventions, prioritize standard MONGODB_URI
            mongo_uri=_env("MONGODB_URI") or _env("MONGO_URI"),
            mongo_database=_env("MONGODB_DB_NAME") or _env("MONGO_DATABASE") or "doc_qa",
            max_file_size_mb=_as_int(_env("MAX_FILE_SIZE_MB"), default=50, min_value=1),
            allowed_file_types=allowed,
            arxiv_api_enabled=_as_bool(_env("ARXIV_API_ENABLED"), default=True),
            log_level=_env("LOG_LEVEL") or "INFO",
            log_file=_env("LOG_FILE"),
            log_max_bytes=_as_int(_env("LOG_MAX_BYTES"), default=10_485_760, min_value=1024),
            log_backup_count=_as_int(_env("LOG_BACKUP_COUNT"), default=3, min_value=0),
        )

    def ensure_directories(self) -> None:
        """Create local storage directories when using filesystem-backed storage."""

        if self.storage_type.lower() != "local":
            return
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide Settings instance (cached)."""

    return Settings.from_env()

