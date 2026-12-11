import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

from .config import PROJECT_ROOT


@dataclass(frozen=True)
class LlmSettings:
    api_key: str = field(repr=False)
    model: str
    temperature: float
    timeout_seconds: float
    max_retries: int
    base_url: str | None = field(default=None, repr=False)

    def public_parameters(self):
        return {
            "model": self.model,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "endpoint_fingerprint": hashlib.sha256(self.base_url.encode("utf-8")).hexdigest()
            if self.base_url else None,
        }


def load_llm_settings(path: Path = PROJECT_ROOT / ".env") -> LlmSettings:
    if not path.is_file():
        raise ValueError(f"Файл {path} отсутствует. Скопируйте .env.example в .env и укажите ключ.")
    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)

    def required(name):
        value = (values.get(name) or "").strip()
        if not value:
            raise ValueError(f"Заполните {name} в файле {path.name}.")
        return value

    key = required("OPENAI_API_KEY")
    model = required("OPENAI_MODEL")
    base_url = (values.get("MODEL_BASE_URL") or "").strip() or None
    if base_url:
        try:
            endpoint = urlsplit(base_url)
            valid_endpoint = endpoint.scheme in {"http", "https"} and bool(endpoint.hostname)
        except ValueError:
            valid_endpoint = False
        if not valid_endpoint or any(char.isspace() for char in base_url):
            raise ValueError("Укажите в MODEL_BASE_URL полный HTTP(S)-адрес API.")
    raw_temperature = required("OPENAI_TEMPERATURE")
    raw_timeout = required("OPENAI_TIMEOUT_SECONDS")
    raw_retries = required("OPENAI_MAX_RETRIES")
    try:
        temperature = float(raw_temperature)
        timeout = float(raw_timeout)
        max_retries = int(raw_retries)
    except ValueError:
        raise ValueError(
            "В .env укажите числовые OPENAI_TEMPERATURE и OPENAI_TIMEOUT_SECONDS "
            "и целое OPENAI_MAX_RETRIES."
        ) from None
    if not 0 <= temperature <= 2:
        raise ValueError("OPENAI_TEMPERATURE должна быть в диапазоне от 0 до 2.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("OPENAI_TIMEOUT_SECONDS должна быть положительным числом.")
    if max_retries < 0:
        raise ValueError("OPENAI_MAX_RETRIES должно быть неотрицательным целым числом.")
    return LlmSettings(key, model, temperature, timeout, max_retries, base_url)
