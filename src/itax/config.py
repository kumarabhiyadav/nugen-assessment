from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    nugen_api_key: SecretStr
    nugen_base_url: str = "https://api.nugen.in"
    nugen_timeout_s: float = 60.0
    nugen_max_retries: int = 5

    base_model_id: str = Field("meta-llama/Llama-3.2-3B-Instruct", alias="ITAX_BASE_MODEL_ID")
    model_id: str | None = Field(None, alias="ITAX_MODEL_ID")
    log_level: str = Field("INFO", alias="ITAX_LOG_LEVEL")
    mongodb_uri: SecretStr | None = None
    mongodb_db: str = "itax"
    rate_limit_per_min: int = Field(20, alias="ITAX_RATE_LIMIT_PER_MIN")

    data_dir: Path = ROOT / "data"
    state_file: Path = ROOT / ".state" / "pipeline.json"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"


@lru_cache
def get_settings() -> Settings:
    return Settings()
