"""Configuration for Debrief, LanceDB storage, and model inference."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_storage_root() -> Path:
  """Return the home directory used for local Debrief data."""
  return Path.home() / ".debrief"


class Settings(BaseSettings):
  model_config = SettingsConfigDict(env_prefix="DEBRIEF_", env_file=".env", extra="ignore")

  # LanceDB storage root: local directory or s3://bucket/prefix
  storage_uri: str = Field(default_factory=lambda: str(default_storage_root()))
  postgres_uri: SecretStr | None = None

  # Provider-backed trace inference.
  inference_provider: Literal["openai", "anthropic", "vertex", "openai-compatible"] | None = None
  inference_model: str = ""
  inference_base_url: str | None = None
  inference_api_key: str | None = None
  inference_vertex_project: str | None = None
  inference_vertex_location: str = "global"
  inference_cache_path: str | None = None
  inference_concurrency: int = Field(default=4, ge=1)
  inference_timeout_s: float = Field(default=60, gt=0)
  inference_sql_timeout_s: float = Field(default=120, gt=0)
  inference_sql_ai_limit: int = Field(default=500, ge=1)
  inference_max_tokens: int = Field(default=512, ge=32)
  inference_comparison_max_tokens: int = Field(default=96, ge=32, le=512)
  inference_json_mode: bool = False

  # Open-coding loop tuning
  rerun_debounce_s: float = 2.5
  auto_pilot_limit: int = 250
  large_dataset_threshold: int = 5000

  # Agent chat model (optional Anthropic / OpenAI / OpenAI-compatible key; falls back cleanly)
  agent_provider: str = "auto"
  anthropic_api_key: str | None = None
  openai_api_key: str | None = None
  agent_model: str = "claude-sonnet-4-5"

  # Server
  host: str = "127.0.0.1"
  port: int = 8420
  api_token: str | None = None
  web_dist_dir: str | None = None


def get_settings() -> Settings:
  return Settings()
