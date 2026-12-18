"""Configuration for Debrief, LanceDB storage, and model inference."""

from pathlib import Path
from typing import Literal, cast

from pydantic import Field
from pydantic_settings import (
  BaseSettings,
  DotEnvSettingsSource,
  EnvSettingsSource,
  PydanticBaseSettingsSource,
  SecretsSettingsSource,
  SettingsConfigDict,
)


class Settings(BaseSettings):
  model_config = SettingsConfigDict(env_prefix="DEBRIEF_", env_file=".env", extra="ignore")

  # LanceDB storage root: local directory or s3://bucket/prefix
  storage_uri: str = str(Path.home() / ".autopsy")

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

  @classmethod
  def settings_customise_sources(
    cls,
    settings_cls: type[BaseSettings],
    init_settings: PydanticBaseSettingsSource,
    env_settings: PydanticBaseSettingsSource,
    dotenv_settings: PydanticBaseSettingsSource,
    file_secret_settings: PydanticBaseSettingsSource,
  ) -> tuple[PydanticBaseSettingsSource, ...]:
    environment = cast(EnvSettingsSource, env_settings)
    if environment.env_prefix != "DEBRIEF_":
      return init_settings, env_settings, dotenv_settings, file_secret_settings

    dotenv = cast(DotEnvSettingsSource, dotenv_settings)
    secrets = cast(SecretsSettingsSource, file_secret_settings)
    legacy_prefix = "AUTOPSY_"
    # Preserve source precedence so exported legacy values still override either dotenv prefix.
    return (
      init_settings,
      env_settings,
      EnvSettingsSource(
        settings_cls,
        env_prefix=legacy_prefix,
        case_sensitive=environment.case_sensitive,
        env_ignore_empty=environment.env_ignore_empty,
        env_parse_none_str=environment.env_parse_none_str,
      ),
      dotenv_settings,
      DotEnvSettingsSource(
        settings_cls,
        env_prefix=legacy_prefix,
        env_file=dotenv.env_file,
        env_file_encoding=dotenv.env_file_encoding,
        case_sensitive=dotenv.case_sensitive,
        env_ignore_empty=dotenv.env_ignore_empty,
        env_parse_none_str=dotenv.env_parse_none_str,
      ),
      file_secret_settings,
      SecretsSettingsSource(
        settings_cls,
        env_prefix=legacy_prefix,
        secrets_dir=secrets.secrets_dir,
        case_sensitive=secrets.case_sensitive,
        env_ignore_empty=secrets.env_ignore_empty,
        env_parse_none_str=secrets.env_parse_none_str,
      ),
    )


def get_settings() -> Settings:
  return Settings()
