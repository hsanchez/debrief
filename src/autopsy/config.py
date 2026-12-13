"""Configuration for autopsy control plane, LanceDB storage, and Quail GPU execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUTOPSY_", env_file=".env", extra="ignore")

    # LanceDB storage root: local directory or s3://bucket/prefix
    storage_uri: str = str(Path.home() / ".autopsy")

    # Quail Server connection (Modal managed slot or remote self-hosted GPU box)
    quail_endpoint: str | None = None
    quail_server_token: str | None = None
    quail_model: str = "qwen4-35b-a3b-fp8"
    quail_device: str = "h100-sxm"
    quail_max_tokens: int = 48

    # Provider-backed trace inference. Existing Quail configurations still work.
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


def connection_file(storage_uri: str) -> Path | None:
    if "://" in storage_uri:
        return None
    return Path(storage_uri).expanduser() / "quail_connection.json"


def load_saved_connection(cfg: Settings, *, force: bool = False) -> None:
    if cfg.quail_endpoint and not force:
        return
    path = connection_file(cfg.storage_uri)
    if path is None or not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if data.get("endpoint"):
        cfg.quail_endpoint = str(data["endpoint"]).strip()
    if data.get("token") and (force or not cfg.quail_server_token):
        cfg.quail_server_token = str(data["token"]).strip()
    if data.get("model"):
        cfg.quail_model = str(data["model"]).strip()
    if data.get("device"):
        cfg.quail_device = str(data["device"]).strip()


def save_connection(cfg: Settings) -> None:
    path = connection_file(cfg.storage_uri)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "endpoint": cfg.quail_endpoint or "",
            "token": cfg.quail_server_token or "",
            "model": cfg.quail_model,
            "device": cfg.quail_device,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            path.chmod(0o600)
        except OSError:
            pass
    except Exception:
        pass


def clear_connection(cfg: Settings) -> None:
    path = connection_file(cfg.storage_uri)
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def get_settings() -> Settings:
    return Settings()
