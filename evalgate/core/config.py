"""Configuration and dataset loaders for EvalGate."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from evalgate.core.models import DatasetItem, ExperimentConfig


class Settings(BaseSettings):
    """Runtime settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    gemini_api_key: str | None = None
    anthropic_api_key: str | None = None
    database_url: str = "sqlite+aiosqlite:///./evalgate.db"
    evalgate_max_concurrency: int = 10
    evalgate_default_timeout_s: float = 30.0


def get_settings() -> Settings:
    """Return current EvalGate settings."""
    return Settings()


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML or JSON file."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw_text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text) or {}
    elif config_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config format '{config_path.suffix}'. Use .yaml, .yml, or .json.")

    return ExperimentConfig.model_validate(data)


def load_dataset(path: str | Path) -> list[DatasetItem]:
    """Load golden dataset items from a JSON or CSV file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "items" in data:
            data = data["items"]
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of items or an object with an 'items' list.")
        return [DatasetItem.model_validate(item) for item in data]

    if suffix == ".csv":
        return _load_csv_dataset(dataset_path)

    raise ValueError(f"Unsupported dataset format '{suffix}'. Use .json or .csv.")


def _parse_json_or_list(value: str | None) -> Any:
    """Parse JSON-encoded cell or semicolon-separated list from CSV."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.startswith("[") or stripped.startswith("{"):
        return json.loads(stripped)
    return [part.strip() for part in stripped.split(";") if part.strip()]


def _load_csv_dataset(path: Path) -> list[DatasetItem]:
    items: list[DatasetItem] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            context_val = _parse_json_or_list(row.get("context")) or []
            if isinstance(context_val, str):
                context_val = [context_val]
            tags_val = _parse_json_or_list(row.get("tags")) or []
            if isinstance(tags_val, str):
                tags_val = [tags_val]

            schema_raw = row.get("json_schema")
            schema_val = json.loads(schema_raw) if schema_raw and schema_raw.strip() else None

            tool_calls_raw = row.get("expected_tool_calls")
            tool_calls_val = json.loads(tool_calls_raw) if tool_calls_raw and tool_calls_raw.strip() else None

            metadata_raw = row.get("metadata")
            metadata_val = json.loads(metadata_raw) if metadata_raw and metadata_raw.strip() else {}

            items.append(
                DatasetItem(
                    id=row.get("id") or f"row-{idx:03d}",
                    input=row.get("input", ""),
                    context=context_val,
                    expected_output=row.get("expected_output") or None,
                    expected_tool_calls=tool_calls_val,
                    json_schema=schema_val,
                    regex_pattern=row.get("regex_pattern") or None,
                    tags=tags_val,
                    metadata=metadata_val,
                )
            )
    return items
