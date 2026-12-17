"""Repository layer for saving/loading evaluation runs and datasets."""

from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from evalgate.core.models import DatasetItem, EvalRun
from evalgate.storage.models import DatasetRecord, EvalRunRecord


class EvalRepository:
    """Async repository for EvalGate persistence."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def save_run(self, run: EvalRun) -> EvalRunRecord:
        """Insert or update an evaluation run."""
        existing = await self.session.get(EvalRunRecord, run.run_id)
        payload = run.model_dump(mode="json")

        if existing is not None:
            existing.experiment_name = run.experiment_name
            existing.experiment_version = run.experiment_version
            existing.dataset_name = run.dataset_name
            existing.model = run.model
            existing.provider = run.provider
            existing.total_items = run.summary.total_items
            existing.passed_items = run.summary.passed_items
            existing.pass_rate = run.summary.pass_rate
            existing.avg_score = run.summary.avg_score
            existing.avg_latency_ms = run.summary.avg_latency_ms
            existing.total_cost_usd = run.summary.total_cost_usd
            existing.payload = payload
            return existing

        record = EvalRunRecord(
            run_id=run.run_id,
            experiment_name=run.experiment_name,
            experiment_version=run.experiment_version,
            dataset_name=run.dataset_name,
            model=run.model,
            provider=run.provider,
            created_at=run.created_at,
            total_items=run.summary.total_items,
            passed_items=run.summary.passed_items,
            pass_rate=run.summary.pass_rate,
            avg_score=run.summary.avg_score,
            avg_latency_ms=run.summary.avg_latency_ms,
            total_cost_usd=run.summary.total_cost_usd,
            payload=payload,
        )
        self.session.add(record)
        return record

    async def get_run(self, run_id: str) -> EvalRun | None:
        """Fetch an EvalRun by ID."""
        record = await self.session.get(EvalRunRecord, run_id)
        if record is None:
            return None
        return EvalRun.model_validate(record.payload)

    async def list_runs(self, limit: int = 20, experiment_name: str | None = None) -> list[EvalRun]:
        """List recent evaluation runs ordered by creation time descending."""
        stmt = select(EvalRunRecord).order_by(desc(EvalRunRecord.created_at)).limit(limit)
        if experiment_name:
            stmt = stmt.where(EvalRunRecord.experiment_name == experiment_name)
        result = await self.session.execute(stmt)
        return [EvalRun.model_validate(row.payload) for row in result.scalars().all()]

    async def save_dataset(self, name: str, items: list[DatasetItem], description: str = "") -> DatasetRecord:
        """Insert or update a named golden dataset."""
        serialized = [item.model_dump(mode="json") for item in items]
        existing = await self.session.get(DatasetRecord, name)
        if existing is not None:
            existing.description = description
            existing.item_count = len(items)
            existing.items = serialized
            return existing

        record = DatasetRecord(
            name=name,
            description=description,
            item_count=len(items),
            items=serialized,
        )
        self.session.add(record)
        return record

    async def get_dataset(self, name: str) -> list[DatasetItem] | None:
        """Fetch a dataset's items by name."""
        record = await self.session.get(DatasetRecord, name)
        if record is None:
            return None
        return [DatasetItem.model_validate(item) for item in record.items]

    async def list_datasets(self) -> list[dict[str, object]]:
        """List stored datasets metadata."""
        stmt = select(DatasetRecord).order_by(DatasetRecord.name)
        result = await self.session.execute(stmt)
        return [
            {
                "name": row.name,
                "description": row.description,
                "item_count": row.item_count,
                "created_at": row.created_at.isoformat(),
            }
            for row in result.scalars().all()
        ]


def save_run_json(run: EvalRun, path: str | Path) -> Path:
    """Persist an EvalRun to a JSON file on disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(run.model_dump(mode="json"), indent=2), encoding="utf-8")
    return target


def load_run_json(path: str | Path) -> EvalRun:
    """Load an EvalRun from a JSON file on disk."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Run file not found: {target}")
    return EvalRun.model_validate_json(target.read_text(encoding="utf-8"))
