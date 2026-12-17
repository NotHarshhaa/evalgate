"""FastAPI route definitions for runs, datasets, and regression diffs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from evalgate import __version__
from evalgate.core.diff import compute_regression_diff
from evalgate.core.models import DatasetItem, EvalRun, ExperimentConfig, RegressionDiff
from evalgate.core.runner import AsyncEvalRunner
from evalgate.storage.repository import EvalRepository

router = APIRouter()


class CreateDatasetRequest(BaseModel):
    """Payload to create or update a golden dataset."""

    name: str
    description: str = ""
    items: list[DatasetItem] = Field(min_length=1)


class TriggerRunRequest(BaseModel):
    """Payload to trigger an evaluation run via the API."""

    config: ExperimentConfig
    dataset_name: str = "inline"
    items: list[DatasetItem] | None = None


async def get_db_session() -> AsyncSession:
    """Dependency placeholder overridden in main.py lifespan."""
    raise RuntimeError("Database session dependency not configured.")


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "version": __version__}


@router.get("/api/v1/runs", response_model=list[EvalRun])
async def list_runs(
    limit: int = Query(default=20, ge=1, le=200),
    experiment_name: str | None = Query(default=None),
    session: AsyncSession = Depends(get_db_session),
) -> list[EvalRun]:
    """List recent evaluation runs."""
    repo = EvalRepository(session)
    return await repo.list_runs(limit=limit, experiment_name=experiment_name)


@router.get("/api/v1/runs/{run_id}", response_model=EvalRun)
async def get_run(
    run_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> EvalRun:
    """Retrieve a single evaluation run by ID."""
    repo = EvalRepository(session)
    run = await repo.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")
    return run


@router.post("/api/v1/runs", response_model=EvalRun, status_code=status.HTTP_201_CREATED)
async def trigger_run(
    payload: TriggerRunRequest,
    session: AsyncSession = Depends(get_db_session),
) -> EvalRun:
    """Execute an evaluation run against inline items or a stored dataset."""
    repo = EvalRepository(session)
    items = payload.items
    if items is None:
        items = await repo.get_dataset(payload.dataset_name)
        if items is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Dataset '{payload.dataset_name}' not found and no inline items provided.",
            )

    runner = AsyncEvalRunner(payload.config)
    run = await runner.run(items, dataset_name=payload.dataset_name)
    await repo.save_run(run)
    return run


@router.get("/api/v1/diff", response_model=RegressionDiff)
async def get_diff(
    baseline: str = Query(..., description="Baseline run ID"),
    candidate: str = Query(..., description="Candidate run ID"),
    session: AsyncSession = Depends(get_db_session),
) -> RegressionDiff:
    """Compute regression diff between two persisted runs."""
    repo = EvalRepository(session)
    base_run = await repo.get_run(baseline)
    if base_run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Baseline run '{baseline}' not found.")
    cand_run = await repo.get_run(candidate)
    if cand_run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Candidate run '{candidate}' not found.")
    return compute_regression_diff(base_run, cand_run)


@router.get("/api/v1/datasets")
async def list_datasets(session: AsyncSession = Depends(get_db_session)) -> list[dict[str, object]]:
    """List all stored golden datasets."""
    repo = EvalRepository(session)
    return await repo.list_datasets()


@router.post("/api/v1/datasets", status_code=status.HTTP_201_CREATED)
async def create_dataset(
    payload: CreateDatasetRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, object]:
    """Create or update a golden dataset."""
    repo = EvalRepository(session)
    record = await repo.save_dataset(
        name=payload.name,
        items=payload.items,
        description=payload.description,
    )
    return {
        "name": record.name,
        "description": record.description,
        "item_count": record.item_count,
    }


@router.get("/api/v1/datasets/{name}", response_model=list[DatasetItem])
async def get_dataset(
    name: str,
    session: AsyncSession = Depends(get_db_session),
) -> list[DatasetItem]:
    """Retrieve a golden dataset by name."""
    repo = EvalRepository(session)
    items = await repo.get_dataset(name)
    if items is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Dataset '{name}' not found.")
    return items
