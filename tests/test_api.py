"""API integration tests using FastAPI TestClient and isolated SQLite database."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from evalgate.api.main import create_app


def test_api_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "test_evalgate.db"
    app = create_app(database_url=f"sqlite+aiosqlite:///{db_path.as_posix()}")

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Create dataset
        ds_resp = client.post(
            "/api/v1/datasets",
            json={
                "name": "rag-smoke",
                "description": "Smoke test dataset",
                "items": [
                    {
                        "id": "q1",
                        "input": "What is the retry window?",
                        "context": ["Retries run for 72 hours."],
                        "expected_output": "Retries run for 72 hours.",
                    }
                ],
            },
        )
        assert ds_resp.status_code == 201
        assert ds_resp.json()["item_count"] == 1

        # Trigger two runs with mock provider
        run_payload = {
            "dataset_name": "rag-smoke",
            "config": {
                "name": "api-test",
                "version": "v1",
                "target": {"provider": "mock", "model": "mock-model"},
                "judge": {"provider": "mock", "model": "mock-model"},
                "evaluators": [{"type": "faithfulness", "threshold": 0.7}],
            },
        }
        r1 = client.post("/api/v1/runs", json=run_payload)
        assert r1.status_code == 201
        run1_id = r1.json()["run_id"]

        r2 = client.post("/api/v1/runs", json=run_payload)
        assert r2.status_code == 201
        run2_id = r2.json()["run_id"]

        # List runs
        listed = client.get("/api/v1/runs")
        assert listed.status_code == 200
        assert len(listed.json()) == 2

        # Diff runs
        diff_resp = client.get("/api/v1/diff", params={"baseline": run1_id, "candidate": run2_id})
        assert diff_resp.status_code == 200
        assert diff_resp.json()["regressions"] == []
