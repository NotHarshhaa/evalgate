# EvalGate

**Automated LLM & RAG Evaluation Framework with Regression Tracking and CI/CD Quality Gates.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Most LLM applications fail silently when prompts, models, or retrieval pipelines change. **EvalGate** treats prompts and RAG pipelines like production software—running concurrent deterministic and LLM-as-a-Judge evaluations against versioned golden datasets, comparing runs side by side, and blocking regressions directly in GitHub Actions.

---

## Key Features

- **Golden Dataset Management:** Version-controlled test suites (JSON/CSV) supporting prompts, expected outputs, retrieved context chunks, and metadata tags.
- **Hybrid Evaluation Engine:**
  - **Deterministic Evaluators:** JSON schema validation, exact/regex match, latency (TTFT & total), and token cost tracking.
  - **LLM-as-a-Judge Rubrics:** Structured Pydantic-enforced grading for **Faithfulness**, **Answer Relevance**, **Hallucination**, and **Tool-Call Accuracy**, complete with per-row judge reasoning.
- **High-Throughput Async Runner:** Built on Python `asyncio` with configurable concurrency semaphores and exponential backoff retries to evaluate hundreds of test cases in seconds.
- **Regression Diffing:** Compare baseline vs. candidate runs (e.g., `gpt-4o-mini` vs. `gemini-2.5-flash` or Prompt v1 vs. Prompt v2) to surface exact pass-to-fail regressions.
- **CI/CD Quality Gates:** Lightweight CLI exit codes designed for GitHub Actions to fail pull requests when accuracy drops or latency/cost exceeds defined thresholds.

---

## Architecture

```mermaid
flowchart LR
    A[Golden Dataset JSON/CSV] --> B[Async Eval Runner]
    C[Prompt / Model / RAG Config] --> B
    B --> D[Deterministic Checks]
    B --> E[LLM-as-a-Judge Engine]
    D --> F[(PostgreSQL / Supabase)]
    E --> F
    F --> G[Regression Diff & CLI Report]
    F --> H[FastAPI + Dashboard UI]
    G --> I[GitHub Actions Quality Gate]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Core Engine & API** | Python 3.11+, FastAPI, `asyncio`, Pydantic v2 |
| **LLM Providers** | OpenAI, Google Gemini, Anthropic (pluggable adapter interface) |
| **Storage** | PostgreSQL (Supabase) / SQLite for local runs |
| **Frontend (v2)** | Next.js / React (or Streamlit MVP) |
| **CI/CD & Packaging** | GitHub Actions, Docker, Pytest |

---

## Quick Start

### 1. Clone the repository

```bash
git clone [https://github.com/NotHarshhaa/evalgate.git](https://github.com/NotHarshhaa/evalgate.git)
cd evalgate
```

### 2. Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Add your model API keys and optional database URL in `.env`:

```env
OPENAI_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
DATABASE_URL=postgresql://user:password@localhost:5432/evalgate
```

### 4. Run an evaluation

```bash
python -m evalgate run \
  --dataset datasets/rag_golden_v1.json \
  --config configs/prompt_v2.yaml \
  --baseline runs/prompt_v1.json \
  --min-pass-rate 0.85
```

### 5. Start the API server

```bash
uvicorn evalgate.api.main:app --reload
```

---

## Sample Dataset Format

```json
[
  {
    "id": "rag-001",
    "input": "What is the maximum retry window for failed webhook deliveries?",
    "context": [
      "Failed webhook deliveries are retried with exponential backoff for up to 72 hours."
    ],
    "expected_output": "Failed webhook deliveries are retried for up to 72 hours using exponential backoff.",
    "tags": ["webhooks", "sla"]
  }
]
```

---

## CI/CD Quality Gate (GitHub Actions)

Add EvalGate to `.github/workflows/llm-eval.yml` to block prompt or retrieval regressions on every pull request:

```yaml
name: LLM Quality Gate

on:
  pull_request:
    paths:
      - "prompts/**"
      - "datasets/**"

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - name: Run EvalGate Suite
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
        run: |
          python -m evalgate run \
            --dataset datasets/rag_golden_v1.json \
            --config configs/prompt_candidate.yaml \
            --min-pass-rate 0.85 \
            --max-avg-latency-ms 2500
```

---

## Project Structure

```text
evalgate/
├── configs/               # Model & prompt experiment configurations
├── datasets/              # Versioned golden test datasets
├── evalgate/
│   ├── api/               # FastAPI endpoints for runs, datasets, and diffs
│   ├── core/              # Async runner, concurrency controls, retry logic
│   ├── evaluators/        # Deterministic & LLM-as-a-Judge rubrics
│   ├── providers/         # Unified LLM client adapters
│   └── storage/           # Database models & repository layer
├── tests/                 # Unit and integration tests
├── .env.example
├── Dockerfile
└── requirements.txt
```

---

## Roadmap

- [x] Project architecture & golden dataset schema
- [ ] v1: Async CLI runner with deterministic + LLM-as-a-Judge evaluators
- [ ] v1: Run-to-run regression diffing & GitHub Actions quality gate
- [ ] v2: FastAPI backend + PostgreSQL (Supabase) persistence
- [ ] v2: Interactive dashboard for trace inspection and cost/accuracy charts

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
