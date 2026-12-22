# Setup and configuration

> Technical reference for [TrustSignal AI](../README.md).

## How to Run Locally

### Prerequisites

- Docker & Docker Compose
- Python 3.11+
- Node.js 18+ and npm

### 1. Start the infrastructure stack

```bash
docker-compose up -d
```

| Service | Local port |
|---------|-----------|
| Kafka broker | 9095 |
| MinIO API | 9200 |
| MinIO console | 9201 |
| Airflow webserver | 8083 |
| Spark master UI | 8090 |

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
# Optional: PDF export and Streamlit dashboard
pip install fpdf2 streamlit plotly
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env — set FASTAPI_SECRET_KEY at minimum; defaults work for local dev
```

### 4. Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

### 5. Run the React dashboard (primary UI)

```bash
cd frontend
npm install       # first time only — installs React, Vite, Zustand, Vitest, Playwright
npm run dev       # starts Vite dev server
```

Open **http://localhost:5173**

- Click **Load Demo** in the left sidebar to explore a synthetic flagged session (TrustScore 31.5, suspicion 0.685) — no API needed.
- To connect to a live session: enter a Recruiter ID → click **Load Session** → enter a Session ID.

> **Vite proxy:** all `/api/*` requests are forwarded to `http://localhost:8000` automatically. No manual CORS configuration is required during development.

#### Frontend scripts

| Command | What it does |
|---------|-------------|
| `npm run dev` | Vite HMR dev server on port 5173 |
| `npm run build` | Production build → `frontend/dist/` |
| `npm run preview` | Preview production build locally |
| `npm run lint` | ESLint (TypeScript strict) |
| `npm test` | Vitest unit tests (fetch mocked) |
| `npx playwright test` | Playwright e2e smoke tests (requires dev server) |
| `npm run screenshots` | Regenerate the README screenshots in `docs/screenshots/` (requires dev server) |

#### Playwright setup (first time)

```bash
cd frontend
npx playwright install chromium   # downloads Chromium browser
npx playwright test               # runs e2e/demo.spec.ts
```

### 6. Run the legacy Streamlit dashboard (optional)

```bash
streamlit run dashboard/legacy/app.py
```

Open `http://localhost:8501` → click **Load Demo Data**.

> The Streamlit dashboard is retained for reference only. The React app (`frontend/`) is the primary UI for all new work.

### 7. Run tests

```bash
pytest tests/unit/ -v
pytest tests/integration/ -v   # requires Docker stack
pytest --cov                   # coverage report (fails below 60 %)
ruff check .                   # lint
```

CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) runs all of these on every push and pull request, along with the PII audit, ESLint, the frontend build, Vitest with coverage and the Playwright e2e tests.

### 8. Trigger a manual DAG run (dev only)

```bash
airflow dags trigger trustsignal_nightly_retraining
```

## Environment Variables

**Interview pipeline**

| Variable | Default | Description |
|----------|---------|-------------|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9095` | Kafka broker address |
| `KAFKA_TOPIC_AUDIO` | `interview-audio-stream` | Raw audio topic |
| `KAFKA_TOPIC_TEXT` | `interview-text-stream` | Transcript topic |
| `MINIO_ENDPOINT` | `http://localhost:9200` | MinIO endpoint |
| `MINIO_ACCESS_KEY` | `minioadmin` | MinIO access key |
| `MINIO_SECRET_KEY` | `minioadmin` | MinIO secret key |
| `DELTA_LAKE_PATH` | `/delta` | Delta Lake base path |
| `WHISPER_MODEL_SIZE` | `base` | Whisper model size (`tiny`/`base`/`small`/`medium`/`large`) |
| `MAX_CONCURRENT_STT` | `2` | Max parallel Whisper calls per consumer process |
| `OPENAI_API_KEY` | _(empty)_ | Optional cloud Whisper fallback |
| `VECTOR_STORE_PATH` | `data/vector_store` | Embedding store path |
| `SUSPICION_THRESHOLD` | `0.65` | Interview flag threshold (suspicion_index ≥ this) |
| `FUSION_MODEL_PATH` | _(empty)_ | Calibrated fusion artifact (`ml/artifacts/<date>_fusion.json`); empty = legacy weighted sum |
| `TEXT_DETECTOR` | `binoculars` | Language-model signal for the `perplexity` slot: `binoculars` or `perplexity` |
| `BINOCULARS_OBSERVER` / `BINOCULARS_PERFORMER` | `HuggingFaceTB/SmolLM2-135M` / `-Instruct` | Model pair (must share a tokenizer) |
| `BINOCULARS_MIDPOINT` / `BINOCULARS_SCALE` | `0.878` / `0.05` | Logistic map from Binoculars score to suspicion |
| `SEQUENTIAL_MODEL_PATH` | _(empty)_ | Sequential early-detection artifact (`ml/artifacts/<date>_sequential.json`); empty = off |

**Local LLM routing (Ollama)**

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_PROFILE` | `gemma` | `gemma` = Gemma with Qwen fallback; `qwen` = Qwen only |
| `LLM_MODEL_GEMMA` | `gemma4:26b-a4b-it-qat` | Large model tag |
| `LLM_MODEL_QWEN` | `qwen3:4b-instruct-2507-q4_K_M` | Small / fallback model tag |
| `LLM_TIMEOUT_S` | `300` | Per-request timeout (seconds) |
| `LLM_ANSWER_GEN_MAX` | `10` | Questions answered per nightly DAG run; `0` disables |

**Pre-screening pipeline**

| Variable | Default | Description |
|----------|---------|-------------|
| `RESUME_KAFKA_TOPIC` | `candidate-resume-stream` | Resume events topic |
| `REPO_KAFKA_TOPIC` | `candidate-repo-stream` | Repository events topic |
| `PROFILE_KAFKA_TOPIC` | `candidate-profile-stream` | Pre-screening trigger topic |
| `RESUME_MAX_MB` | `10` | Maximum resume upload size in MB |
| `GITHUB_API_TOKEN` | _(empty)_ | GitHub PAT for crawling candidate repos |
| `CODE_LM_MODEL` | `microsoft/codebert-base` | HuggingFace model for code perplexity |
| `PRESCREENING_THRESHOLD` | `0.50` | Suspicion score threshold to flag a candidate |
| `ATS_WEBHOOK_GREENHOUSE` | _(empty)_ | Greenhouse webhook URL for pre-screening results |
| `ATS_WEBHOOK_LEVER` | _(empty)_ | Lever webhook URL for pre-screening results |

**API & observability**

| Variable | Default | Description |
|----------|---------|-------------|
| `FASTAPI_SECRET_KEY` | `dev-secret-replace-in-production` | JWT signing key (`openssl rand -hex 32` for prod) |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated CORS origins |
| `RATE_LIMIT_PER_MINUTE` | `100` | Max API requests per minute per key |
| `ALLOW_ADHOC_TRIGGER` | `false` | Set `true` in staging to enable on-demand scoring trigger |
| `SLACK_WEBHOOK_URL` | _(empty)_ | Slack Incoming Webhook for DAG notifications |
| `SENTRY_DSN` | _(empty)_ | Sentry DSN for FastAPI error reporting |
