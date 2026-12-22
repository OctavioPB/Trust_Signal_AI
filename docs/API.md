# API reference

> Technical reference for [TrustSignal AI](../README.md).

## API Reference

### Interview session

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe |
| `POST` | `/auth/token` | Issue JWT bearer token |
| `POST` | `/session/start` | Register new interview session |
| `POST` | `/session/{id}/signals` | Submit signal scores (ML pipeline) |
| `GET` | `/session/{id}/score` | Current TrustScore + signal breakdown |
| `GET` | `/session/{id}/report` | Full JSON report with per-turn analysis |
| `GET` | `/session/{id}/report/pdf` | Download PDF report |
| `POST` | `/session/{id}/end` | Close session and lock final score |
| `DELETE` | `/session/{id}` | GDPR erasure (Article 17) |
| `POST` | `/session/{id}/review` | Human verdict on an ended session: `confirmed` or `cleared` (the only training label) |
| `GET` | `/reviews/pending` | Caller's flagged sessions still awaiting review, oldest first |
| `POST` | `/session/{id}/turn` | Add one candidate turn's text score; returns running evidence and an anytime-valid early flag |

### Pre-screening (candidates)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/candidates` | Create a new candidate profile |
| `GET` | `/candidates` | Paginated list; filter by `status` (`pending`/`screened`/`flagged`) |
| `GET` | `/candidates/{id}` | Full candidate detail with signal breakdown |
| `POST` | `/candidates/{id}/resume` | Upload resume (PDF / DOCX / TXT); publishes to Kafka |
| `POST` | `/candidates/{id}/repos` | Link a public GitHub repository URL |
| `GET` | `/candidates/{id}/report` | Pre-screening report (422 if not yet scored) |
| `POST` | `/candidates/{id}/trigger` | On-demand scoring trigger (requires `ALLOW_ADHOC_TRIGGER=true`) |

### Observability

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/metrics` | Prometheus metrics (HTTP latencies, pre-screening gauges + histograms) |

All endpoints except `/health` and `/metrics` require `Authorization: Bearer <token>`.
Rate limit: 100 requests / minute per API key (429 + `Retry-After` on breach).
Interactive docs: `http://localhost:8000/docs`
