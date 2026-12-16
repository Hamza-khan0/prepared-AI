# AI Examiner

**A local-first pipeline that turns an exam marking scheme and a batch of scanned student scripts into validated, per-student marks and PDF reports, using durable queue workers and two vision-model stages.**

![Python](https://img.shields.io/badge/Python-FastAPI-3776AB)
![Queue](https://img.shields.io/badge/Queue-Redis%20%2B%20RQ-DC382D)
![Model API](https://img.shields.io/badge/Model%20API-OpenAI%20Batch-412991)
![Frontend](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-3178C6)
![Storage](https://img.shields.io/badge/Storage-SQLite-003B57)

**Contents:** [Why](#why-this-exists) · [What it does](#what-it-does) · [Architecture](#architecture) · [How the stages communicate](#how-the-agents-communicate) · [Tech stack](#tech-stack) · [Decisions](#engineering-decisions-worth-noting) · [Structure](#project-structure) · [Getting started](#getting-started) · [Testing](#testing) · [Limitations](#status-and-limitations)

## Why this exists

Marking a class set of exam scripts means applying one scheme consistently across many handwritten papers, then writing feedback for each student. A vision model can draft that work, but its output is only useful if every mark can be traced to a page, checked against the scheme, and held back when it is uncertain. This project is built around those checks: the model proposes marks, and ordinary code decides whether to accept them, ask for a second look, or stop.

## What it does

- **Reads marking schemes.** Uses the PDF's own text and table geometry first, and falls back to TrOCR (a transformer-based optical character recognition model) for scanned schemes.
- **Validates the scheme before any marking.** Incomplete extraction is stored as `needs_review`, not `ready`.
- **Takes in a class batch atomically.** Either every labelled PDF is accepted or none is.
- **Renders every page of every script** into ordered images. Complete pages, not OCR text or crops, are the student-answer evidence sent to the model.
- **Marks asynchronously** through the OpenAI Batch API, one request per student.
- **Sends uncertain or invalid results to a second model**, chosen by a deterministic rule.
- **Checks every result** against the schema, known IDs, mark ranges and arithmetic before saving it.
- **Produces a verified PDF report per student**, and blocks the download when human review is still required.

## Architecture

```mermaid
flowchart LR
    UI["React + Vite UI"] -->|"/api"| API["FastAPI<br/>backend/main.py"]
    API --> DB[("SQLite<br/>system of record")]
    API --> FS[("Artifact storage<br/>PDFs, page images, JSONL")]
    API -->|"stable IDs only"| R[("Redis / RQ")]
    R --> PRE["Preprocessing worker"]
    R --> GR["Grading + provider worker"]
    PRE --> DB
    PRE --> FS
    GR --> DB
    GR --> FS
    GR -->|"JSONL of /v1/responses requests"| OAI["OpenAI Batch API"]
    OAI --> T["Primary stage<br/>gpt-5.6-terra"]
    OAI --> S["Review stage<br/>gpt-5.6-sol"]
    GR --> PDF["ReportLab PDF report"]
    PDF --> FS
```

SQLite holds all workflow state. Redis only schedules work, so it carries identifiers and never PDFs, names, prompts or marks. FastAPI starts and monitors the two worker processes itself ([`runtime_workers.py`](backend/runtime_workers.py)), unless you choose to supervise them externally.

## How the agents communicate

The workers and model stages never call each other directly. Each one reads a database record by ID, does one job, writes its result to SQLite and artifact storage, and queues the ID of the next job. The two model stages are single structured model calls, not autonomous agents with tools.

| Component | Job | Receives | Produces | Hands off to |
|---|---|---|---|---|
| Scheme processor ([`service.py`](backend/service.py)) | Extract, structure and validate the marking scheme | PDF upload | `marking_schemes` row: `ready` or `needs_review` | Batch intake |
| Batch intake ([`batch_service.py`](backend/batch_service.py)) | Validate filenames and PDFs, store them atomically | Class details and student PDFs | `batches`, `students`, `submissions` rows | Queue orchestrator |
| Queue orchestrator ([`queueing.py`](backend/queueing.py)) | Enqueue jobs with deterministic IDs | Batch or job ID | RQ jobs and dependencies | Workers |
| Submission processor ([`workers.py`](backend/workers.py)) | Render all pages of one script | `submission_id` | Page images and hashed `submission_artifacts` rows | Grading coordinator |
| Grading coordinator ([`workers.py`](backend/workers.py)) | Create one grading job per student | `batch_id` | `grading_jobs` rows and request files | Batch submitter |
| Batch submitter and importer ([`openai_batch.py`](backend/openai_batch.py)) | Submit, poll and import provider batches | Batch and model IDs | `provider_batches`, `grading_attempts`, `grading_candidates` | Routing policy |
| Primary stage (`gpt-5.6-terra`) | Mark one full script | Scheme and ordered page images | Strict JSON result | Validator and routing policy |
| Routing policy ([`grading_routing.py`](backend/grading_routing.py)) | Decide whether a second look is needed | Validated result | Escalation decision with reasons | Review stage or report service |
| Review stage (`gpt-5.6-sol`) | Mark the same script again independently | The same scheme and pages, not the first result | Strict JSON result | Validator and report service |
| Report service ([`report_service.py`](backend/report_service.py)) | Render and verify the PDF | Selected result ID | `report_artifacts` row and PDF | Download endpoint |

### One batch, end to end

```mermaid
sequenceDiagram
    participant U as Teacher UI
    participant A as FastAPI
    participant D as SQLite
    participant Q as Redis / RQ
    participant P as Preprocessing worker
    participant G as Grading worker
    participant O as OpenAI Batch
    U->>A: POST /api/batches
    A->>D: Store batch, students and submissions
    A->>Q: One process_submission_job per student
    Q->>P: submission_id
    P->>D: Page artifacts, status ready_for_grading
    Q->>G: enqueue_grading_batch_job(batch_id)
    G->>D: Create one grading job per student
    G->>O: Upload JSONL, create primary batch
    loop Until the provider batch is terminal
        Q->>G: poll_openai_batch_job
        G->>O: Retrieve status
    end
    O-->>G: Output matched by custom_id
    G->>G: Validate schema, IDs, ranges and totals
    alt Uncertain or invalid primary result
        G->>D: Create one child job with route review
        G->>O: Submit to gpt-5.6-sol
        O-->>G: Independent second result
    end
    G->>D: Save selected result
    G->>D: Render PDF, store page count and SHA-256
    U->>A: GET /api/reports/{id}/download
    A-->>U: PDF, or 403 if review is required
```

### What makes the hand-offs safe

- **ID-only queue messages.** `_validate_identifier_payload` in [`queueing.py`](backend/queueing.py) rejects any argument that is not a short string whose name ends in `_id`.
- **Deterministic job IDs.** Job IDs are derived by hashing, so repeating an enqueue does not create different work.
- **Explicit state machines.** `SUBMISSION_TRANSITIONS` and `GRADING_JOB_TRANSITIONS` in [`batch_repository.py`](backend/batch_repository.py) list every allowed status change.
- **One submitter.** Provider submission can be triggered from two places, so a batch is not stranded if one is missed. `claim_provider_batch` takes a SQLite write lock so only one succeeds, and the provider call carries an idempotency key.
- **Polling without blocked workers.** A pending batch raises `ProviderBatchPending`, and RQ reschedules the check after 60 seconds, then 5 minutes, then every 15 minutes.

### Failures and review gates

- A failed script becomes its own failed grading job, so the rest of the class continues.
- The primary result escalates if any criterion has low confidence, if at least five have medium confidence (configurable), or if the result is missing or invalid. Free-text model flags are ignored for routing.
- Escalation happens at most once per script. If the review result is valid but still uncertain, the report is rendered with `requires_review` set. If it fails or is invalid, the script moves to `needs_review` and no report is made.
- Report rendering can be retried without paying for marking again.
- Downloads re-check the file's location, size and SHA-256 hash, and refuse any report marked `requires_review`.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| API | FastAPI, Uvicorn | Upload, status, retry and download endpoints |
| Queue | Redis, RQ | Job scheduling, dependencies and retries |
| Database | SQLite in WAL (write-ahead logging) mode | Workflow state, attempts, results and provenance |
| Documents | PyMuPDF, TrOCR (Transformers, PyTorch), OpenCV | Text and table extraction, page rendering, OCR fallback |
| Models | OpenAI Responses requests through the Batch API | Primary marking and selective review |
| Validation | jsonschema and custom checks | Result structure, identity, ranges and arithmetic |
| Reports | ReportLab, pypdf | PDF rendering and verification |
| Frontend | React, TypeScript, Vite | Scheme upload, batch intake and live progress |

## Engineering decisions worth noting

1. **Native PDF structure before OCR.** The first real test, a 13-page physics scheme with eight questions and 70 marks, came back from an image-only approach as a single false question. The OCR model was being given whole table images, and validation was too weak to notice. The extractor now reads embedded text and table geometry first, keeps OCR for scans, and validates question order and totals. On that scheme it then recovered all eight questions and 70 marks.
2. **Whole pages as evidence.** Cropping can lose diagrams, crossed-out work or continuation answers. Sending complete ordered pages costs more tokens but removes that failure mode.
3. **The model does not decide its own routing.** Escalation is a small pure function over typed confidence values, with a recorded policy version and reasons, so each decision can be reproduced.
4. **The second marker works blind.** The review stage gets the same evidence but not the first result, so it is not anchored to the first answer.
5. **Less personal data in prompts.** The structured request holds only an opaque student ID, grade level, exam board and paper number. Names written on the scanned pages are still visible to the model.

## Project structure

```text
backend/
  main.py               API endpoints and worker lifespan
  service.py            Marking-scheme processing
  batch_service.py      Atomic student batch intake
  queueing.py           RQ orchestration and ID-only payload checks
  workers.py            Job functions for every pipeline stage
  worker.py             Worker command-line entry point
  runtime_workers.py    Supervises the two worker processes
  openai_batch.py       Batch requests, submission, polling and import
  grading_routing.py    Escalation policy
  grading_schema.py     Result schema and validation
  batch_repository.py   SQLite tables and state machines
  report_service.py     Report claims and verification
  report_generator.py   PDF layout and command-line renderer
  costing.py            Token-based cost estimates
  models/               PDF, table and OCR extraction
  tests/                Offline test suite
frontend/               React interface
database/               Local SQLite file and artifacts (gitignored)
WORKFLOW.md             Detailed product and workflow contract
```

## Getting started

### Prerequisites

- Python (the tests below were run on 3.11) and Node.js with npm
- A running Redis server
- An OpenAI API key with access to the configured models

### Install

```bash
python -m pip install -r backend/requirements.txt
cd frontend
npm install
```

### Configure

Put worker settings in a `.env` file in the project root, or set them in the environment. Variables already set in the environment take precedence. Never commit this file.

| Variable | Purpose | Required? |
|---|---|---|
| `OPENAI_API_KEY` | Submitting and polling marking batches | For marking |
| `AI_EXAMINER_REDIS_URL` | Redis address | No, `redis://127.0.0.1:6379/0` |
| `AI_EXAMINER_DATABASE_PATH` | SQLite file location | No |
| `AI_EXAMINER_ARTIFACT_ROOT` | Stored PDFs, images and reports | No |
| `AI_EXAMINER_AUTO_START_WORKERS` | Let FastAPI run the workers | No, `true` |
| `AI_EXAMINER_OPENAI_PRIMARY_MODEL` | Primary marking model | No, `gpt-5.6-terra` |
| `AI_EXAMINER_OPENAI_REVIEW_MODEL` | Review model | No, `gpt-5.6-sol` |
| `AI_EXAMINER_ESCALATION_MEDIUM_CONFIDENCE_COUNT` | Medium-confidence criteria needed to escalate | No, `5` |
| `AI_EXAMINER_MAX_BATCH_SIZE` | Students per batch | No, `100` |
| `AI_EXAMINER_MAX_UPLOAD_MB` | Upload size limit | No, `50` |
| `AI_EXAMINER_USD_TO_PKR` | Exchange rate for the cost display | No, `280.00` |
| `AI_EXAMINER_OPENAI_BATCH_PRICING_JSON` | Override token prices | No |
| `VITE_API_URL` | Frontend API address | No, blank uses the Vite proxy |

The remaining options, including queue names, render resolution and polling intervals, are in [`backend/config.py`](backend/config.py).

### Run

Start the API from the project root. The `--env-file` option loads `.env` into the API process as well as its workers; leave it out if you set variables in the shell.

```bash
python -m uvicorn backend.main:app --reload --env-file .env
```

In a second terminal:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`. The API runs at `http://127.0.0.1:8000`, with interactive docs at `/docs` and worker status at `/api/health`.

Each student filename must end in a registration number containing a digit, for example `Bilal Student - REG-2048.pdf`. Ambiguous or duplicate registrations reject the whole batch. Submitting a batch sends paid requests to OpenAI.

### Run workers separately

Set `AI_EXAMINER_AUTO_START_WORKERS=false`, then start each role in its own terminal:

```bash
python -m backend.worker --queues ai-examiner-preprocessing --worker-mode simple
python -m backend.worker --queues ai-examiner-grading,ai-examiner-provider-batches
```

### Render a report from JSON

The renderer also runs on its own with a saved grading result. It re-checks the schema and arithmetic, and never changes marks.

```bash
python -m backend.report_generator path/to/grading-report.json --output output/pdf/student-report.pdf
```

## Testing

```bash
python -m pytest backend/tests
cd frontend
npm run lint
npm run build
```

The backend suite uses fakes for Redis and OpenAI, so it needs neither service. On 16 December 2026 it passed with outbound sockets blocked (101 tests, Python 3.11, Windows). That covers state transitions, atomic intake, queue payloads, escalation, result validation, report integrity and download holds. It does not measure marking accuracy, and the frontend lint and build were not part of that run.

## Status and limitations

This is a working local implementation, not a production service.

- **No authentication or tenant separation.** Do not expose the API to an untrusted network.
- **No approval step yet.** Reports marked `requires_review` stay blocked because there is no endpoint or screen for a person to approve or correct them.
- **Marking accuracy is not calibrated.** It has not been measured against human-marked scripts, so treat results as drafts.
- **Student pages leave the machine.** Full page images go to OpenAI, and any name written on them goes too.
- **Storage is local.** SQLite and the filesystem are temporary choices, and there is no retention or secure-deletion policy.
- **Large batches are refused, not split.** Provider input is capped at 190 MB.
- **OCR weights are not in the repository.** Scanned schemes need the TrOCR checkpoint locally or a first-use download.
- **Windows workers are less isolated.** They run jobs in-process with thread-based timeouts. Use Linux or WSL for process isolation.
- **Unused code.** `backend/models/paddle_structure.py` is tested but disconnected from the pipeline, and `scrapper.py` is a standalone script that the application does not use.
- **Costs are estimates** based on reported token usage and local price settings, not invoices.
