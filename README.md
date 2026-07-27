# AI Examiner

AI Examiner is a local-first school examination pipeline. It currently implements:

1. Marking-scheme ingestion: native PDF text/table extraction when available, conservative TrOCR fallback for scans, deterministic question-level structuring, validation, and temporary SQLite persistence.
2. Student batch intake and preprocessing: teacher metadata plus an exact batch of labelled PDFs, one durable Redis/RQ job per student, and ordered complete-page rendering for vision grading.
3. Draft grading: one OpenAI Batch Responses request per student using `gpt-5.6-terra`, with selected uncertain cases independently reviewed by `gpt-5.6-sol`; every accepted result is schema-, range-, and arithmetic-validated before SQLite persistence.
4. Deterministic report rendering: every selected, validated grading result is automatically converted into a verified, downloadable A4 PDF and tracked in SQLite.

[`WORKFLOW.md`](WORKFLOW.md) is the canonical product and implementation contract.

## Evidence boundary

Every student PDF is rendered into ordered, complete page images. Those page
images—not OCR text or crops—are the sole student-answer evidence sent to the
vision grader.

These limits are deliberate:

- PaddleOCR is disconnected from the active student pipeline and is not a runtime dependency.
- Page order, dimensions, content hashes, and submission provenance remain traceable in SQLite.
- All uploaded paper pages are included. The model must distinguish printed questions, student writing, diagrams, graphs, continuation pages, and blank areas from the pixels.
- Sol review is an additional model check, not a substitute for human approval. A failed or still-uncertain Sol review is marked for human review and must not be released automatically.

## Project layout

```text
backend/          FastAPI API, workers, persistence, and document models
frontend/         Vite + React module-test interface
database/         Temporary SQLite data and generated artifacts
WORKFLOW.md       Product source of truth
```

## Install and run locally

The complete runtime needs Python, Redis, the frontend toolchain, and an OpenAI API key available only to backend workers.

### Backend

```powershell
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive documentation is at `http://127.0.0.1:8000/docs`.

The complete `microsoft/trocr-small-printed` checkpoint under `backend/models/checkpoints/trocr-small-printed` remains the conservative scan fallback for marking-scheme ingestion. Born-digital marking schemes use their native text and table geometry.

### Redis/RQ workers and OpenAI Batch

Redis must be installed and reachable, and `OPENAI_API_KEY` must be available
to the backend process or project-root `.env`. Starting FastAPI now
automatically owns and supervises two hidden RQ child processes:

- a preprocessing-only worker for student PDF rendering;
- a grading/provider worker for request preparation, Batch submission,
  provider polling, validation, Terra-to-Sol routing, and report handoff.

No separate `python -m backend.worker` terminal is required. Pressing the
frontend queue button stores the batch, enqueues preprocessing, and schedules
every downstream stage. The frontend status polling also asks the backend to
replace an unexpectedly exited owned worker. Content-free worker readiness is
available at `GET /api/health`; detailed worker output remains in
`tmp/worker-runtime/`.

The child launcher loads the project-root `.env` with `override=False`: values
already set by the process environment or secret manager take precedence.
Secret values are never placed on the command line or returned by the health
API.

For an externally supervised production deployment, disable backend-owned
workers and run the same roles under the platform process manager:

```powershell
$env:AI_EXAMINER_AUTO_START_WORKERS = "false"
python -m backend.worker --queues ai-examiner-preprocessing --worker-mode simple
python -m backend.worker --queues ai-examiner-grading,ai-examiner-provider-batches
```

On Windows, automatic mode uses RQ's documented `SimpleWorker` subclass with
`TimerDeathPenalty`. This avoids the RQ 2.10 `SpawnWorker` failure caused by
`os.wait4` and Python installation paths containing spaces.

`SimpleWorker` has no child-process hard timeout, so keep it supervised and
restricted to the preprocessing queue.

The Windows timer worker enforces a thread-based timeout but does not provide
child-process crash isolation or execution heartbeats. Production deployments
that require those guarantees should run the regular RQ worker on Linux/WSL or
another supported process-isolated environment.

The queues default to:

- `ai-examiner-preprocessing`
- `ai-examiner-grading`
- `ai-examiner-provider-batches`

Redis transports stable database IDs only. It does not carry PDFs, student names, image data, prompts, or grading results. Workers load those values from controlled artifact storage and SQLite.

Each student remains an independent durable job. Prepared Responses requests are grouped into asynchronous provider Batch runs with a 24-hour completion window. Terra is the primary grader; the deterministic escalation policy submits only uncertain cases to Sol for review. Both stages use explicit image detail, versioned prompts, strict structured output, and persisted model/reasoning provenance.

Provider request metadata is minimized: the grading context contains only
grade level, exam board, paper number, and the opaque internal student ID.
Teacher name, class section, student name, registration number, local paths,
and report metadata are not added to the structured model request. Identity
visible in the submitted page pixels remains part of the unavoidable
complete-paper vision boundary.

Provider JSONL is capped at a configurable 190 MB, below the 200 MB file limit. Oversized input fails before upload; provider-batch sharding is required before production limits are increased beyond representative tested payloads.

Runtime contracts follow the official [GPT-5.6 Terra documentation](https://developers.openai.com/api/docs/models/gpt-5.6-terra), [GPT-5.6 Sol documentation](https://developers.openai.com/api/docs/models/gpt-5.6-sol), [OpenAI Batch API reference](https://platform.openai.com/docs/api-reference/batch), and [RQ worker documentation](https://python-rq.org/docs/workers/).

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Module 01 ingests marking schemes; Module 02 creates and monitors student batches. Vite proxies `/api` to the local backend.

### Final PDF report generation

`backend/report_generator.py` converts the validated grading JSON into the
fixed examiner-report layout: candidate summary, grade context, examiner
summary, strengths and priorities, question totals, detailed question
feedback, improvement plan, revision programme, final assessment, and
references.

In the live pipeline, `backend/report_service.py` claims one durable
`report_artifacts` row for each immutable grading result, builds the report
without an intermediate JSON export, reopens the PDF, records its page count,
size, and SHA-256, and only then moves an approved submission to `completed`.
Retries reuse the same report record. A failed integrity check moves the report
to `failed` and the submission to `report_failed` without repeating grading.
Reports selected for human review may be rendered but cannot be downloaded
until approval is recorded.

Run it directly:

```powershell
python -m backend.report_generator path\to\grading-report.json
python -m backend.report_generator path\to\grading-report.json --output output\pdf\student-report.pdf
```

The input can be the strict grading-result object itself. For a richer report,
wrap it in an envelope:

```json
{
  "student_profile": {
    "student_name": "Sana",
    "registration_number": "10001"
  },
  "exam": {
    "subject": "Physics",
    "exam_board": "Pearson Edexcel",
    "grade_level": "International GCSE",
    "paper_title": "Physics 4PH1/1P",
    "examination_series": "Summer 2023",
    "grade_boundaries": {"9": 88, "8": 78}
  },
  "grading_result": {},
  "report_draft": {
    "overall_examiner_summary": ["First paragraph.", "Second paragraph."],
    "question_details": [
      {
        "question_id": "q-1",
        "topic": "Radioactivity",
        "improvement": "Compare plotted points with the curve of best fit."
      }
    ],
    "improvement_plan": [],
    "revision_programme": {},
    "grade_interpretation": "Optional awarding-context narrative.",
    "final_assessment": "Optional final examiner assessment.",
    "references": []
  }
}
```

The renderer independently checks the grading schema, criterion/question/total
arithmetic, text and list limits, and the completed PDF. It writes atomically,
escapes model-provided markup, never changes marks, and omits grade claims
unless an indicative grade or grade boundaries are supplied. Default output is
written under `output/pdf/`.

## Configuration

Important defaults are:

- Complete rendered student pages with no PaddleOCR preprocessing.
- `gpt-5.6-terra` with medium reasoning for primary grading.
- `gpt-5.6-sol` with high reasoning for selective review.
- Explicit `high` image detail.
- Prompt version `grading-v3`, including per-question topic inference and
  fuller evidence-based examiner comments and improvements.
- Escalation when the configured evidence/result uncertainty policy is met, including the configured count of medium-confidence grading decisions.
- `AI_EXAMINER_USD_TO_PKR=280.00` for local PKR display. Update this deployment value when the exchange rate changes.
- Optional `AI_EXAMINER_OPENAI_BATCH_PRICING_JSON` overrides for model price changes or additional models.

The live cost card uses only provider-reported aggregate token usage and local
pricing configuration. It never sends student data to a currency or analytics
service. Default Terra/Sol rates apply the Batch API's documented 50% discount
to the published model token rates. Values are estimates rather than provider
invoices; during Batch processing the UI may show “awaiting provider token
usage” until usage becomes available.

Never commit `OPENAI_API_KEY`, student data, provider request files, or local model credentials.

## Tests

```powershell
python -m pytest backend/tests
python -m compileall -q backend
cd frontend
npm run lint
npm run build
```

The deterministic backend tests are offline. Provider clients are replaced
with fakes, so tests do not contact Redis or OpenAI. The suite covers complete
page rendering, marking-scheme fallback, SQLite state machines, atomic intake,
queue orchestration, prompt guardrails, cost arithmetic, Terra/Sol routing,
grading-result schema/arithmetic validation, idempotent PDF generation,
tamper detection, review holds, and download path isolation.

## Module 2 API

- `POST /api/batches` accepts batch metadata, a ready `marking_scheme_id`, and exactly `batch_size` PDFs in the multipart `files` field.
- `GET /api/batches/{batch_id}` returns safe batch/student/report progress without exposing grading JSON, hashes, or internal artifact paths.
- `POST /api/batches/{batch_id}/process` idempotently starts or retries eligible stages.
- `GET /api/reports/{report_id}/download` serves only approved, ready PDFs after controlled-root, PDF-header, byte-size, and SHA-256 checks.
- `POST /api/reports/{report_id}/retry` deterministically retries failed report rendering without another LLM request.

Student filenames must end with a registration token containing at least one digit, for example `Aisha Student 10001.pdf` or `Bilal Student - REG-2048.pdf`. Duplicate registrations and ambiguous filenames reject the entire intake.

SQLite is the temporary system of record. Binary PDFs, complete rendered
pages, profiles, provider JSONL, provider output, and reports remain in
isolated artifact directories. SQLite stores their metadata, internal paths,
state, aggregate usage, attempts, routing decisions, and validated JSON.

## Restart and failure safety

- Intake commits atomically: a partially accepted batch is not exposed as valid.
- Queue payloads contain stable IDs, and deterministic job IDs make retries idempotent.
- Student page artifacts are written in a staging run and published only after a complete successful rendering pass.
- SQLite records every state transition, provider batch ID, grading attempt, and selected result. It remains authoritative across API or worker restarts.
- A restarted worker can resume eligible jobs and provider polling without creating a second final result for the same grading route.
- Failure of one student does not invalidate sibling submissions.
- Missing pages, invalid provider output, exhausted Sol review, or corrupt artifacts fail closed with safe error codes.

The API deliberately does not claim absolute zero leakage. Full student pages
and the necessary marking context are sent to the configured OpenAI vision
model, and OpenAI Batch is not compatible with Zero Data Retention. No
additional student content is sent for cost calculation, Redis carries IDs
only, and the status API omits the marked JSON and filesystem paths.

Production still requires authentication/authorization and tenant ownership
checks on every batch/report route, encrypted storage and transport, a formal
retention and secure-deletion policy, provider data-governance approval,
empirical model calibration on representative school scripts, and mandatory
human approval before grades are released.

## Marking-scheme extraction issue and resolution

The first real test used a 13-page Pearson Edexcel International GCSE Physics marking scheme. The expected paper was `4PH1/2PR`, with eight questions and 70 marks. The original raster-only approach produced one false question named `q-0`, assigned it eight marks, and incorrectly accepted the result.

The problem was architectural: a text-line recognizer was receiving nearly complete four-column table images, table borders merged into large contours, regexes interpreted `0.00` as question zero, and validation was too weak. The source PDF already had a high-quality embedded text layer.

The resolution was to:

1. Extract native text, line coordinates, table cells, and geometry with PyMuPDF before considering OCR.
2. Use a document-quality gate and reserve TrOCR for image-only marking schemes.
3. Parse table columns, explicit question-total lines, multi-page questions, source provenance, and paper metadata deterministically.
4. Validate question sequence, recovered rows, question/paper arithmetic, and paper identity.
5. Store incomplete output as `needs_review` instead of silently marking it ready.

The corrected extraction produced paper `4PH1/2PR`, question totals `5, 5, 8, 9, 7, 12, 9, 15`, a computed total of 70, and no validation warnings. A larger line-recognition checkpoint would not have solved the missing table-layout reasoning.

Marking schemes do not necessarily contain the original question wording. Exact question prompts require the matching question paper; they must not be inferred from an answer-only scheme.
