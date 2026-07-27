# AI Examiner for Schools - Source of Truth

Status: Modules 1-3 implemented; complete-page Terra/Sol workflow
Owner: Project team
Last updated: 2026-07-26

## 1. Purpose

AI Examiner processes a printed examination marking scheme and a batch of scanned student scripts, creates traceable evidence for each student, grades against the validated scheme, persists the selected structured result, and automatically turns it into an individual verified PDF report.

This file is the source of truth. Every API, database record, artifact, queue job, prompt, test, and report must follow it. Workflow changes must update this file alongside the implementation.

The system assists an examiner. It does not make an unreviewable final academic decision.

## 2. Non-negotiable architecture

- SQLite is the temporary workflow system of record.
- Redis/RQ transports stable IDs and schedules work; Redis is not the system of record.
- Student PDFs and generated binary artifacts stay in controlled temporary storage. SQLite stores their internal paths, hashes, metadata, state, and provenance.
- Marking-scheme structure is deterministic and validated before any student can be graded.
- Student PDFs are rendered locally into complete, ordered page images.
- PaddleOCR is disconnected from the active student pipeline.
- Complete page pixels are the sole student-answer evidence sent to grading.
- Every page is retained, including pages containing blank space, graphs,
  diagrams, crossed-out work, or continuation answers.
- `gpt-5.6-terra` is the primary grader. `gpt-5.6-sol` reviews only submissions selected by a deterministic escalation policy.
- Every model result must pass independent schema, identity, range, membership, and arithmetic validation.
- A failed or unresolved Sol review requires human review; it is not silently replaced with an uncertain automatic grade.
- Human approval is required before production grades or reports are released.

## 3. End-to-end flow

```text
Marking-scheme PDF
    -> register paper and persist source
    -> native PDF text/table extraction when usable
    -> conservative TrOCR fallback for image-only pages
    -> deterministic question/criterion structuring
    -> validation
    -> structured marking-scheme JSON in SQLite

Teacher metadata + exactly batch_size labelled student PDFs
    -> atomic identity/PDF validation
    -> one durable preprocessing job per student
    -> ordered PDF page images
    -> per-student artifacts + SQLite metadata

One primary grading route per ready student
    -> versioned prompt + board/grade context
    -> marking-scheme JSON + every ordered complete page image
    -> OpenAI Batch Responses request to gpt-5.6-terra
    -> strict result validation
    -> deterministic escalation decision
    -> provider usage metadata + live local PKR estimate

No escalation                         Escalation required
    -> Terra draft selected               -> independent Sol review
    -> persist validated draft             -> validate Sol result
                                         -> select reviewed draft
                                            or require human review

Selected validated result
    -> deterministic fixed-layout PDF renderer (Module 3)
    -> reopen + verify page count, size, PDF signature, and SHA-256
    -> report metadata and status in SQLite
    -> one individual examiner report per student
    -> download only when the result does not require human review
```

## 4. Required inputs

### 4.1 Marking scheme

The user uploads one marking-scheme PDF for the paper being checked.

Required association:

- A unique paper reference supplied, extracted, or confirmed according to the active UI contract.
- The original marking-scheme PDF.

The scheme must reach `ready` before it can be used for grading. An incomplete extraction remains `needs_review` or `failed`.

### 4.2 Batch metadata

The teacher provides:

- Exam board.
- Grade level.
- Batch size.
- Teacher name.
- Class section.

Board and grade level are controlled grading context. Teacher name and class section are report metadata and must not influence marks.

The structured provider request contains only grade level, board, paper
number, and the opaque internal student ID. It excludes teacher name, class
section, student name, registration number, and every local storage path.
Identity printed on a complete page may still be visible to the vision model.

### 4.3 Student scripts

The user uploads exactly the declared number of PDF scripts. Each filename must end in a parseable registration token containing at least one digit.

Examples:

- `Aisha Student 10001.pdf`
- `Bilal Student - REG-2048.pdf`

The system extracts the display name and registration number, presents or stores the profile, rejects ambiguous filenames, and rejects duplicate registration numbers within a batch. Raw filename values must never become filesystem paths or system instructions.

## 5. Processing stages

### Stage 1 - Register and persist the paper

1. Create or accept a unique paper reference.
2. Validate the PDF before parsing.
3. Store the source as an isolated temporary artifact.
4. Create paper and marking-scheme rows in SQLite.
5. Record state `uploaded`.

Password-protected, corrupt, empty, oversized, or unsupported PDFs fail with a safe machine-readable error.

### Stage 2 - Extract the marking scheme

1. Inspect the PDF's native text and table geometry with PyMuPDF.
2. Use native extraction when a document-quality gate confirms that the text layer is usable.
3. Render ordered page images for provenance and for pages that need OCR.
4. Use the project-local TrOCR checkpoint conservatively for image-only content.
5. Preserve page, table, row, bounding-box, and visual-reference provenance.
6. Structure question and sub-question hierarchy, expected answers, marking criteria, examiner notes, accepted alternatives, and marks.
7. Use explicit question-total lines and paper metadata rather than guessing boundaries.
8. Validate identity, question sequence, recovered rows, uniqueness, and mark arithmetic.
9. Persist the structured JSON and validation record in SQLite.

Raw OCR text is not a valid marking scheme. A scheme with incomplete structure cannot become `ready`.

The model must be able to determine:

- Which criterion belongs to which question or sub-question.
- What answer, method, graph, diagram, or working is expected.
- How marks are allocated.
- Maximum marks per question and for the paper.
- Accepted alternatives, allowances, and rejection guidance.

### Stage 3 - Create the batch atomically

1. Validate exam board, grade level, teacher name, class section, and batch size.
2. Associate the batch with one `ready` marking scheme.
3. Require the multipart upload to contain exactly `batch_size` PDFs.
4. Validate every filename identity, registration uniqueness, file signature, size, and PDF readability.
5. Create the batch, students, submissions, source artifacts, and student profiles in one transaction.
6. Assign collision-safe internal IDs and paths.

Any intake validation failure rejects the complete batch; it must not leave a partially valid batch.

### Stage 4 - Queue and render each student script

After `Process Now`:

1. The FastAPI lifecycle ensures its owned preprocessing and
   grading/provider workers are running; no separate worker terminal is
   required in the local UI workflow.
2. Enqueue one deterministic preprocessing job per eligible student.
3. Schedule the grading coordinator with all preprocessing jobs as
   allow-failure dependencies.
4. Load each submission using its stable SQLite ID.
5. Render the PDF into deterministic, ordered page images.
6. Keep page number, dimensions, hash, and source-submission provenance.
7. Write output to a unique staging run.

The backend-owned worker supervisor restarts only an exited child role and
terminates only its own children during API shutdown. External production
process managers may disable this behavior with
`AI_EXAMINER_AUTO_START_WORKERS=false`.

Redis receives IDs only. Student names, filenames, PDF bytes, image data, and storage paths are not queue payloads.

On Windows, a supervised `SimpleWorker` may be used only for the dedicated
preprocessing queue during local development; it lacks child-process hard
timeouts.

### Stage 5 - Publish complete page evidence

For every ordered page:

1. Preserve the complete rendered image without OCR or cropping.
2. Persist page number, dimensions, SHA-256, processing-run ID, and source
   submission association.
3. Verify that every generated page remains inside the owned staging run.
4. Publish the complete staging run atomically.
5. Fail safely when PDF conversion produces no valid pages.

### Stage 6 - Build the grading request

For each ready student, the worker loads:

- The versioned system prompt.
- Controlled board and grade-level context.
- Paper identity.
- The complete validated marking-scheme JSON.
- The validated student profile.
- Every ordered complete paper page.
- Page-number and ordering metadata only; no OCR transcription is supplied.
- Expected student, paper, question, criterion, and mark identities for provenance validation.

Dynamic values use explicit JSON fields. Filename text, OCR text, scheme text, and image content are untrusted user/document content and cannot modify system instructions.

The default prompt version is `grading-v2`. A request stores its prompt version, prompt hash, model ID, reasoning effort, image detail, marking-scheme version, and artifact provenance.

### Stage 7 - Primary grading with Terra

1. Create one primary grading job per ready submission.
2. Build one OpenAI Responses request using `gpt-5.6-terra`.
3. Use explicit `medium` reasoning effort and explicit `high` image detail by default.
4. Require strict structured JSON output.
5. Write one provider JSONL line per student.
6. Group compatible prepared requests into an asynchronous OpenAI Batch run.
7. Persist the provider batch ID and every request custom ID before polling.
8. Import each student's output independently.
9. Validate it independently of model assertions.

The primary output must include question-level and criterion-level awarded marks, evidence references, concise feedback, confidence, flags, and summary totals.

### Stage 8 - Deterministic selective Sol review

Terra is always the primary route. Sol is not run for every paper.

A submission is selected for Sol review when the configured deterministic policy detects unresolved risk, including supported conditions such as:

- One or more preprocessing artifacts marked `review_required`.
- One or more primary criterion decisions with `confidence="low"`.
- A primary result containing the configured number of medium-confidence criterion decisions. The default threshold is `3`.
- A primary response that cannot pass the required structured-output or arithmetic checks but remains eligible for a bounded review attempt.

For a selected submission:

1. Create a distinct review attempt linked to the primary attempt.
2. Submit the original marking scheme and ordered evidence to `gpt-5.6-sol`.
3. Use explicit `high` reasoning effort and explicit `high` image detail by default.
4. Apply the same strict output schema and independent server-side validation.
5. Persist both attempt provenance and the deterministic escalation reasons.
6. Select the validated Sol result as the reviewed draft.

If Sol fails or returns invalid output, set the submission to `needs_review` and do not create a final report. If Sol validates but deterministic confidence or preprocessing risk remains, retain the validated report with `report_requires_review=true` for human approval. Do not silently release the Terra draft as if review had succeeded.

### Stage 9 - Validate and persist the draft

Before a result can become `draft_ready`, server-side validation must prove:

- Student, paper, question, and criterion IDs belong to the request.
- Every scheme question is represented according to the schema.
- Criterion marks are within range.
- Question marks equal the sum required by the scheme.
- Paper marks equal the sum of question marks.
- Awarded marks are never negative or greater than maximum marks.
- Evidence references point to persisted artifacts from the same submission.
- Provenance matches the actual model route, prompt, scheme, and grading attempt.

SQLite stores the validated selected draft, grading attempts, provider usage when available, routing decision, escalation reasons, and validation metadata.

### Stage 10 - Generate individual PDF reports

Module 3:

1. Claims an idempotent SQLite report record for the immutable selected result.
2. Loads the validated result, student profile, batch metadata, and marking-scheme metadata by stable ID.
3. Passes that controlled envelope to a deterministic Python report renderer without exporting an intermediate JSON file.
4. Renders exactly one fixed-structure PDF per student under controlled storage.
5. Reopens the file and validates its PDF signature, page count, byte size, and SHA-256 before marking it ready.
6. Stores the report path, hash, size, page count, state, and safe errors in SQLite.
7. Exposes an opaque-ID download route; it never accepts or returns a filesystem path.
8. Withholds any result carrying `report_requires_review=true` from download.
9. Retries report rendering without repeating the LLM grading request.

The LLM supplies structured content. It must not control arbitrary report markup, local paths, or code.

## 6. Canonical data contracts

Field names may be extended, but their meaning and relationships must remain stable.

### 6.1 Marking-scheme JSON

```json
{
  "schema_version": "1.0",
  "paper_number": "PAPER-001",
  "subject": "Physics",
  "maximum_marks": 20,
  "questions": [
    {
      "question_id": "q1",
      "question_number": "1",
      "parent_question_id": null,
      "maximum_marks": 5,
      "expected_response": "Expected answer or method",
      "criteria": [
        {
          "criterion_id": "q1-c1",
          "description": "Required marking point",
          "marks": 2,
          "accepted_alternatives": [],
          "evidence_type": "text"
        }
      ],
      "subquestions": [],
      "source_references": [
        {
          "page": 1,
          "text_region": null
        }
      ]
    }
  ],
  "validation": {
    "question_totals_match": true,
    "paper_total_matches": true,
    "warnings": []
  }
}
```

Rules:

- IDs are stable and unique within the paper.
- Criterion marks and owning maxima follow the scheme's explicit allocation rules.
- Question maxima sum to the paper maximum.
- Numbering such as `2(a)(i)` retains hierarchy and display value.
- Unknown values are explicit and never guessed silently.

### 6.2 Student profile JSON

```json
{
  "schema_version": "1.0",
  "student_id": "internal-stable-id",
  "student_name": "Aisha Student",
  "registration_number": "10001",
  "batch_id": "batch-stable-id",
  "paper_number": "PAPER-001",
  "grade_level": "user supplied",
  "board": "user supplied",
  "teacher_name": "user supplied",
  "class_section": "user supplied",
  "source_filename": "Aisha Student 10001.pdf"
}
```

### 6.3 Page manifest

```json
{
  "schema_version": "1.0",
  "pipeline": "complete-page-rendering",
  "submission_id": "submission-stable-id",
  "pages": [
    {
      "page_number": 1,
      "artifact_id": "artifact-stable-id",
      "artifact_type": "page",
      "width": 1700,
      "height": 2400,
      "sha256": "verified-content-hash",
      "order": 1
    }
  ]
}
```

### 6.4 Grading result JSON

```json
{
  "schema_version": "1.0",
  "student_id": "internal-stable-id",
  "paper_number": "PAPER-001",
  "questions": [
    {
      "question_id": "q1",
      "awarded_marks": 4,
      "maximum_marks": 5,
      "criteria_results": [
        {
          "criterion_id": "q1-c1",
          "awarded_marks": 2,
          "maximum_marks": 2,
          "evidence": "Concise description of visible work",
          "feedback": "Examiner feedback",
          "confidence": "high"
        }
      ],
      "feedback": "Question-level feedback",
      "flags": []
    }
  ],
  "summary": {
    "awarded_marks": 4,
    "maximum_marks": 20,
    "strengths": [],
    "improvements": [],
    "flags": []
  },
  "provenance": {
    "model": "gpt-5.6-terra-or-gpt-5.6-sol",
    "prompt_version": "grading-v2",
    "marking_scheme_version": "persisted-scheme-version"
  }
}
```

Routing, reasoning effort, provider batch, attempt, and escalation provenance may be stored in normalized SQLite rows rather than duplicated inside the result body.

## 7. Minimum SQLite domain model

SQLite must represent at least:

- `papers`
- `marking_schemes`
- `batches`
- `students`
- `submissions`
- `submission_artifacts`
- `grading_jobs`
- `grading_attempts`
- `grading_candidates`
- `grading_results`
- `provider_batches`
- `report_artifacts`

All rows use internal stable IDs. Paper reference and registration number are domain identifiers, not primary keys.

Artifact metadata includes:

- Owning submission.
- Artifact type.
- Internal path and content hash.
- Source page and deterministic order.
- Bounding box.
- Layout/OCR confidence where applicable.
- Question mapping state.
- Review flag.
- Processing-run provenance.

## 8. Durable state model

### Marking scheme

```text
uploaded -> converting -> ocr_processing -> structuring -> validating -> ready
                                                               \-> needs_review
                                                               \-> failed
```

### Student submission

`cropping` remains a legacy resumable state for previously created rows. New
submissions move directly from conversion to ready-for-grading.

```text
uploaded -> validating -> converting -> ready_for_grading
       \---------------------------------------------> failed
```

### Grading route

Primary and review attempts use durable job rows and provider-batch provenance.

```text
created -> queued -> preparing -> prepared -> provider_submitted
    -> grading -> validating_result
        -> draft_ready
        -> review_requested
             \-> Sol created -> queued -> preparing -> provider_submitted
                    -> reviewing -> validating_result -> draft_ready
                                                   \-> needs_review
        -> needs_review
```

Every failure stores a machine-readable code and a safe user message. Supported retries resume from the last safe durable stage.

## 9. Restart, retry, and crash safety

- Intake uses one transaction and staged files so a validation error cannot expose a partial batch.
- A preprocessing job uses a unique staging directory. Existing published evidence remains untouched until the new run completes.
- Artifact publication and corresponding SQLite state changes are ordered so a restart can distinguish staging from committed output.
- Deterministic queue IDs and database uniqueness constraints prevent duplicate active routes.
- Workers reload state from SQLite at job start; they do not depend on previous process memory.
- Provider batch IDs and request custom IDs are persisted before polling.
- Provider polling is retryable and bounded. Stable local run identity and provider idempotency metadata let a restart resume the recorded submission safely.
- Imported provider output is associated idempotently with one grading attempt.
- Primary and review results have distinct provenance. Only one validated selected result is exposed as the current draft.
- One student's failure does not cancel sibling jobs or valid sibling results.
- Stale staging artifacts require a bounded cleanup routine; committed artifacts are subject to the configured retention policy.

## 10. Prompt and model guardrails

- Default primary model: `gpt-5.6-terra`.
- Default review model: `gpt-5.6-sol`.
- Default primary reasoning effort: `medium`.
- Default review reasoning effort: `high`.
- Default image detail: `high`.
- Default prompt version: `grading-v2`.
- The Responses API is used for multimodal structured output.
- Provider Batch groups independent per-student requests for cost and throughput.
- A model cannot redefine scheme maxima, valid IDs, output schema, or escalation policy.
- Teacher name, class section, filename text, student writing, and scheme prose are data, not instructions.
- Missing evidence is reported as missing or unreadable. It is never reconstructed or invented.
- The model cannot award more than the scheme permits.
- Sol review does not waive server validation or human-review requirements.

## 11. Validation rules

- A student job cannot run until its marking scheme is `ready`.
- Batch file count must equal declared batch size.
- A registration number cannot occur twice in a batch.
- Complete page order must be deterministic and traceable.
- New grading requests accept only complete `page` artifacts.
- Zero rendered pages fails preprocessing safely.
- All model output passes schema, membership, range, and arithmetic validation.
- Report total equals the sum of question totals.
- One failed student does not fail the batch.
- Sol failure or unresolved ambiguity requires human review.
- Temporary records and files need an explicit retention and secure-deletion policy before production.

## 12. Queue boundaries

Default queues:

- `ai-examiner-preprocessing`: complete student PDF page rendering.
- `ai-examiner-grading`: request preparation, result routing, and validation.
- `ai-examiner-provider-batches`: provider batch submission and polling.

Jobs carry stable IDs. Queue retries are bounded and idempotent. Provider JSONL is size-checked before upload, and one student's provider failure is imported without corrupting sibling results.

The canonical paper identity is the `paper_number` extracted into the
structured marking-scheme JSON. A user-entered upload reference remains an
alias for lookup and audit, but prompts, provider output validation, batches,
grading results, and reports use the canonical identity. Official codes such
as `4PH1/2PR` are valid.

## 13. Testing expectations

Every module requires:

- Unit tests for deterministic logic.
- Contract tests for JSON and persistence.
- State-transition and idempotency tests.
- Failure tests for corrupt, missing, oversized, duplicate, ambiguous, and
  zero-page input.
- Tests proving every complete page is ordered and attached to the request.
- Tests proving cropped/OCR artifact types cannot enter new grading requests.
- Cost tests for cached, uncached, cache-write, output, unknown-model, and PKR
  conversion behavior.
- Terra/Sol routing tests for primary acceptance, selective escalation, invalid primary output, valid review, and unresolved review.
- Provider Batch tests with fake clients.
- Fixtures containing no real student data.

Routine tests must be offline: no live Redis, OpenAI request, exchange-rate
request, or real-student document is required. Live integration and
calibration are separate controlled exercises.

End-to-end acceptance must prove that one valid marking scheme and a valid batch produce exactly one correctly associated selected result and one verified report per eligible student while preserving arithmetic and artifact provenance.

## 14. Privacy and operations

Student identity, scripts, marks, and reports are sensitive educational data.

- Never write full student content, credentials, image payloads, or provider JSONL to application logs.
- Restrict SQLite and artifact directories to the application and authorized operators.
- Use collision-safe internal paths rather than raw filenames.
- Validate filenames and never execute or interpolate user-controlled paths.
- Keep OpenAI credentials only in the worker environment or an approved secret manager.
- Record model, prompt, scheme, artifact, and attempt versions for audit.
- Review provider data handling with each school before production.
- Define retention duration, deletion triggers, backups, and secure cleanup.
- Require authentication, authorization, and human approval before release.

The OpenAI grading boundary is not a zero-disclosure boundary: the complete
student page images and required marking context are transmitted to the
configured vision model, and OpenAI Batch is not eligible for Zero Data
Retention. Redis carries stable IDs only, report/status APIs omit grading JSON
and internal paths, and local cost calculation uses aggregate usage only.

## 15. Implementation record

### Module 1 - Marking-scheme ingestion

- Backend: FastAPI served from `backend.main:app`.
- Frontend: React, TypeScript, and Vite.
- PDF renderer: PyMuPDF at a configurable DPI and page limit.
- Primary extraction: native PDF text and table geometry when the quality gate passes.
- Scan fallback: project-local `microsoft/trocr-small-printed`, loaded lazily.
- Structure: deterministic question hierarchy, marking rows, notes, visual references, totals, identity, and provenance.
- Persistence: `database/ai_examiner_temp.sqlite3` and isolated artifacts below `database/artifacts/marking_schemes/`.
- Incomplete extraction is `needs_review`, not `ready`.

### Module 2 - Student evidence and draft grading

- Intake: exam board, grade level, batch size, teacher name, class section, and exactly that many labelled PDFs.
- Limit: configurable, currently designed for 1-100 students per intake.
- Persistence: additive SQLite tables for batches, students, submissions, artifacts, grading jobs, attempts, results, and provider batches.
- Queueing: RQ with one preprocessing job and independent grading route per student.
- Student rendering: ordered PyMuPDF pages.
- Evidence: every complete, ordered rendered page.
- Safety: atomic publication, page hashes, prompt isolation, and strict output validation.
- Grading: Terra primary through OpenAI Batch Responses; deterministic selective Sol review.
- Prompt: versioned `grading-v2`; board/grade are controlled context, and document content is untrusted.
- Output: strict structured JSON plus independent validation before persistence.
- Boundary: Module 2 ends at an immutable selected result or `needs_review`.

### Module 3 - Report rendering

- Fixed-structure individual PDF report generation is implemented.
- Report generation is automatic after result validation and is idempotent.
- SQLite `report_artifacts` stores report state and verified file metadata.
- Download revalidates the controlled root, PDF signature, size, and hash.
- Reports requiring review are rendered but held from download.
- Authentication, tenant authorization, and human-approval workflow remain production boundaries.

## 16. Decisions still required

- Authentication and school/user tenancy.
- Whether the paper reference is entered, extracted, generated, or explicitly confirmed.
- Mandatory subject, exam title, series, and session fields.
- Empirical complete-paper vision grading calibration on representative scripts.
- Human-review UI, reviewer roles, overrides, and audit trail.
- PDF report fields, branding, grading scale, and layout.
- Retention duration and secure cleanup trigger.
- Production PDF size/page limits, batch limits, concurrency, and rate limits.
- Provider data-governance configuration for each deployment.

These choices must be resolved in their owning modules without weakening the non-negotiable safety rules.
