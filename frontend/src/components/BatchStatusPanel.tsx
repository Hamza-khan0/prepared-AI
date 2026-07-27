import { useState } from "react";

import { reportDownloadUrl, retryReport } from "../lib/api";
import type { BatchResponse } from "../types";

interface BatchStatusPanelProps {
  batch: BatchResponse;
  pollError: string | null;
  isRetrying: boolean;
  onRetry: () => void;
  onReset: () => void;
}

const TERMINAL_STUDENT_STATUSES = new Set([
  "draft_ready",
  "completed",
  "failed",
  "needs_review",
  "report_failed",
  "cancelled",
]);

const STATUS_LABELS: Record<string, string> = {
  review_requested: "Sol review requested",
  review_queued: "Sol review queued",
  reviewing: "Sol review in progress",
  needs_review: "Human review required",
  reporting: "Building PDF report",
  report_failed: "PDF generation failed",
};

function readableStatus(value: string): string {
  const normalized = value.toLowerCase().replace(/-/g, "_");
  const configuredLabel = STATUS_LABELS[normalized];
  if (configuredLabel) return configuredLabel;
  return value.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function gradingTier(modelId?: string | null): string {
  const normalized = modelId?.toLowerCase() ?? "";
  if (normalized.includes("sol")) return "Selective Sol review";
  if (normalized.includes("terra")) return "Terra primary grading";
  return "Configured AI grading";
}

function costStatus(value: BatchResponse["cost_summary"]["calculation_status"]): string {
  const labels = {
    awaiting_submission: "Waiting for API submission",
    awaiting_provider_usage: "Waiting for provider token usage",
    live: "Live provider usage",
    final: "Final usage estimate",
    usage_unavailable: "Provider usage unavailable",
    configuration_error: "Pricing configuration error",
  };
  return labels[value];
}

const PKR_FORMAT = new Intl.NumberFormat("en-PK", {
  style: "currency",
  currency: "PKR",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const TOKEN_FORMAT = new Intl.NumberFormat("en-US");

export function BatchStatusPanel({
  batch,
  pollError,
  isRetrying,
  onRetry,
  onReset,
}: BatchStatusPanelProps) {
  const [retryingReportId, setRetryingReportId] = useState<string | null>(null);
  const [reportRetryError, setReportRetryError] = useState<string | null>(null);
  const settledCount = batch.students.filter((student) =>
    TERMINAL_STUDENT_STATUSES.has(student.status.toLowerCase()),
  ).length;
  const progress = batch.batch_size > 0
    ? Math.min(100, Math.round((settledCount / batch.batch_size) * 100))
    : 0;
  const latestProviderBatch = batch.provider_batches?.at(-1);

  async function handleReportRetry(reportId: string) {
    setRetryingReportId(reportId);
    setReportRetryError(null);
    try {
      await retryReport(reportId);
    } catch (error) {
      setReportRetryError(
        error instanceof Error ? error.message : "The report retry failed.",
      );
    } finally {
      setRetryingReportId(null);
    }
  }

  return (
    <section className="result-card batch-status-card" aria-labelledby="batch-status-title">
      <div className="result-heading">
        <div>
          <span className={`batch-state state-${batch.status.toLowerCase()}`}>
            <span aria-hidden="true" />
            {readableStatus(batch.status)}
          </span>
          <h2 id="batch-status-title">Batch {batch.id.slice(0, 8)}</h2>
          <p>
            {batch.teacher_name} · {batch.class_section} · {batch.exam_board}
          </p>
          <small className="version-line">
            Grade {batch.grade_level} · Marking scheme {batch.marking_scheme_id.slice(0, 8)}
          </small>
        </div>
        <div className="score-block">
          <strong>{settledCount}/{batch.batch_size}</strong>
          <span>jobs settled</span>
        </div>
      </div>

      <div
        className="batch-progress"
        role="progressbar"
        aria-label="Student jobs completed or failed"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress}
      >
        <span style={{ width: `${progress}%` }} />
      </div>

      <section className="cost-monitor" aria-live="polite" aria-label="Live API cost estimate">
        <div>
          <span className={`cost-status cost-${batch.cost_summary.calculation_status}`}>
            <i aria-hidden="true" />
            {costStatus(batch.cost_summary.calculation_status)}
          </span>
          <strong>{PKR_FORMAT.format(batch.cost_summary.total_pkr)}</strong>
          <small>
            {TOKEN_FORMAT.format(batch.cost_summary.total_tokens)} provider-reported tokens
            {batch.cost_summary.usd_to_pkr !== null
              ? ` · USD 1 = PKR ${batch.cost_summary.usd_to_pkr.toFixed(2)}`
              : ""}
          </small>
        </div>
        <dl>
          <div>
            <dt>Input</dt>
            <dd>{TOKEN_FORMAT.format(batch.cost_summary.input_tokens)}</dd>
          </div>
          <div>
            <dt>Cached</dt>
            <dd>{TOKEN_FORMAT.format(batch.cost_summary.cached_input_tokens)}</dd>
          </div>
          <div>
            <dt>Output</dt>
            <dd>{TOKEN_FORMAT.format(batch.cost_summary.output_tokens)}</dd>
          </div>
        </dl>
        <p>
          This server-side estimate updates with the batch status and uses only aggregate
          usage metadata. No student content is sent to a currency service.
        </p>
        {batch.cost_summary.unpriced_models.length > 0 && (
          <p className="cost-warning">
            Add pricing for: {batch.cost_summary.unpriced_models.join(", ")}.
          </p>
        )}
      </section>

      {pollError && (
        <div className="warning-panel poll-warning" role="status">
          <strong>Status refresh paused</strong>
          <p>{pollError} The page will try again automatically.</p>
        </div>
      )}

      {batch.error_message && (
        <div className="error-panel batch-error" role="alert">
          <strong>Batch processing error</strong>
          <p>{batch.error_message}</p>
        </div>
      )}

      {reportRetryError && (
        <div className="error-panel batch-error" role="alert">
          <strong>Report retry error</strong>
          <p>{reportRetryError}</p>
        </div>
      )}

      {latestProviderBatch && (
        <div className="warning-panel provider-batch-state" role="status">
          <strong>
            {gradingTier(latestProviderBatch.model_id)} batch {latestProviderBatch.run_number}:{" "}
            {readableStatus(latestProviderBatch.status)}
          </strong>
          <p>
            {latestProviderBatch.model_id ?? "Configured grading model"} · prompt{" "}
            {latestProviderBatch.prompt_version ?? "configured version"}
          </p>
          {latestProviderBatch.error_message && <p>{latestProviderBatch.error_message}</p>}
        </div>
      )}

      <div className="student-jobs">
        <div className="section-heading">
          <div>
            <span>Redis job status</span>
            <h3>Student processing queue</h3>
          </div>
          <small>Updates automatically</small>
        </div>

        <ol>
          {batch.students.map((student) => (
            <li key={student.id}>
              <span
                className={`job-indicator job-${
                  student.report_requires_review
                    ? "needs_review"
                    : student.status.toLowerCase()
                }`}
                aria-hidden="true"
              />
              <span className="student-identity">
                <strong>{student.student_name}</strong>
                <small>
                  {student.registration_number} · {student.source_filename}
                </small>
              </span>
              <span className="job-stage">
                <strong>
                  {student.report_requires_review
                    ? "Human approval required"
                    : readableStatus(student.status)}
                </strong>
                <small>{readableStatus(student.current_stage ?? student.status)}</small>
                {student.report_download_url && !student.report_requires_review && (
                  <a
                    className="report-download"
                    href={reportDownloadUrl(student.report_download_url)}
                    download
                  >
                    Download PDF
                  </a>
                )}
                {student.report_requires_review && student.report_status === "ready" && (
                  <small>PDF held until human approval</small>
                )}
                {student.report_status === "failed" && student.report_id && (
                  <button
                    className="report-retry"
                    type="button"
                    disabled={retryingReportId === student.report_id}
                    onClick={() => void handleReportRetry(student.report_id!)}
                  >
                    {retryingReportId === student.report_id
                      ? "Retrying..."
                      : "Retry PDF"}
                  </button>
                )}
              </span>
              {student.error_message && (
                <p className="job-error" role="alert">{student.error_message}</p>
              )}
              {student.report_error_message && (
                <p className="job-error" role="alert">
                  {student.report_error_message}
                </p>
              )}
            </li>
          ))}
        </ol>
      </div>

      <div className="batch-actions">
        <button
          className="secondary-button"
          type="button"
          onClick={onRetry}
          disabled={isRetrying}
        >
          {isRetrying ? "Retrying…" : "Retry eligible jobs"}
        </button>
        <button className="text-button" type="button" onClick={onReset}>
          Prepare another batch
        </button>
      </div>
    </section>
  );
}
