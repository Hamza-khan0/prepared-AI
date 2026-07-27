import { useCallback, useEffect, useState } from "react";

import { createBatch, getBatch, listMarkingSchemes, retryBatch } from "../lib/api";
import type {
  BatchResponse,
  MarkingSchemeResponse,
  TeacherBatchInput,
} from "../types";
import { BatchIntakePanel } from "./BatchIntakePanel";
import { BatchStatusPanel } from "./BatchStatusPanel";

const TERMINAL_BATCH_STATUSES = new Set(["completed", "failed", "partial", "cancelled"]);

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

export function BatchWorkspace() {
  const [schemes, setSchemes] = useState<MarkingSchemeResponse[]>([]);
  const [schemesLoading, setSchemesLoading] = useState(true);
  const [schemesError, setSchemesError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRetrying, setIsRetrying] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [batch, setBatch] = useState<BatchResponse | null>(null);

  const loadSchemes = useCallback(async (signal?: AbortSignal) => {
    setSchemesLoading(true);
    setSchemesError(null);
    try {
      setSchemes(await listMarkingSchemes(signal));
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;
      setSchemesError(errorMessage(error, "Stored marking schemes could not be loaded."));
    } finally {
      if (!signal?.aborted) setSchemesLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void listMarkingSchemes(controller.signal)
      .then((storedSchemes) => {
        setSchemes(storedSchemes);
        setSchemesError(null);
      })
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setSchemesError(errorMessage(error, "Stored marking schemes could not be loaded."));
      })
      .finally(() => {
        if (!controller.signal.aborted) setSchemesLoading(false);
      });
    return () => controller.abort();
  }, []);

  const batchId = batch?.id;
  const batchStatus = batch?.status;
  useEffect(() => {
    if (!batchId || !batchStatus || TERMINAL_BATCH_STATUSES.has(batchStatus.toLowerCase())) return;
    const activeBatchId = batchId;

    let stopped = false;
    let timer: number | undefined;
    let controller: AbortController | undefined;

    async function poll() {
      controller = new AbortController();
      try {
        const nextBatch = await getBatch(activeBatchId, controller.signal);
        if (stopped) return;
        setBatch(nextBatch);
        setPollError(null);
        if (!TERMINAL_BATCH_STATUSES.has(nextBatch.status.toLowerCase())) {
          timer = window.setTimeout(poll, 2500);
        }
      } catch (error) {
        if (stopped || (error instanceof DOMException && error.name === "AbortError")) return;
        setPollError(errorMessage(error, "The latest batch status could not be loaded."));
        timer = window.setTimeout(poll, 5000);
      }
    }

    timer = window.setTimeout(poll, 1200);
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
      controller?.abort();
    };
  }, [batchId, batchStatus]);

  async function handleSubmit(input: TeacherBatchInput, files: File[]) {
    setIsSubmitting(true);
    setSubmitError(null);
    setPollError(null);
    try {
      setBatch(await createBatch(input, files));
    } catch (error) {
      setSubmitError(errorMessage(error, "The student batch could not be created."));
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleRetry() {
    if (!batchId) return;
    setIsRetrying(true);
    setSubmitError(null);
    try {
      setBatch(await retryBatch(batchId));
      setPollError(null);
    } catch (error) {
      setSubmitError(errorMessage(error, "The eligible jobs could not be retried."));
    } finally {
      setIsRetrying(false);
    }
  }

  return (
    <div className="workspace batch-workspace">
      <BatchIntakePanel
        schemes={schemes}
        schemesLoading={schemesLoading}
        schemesError={schemesError}
        isSubmitting={isSubmitting}
        onRefreshSchemes={() => void loadSchemes()}
        onSubmit={handleSubmit}
      />

      <div className="batch-output-column">
        {submitError && (
          <div className="error-panel standalone-error" role="alert">
            <strong>Batch could not be queued</strong>
            <p>{submitError}</p>
          </div>
        )}

        {batch ? (
          <BatchStatusPanel
            batch={batch}
            pollError={pollError}
            isRetrying={isRetrying}
            onRetry={() => void handleRetry()}
            onReset={() => {
              setBatch(null);
              setSubmitError(null);
              setPollError(null);
            }}
          />
        ) : (
          <aside className="empty-state batch-empty-state" aria-label="Waiting for a student batch">
            <span aria-hidden="true">02</span>
            <h2>The processing queue will appear here</h2>
            <p>
              PDF conversion, complete-paper vision grading, selective review, report
              drafting, and provider-reported API cost are tracked for every student.
            </p>
          </aside>
        )}
      </div>
    </div>
  );
}
