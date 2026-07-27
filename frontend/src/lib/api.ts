import type {
  BatchResponse,
  MarkingSchemeResponse,
  TeacherBatchInput,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

interface ApiErrorBody {
  detail?: string | Array<{ msg?: string }>;
}

async function responseError(response: Response, fallback: string): Promise<Error> {
  const body = (await response.json().catch(() => ({}))) as ApiErrorBody;
  if (typeof body.detail === "string") return new Error(body.detail);
  if (Array.isArray(body.detail)) {
    const message = body.detail.map((item) => item.msg).filter(Boolean).join(" ");
    if (message) return new Error(message);
  }
  return new Error(`${fallback} with status ${response.status}.`);
}

export async function processMarkingScheme(
  paperNumber: string,
  file: File,
): Promise<MarkingSchemeResponse> {
  const form = new FormData();
  form.append("paper_number", paperNumber);
  form.append("file", file);

  const response = await fetch(`${API_BASE}/api/marking-schemes/process`, {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    throw await responseError(response, "Processing failed");
  }
  return (await response.json()) as MarkingSchemeResponse;
}

export async function listMarkingSchemes(signal?: AbortSignal): Promise<MarkingSchemeResponse[]> {
  const response = await fetch(`${API_BASE}/api/marking-schemes`, { signal });
  if (!response.ok) throw await responseError(response, "Loading marking schemes failed");
  return (await response.json()) as MarkingSchemeResponse[];
}

export async function createBatch(
  input: TeacherBatchInput,
  files: File[],
): Promise<BatchResponse> {
  const form = new FormData();
  form.append("exam_board", input.examBoard.trim());
  form.append("grade_level", input.gradeLevel.trim());
  form.append("batch_size", String(input.batchSize));
  form.append("teacher_name", input.teacherName.trim());
  form.append("class_section", input.classSection.trim());
  form.append("marking_scheme_id", input.markingSchemeId);
  for (const file of files) form.append("files", file, file.name);

  const response = await fetch(`${API_BASE}/api/batches`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw await responseError(response, "Batch submission failed");
  return (await response.json()) as BatchResponse;
}

export async function getBatch(batchId: string, signal?: AbortSignal): Promise<BatchResponse> {
  const response = await fetch(`${API_BASE}/api/batches/${encodeURIComponent(batchId)}`, { signal });
  if (!response.ok) throw await responseError(response, "Loading batch status failed");
  return (await response.json()) as BatchResponse;
}

export async function retryBatch(batchId: string): Promise<BatchResponse> {
  const response = await fetch(
    `${API_BASE}/api/batches/${encodeURIComponent(batchId)}/process`,
    { method: "POST" },
  );
  if (!response.ok) throw await responseError(response, "Retrying the batch failed");
  return (await response.json()) as BatchResponse;
}

export function reportDownloadUrl(relativePath: string): string {
  const expected = /^\/api\/reports\/[0-9a-f-]{36}\/download$/i;
  if (!expected.test(relativePath)) {
    throw new Error("The report download path is invalid.");
  }
  return `${API_BASE}${relativePath}`;
}

export async function retryReport(reportId: string): Promise<void> {
  const response = await fetch(
    `${API_BASE}/api/reports/${encodeURIComponent(reportId)}/retry`,
    { method: "POST" },
  );
  if (!response.ok) throw await responseError(response, "Retrying the report failed");
}
