import type {
  DocumentRecord,
  EvaluationResult,
  IngestResult,
  Job,
  JobAccepted,
  RAGResult,
  ResearchResult,
  RetrievalEvaluation,
  RunRecord,
  StockResult,
} from "@/lib/types";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const API_BASE = `${API_BASE_URL}/api`;
const REQUEST_TIMEOUT_MS = 30_000;

export class APIError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "APIError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const timeoutController = new AbortController();
  const timeoutId = setTimeout(
    () => timeoutController.abort(),
    REQUEST_TIMEOUT_MS,
  );
  const signal = init?.signal
    ? AbortSignal.any([init.signal, timeoutController.signal])
    : timeoutController.signal;
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, signal });
  } catch (error) {
    if (process.env.NODE_ENV === "development") {
      const errorName = error instanceof Error ? error.name : "UnknownError";
      const errorMessage = error instanceof Error ? error.message : String(error);
      console.warn(`API request failed (${path}): ${errorName}: ${errorMessage}`);
    }
    if (timeoutController.signal.aborted) {
      throw new APIError("The request timed out. Please try again.");
    }
    throw new APIError(
      "Could not connect to the API. Check that the service is running and browser access is allowed.",
    );
  } finally {
    clearTimeout(timeoutId);
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as
      | { detail?: string }
      | null;
    if (process.env.NODE_ENV === "development") {
      const detail =
        typeof body?.detail === "string" ? body.detail : "No error detail returned";
      const log = `API response error (${response.status}, ${path}): ${detail}`;
      if (response.status >= 500) console.error(log);
      else console.warn(log);
    }
    if (response.status === 429) {
      throw new APIError("Too many requests. Please wait a moment and try again.");
    }
    if (response.status >= 500) {
      throw new APIError("The API server encountered an error. Please try again.");
    }
    if (response.status >= 400) {
      throw new APIError(
        typeof body?.detail === "string"
          ? body.detail
          : "Please check the submitted information and try again.",
      );
    }
    throw new APIError("The request could not be completed. Please try again.");
  }
  return (await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  startResearch: (query: string) =>
    request<JobAccepted>("/research", json({ query })),
  startStock: (query: string) =>
    request<JobAccepted>("/stock/analyze", json({ query })),
  startEvaluation: (query: string, response: string, context: string) =>
    request<JobAccepted>("/evaluate", json({ query, response, context })),
  startWorkflow: (query: string, document_id?: string) =>
    request<JobAccepted>("/workflow/run", json({ query, document_id })),
  uploadPDF: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<JobAccepted>("/rag/ingest/upload", { method: "POST", body });
  },
  ingestURL: (url: string) =>
    request<JobAccepted>("/rag/ingest/url", json({ url })),
  queryDocument: (query: string, document_id: string) =>
    request<JobAccepted>("/rag/query", json({ query, document_id })),
  documents: () => request<DocumentRecord[]>("/rag/documents"),
  evaluation: () => request<RetrievalEvaluation>("/rag/evaluation-results"),
  health: () => request<{ status: string }>("/health"),
  runs: () => request<RunRecord[]>("/runs"),
  job: <T,>(id: string) => request<Job<T>>(`/jobs/${id}`),
  reportURL: (id: string) => `${API_BASE}/runs/${id}/report`,
  sourceEventURL: (id: string) => `${API_BASE}/jobs/${id}/events`,
  researchJob: (id: string) => request<Job<ResearchResult>>(`/jobs/${id}`),
  stockJob: (id: string) => request<Job<StockResult>>(`/jobs/${id}`),
  ragJob: (id: string) => request<Job<IngestResult | RAGResult>>(`/jobs/${id}`),
  evaluationJob: (id: string) => request<Job<EvaluationResult>>(`/jobs/${id}`),
};
