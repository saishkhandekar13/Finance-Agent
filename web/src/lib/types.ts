export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface JobAccepted {
  job_id: string;
  status: "queued";
}

export interface Job<T = Record<string, unknown>> {
  job_id: string;
  status: JobStatus;
  progress: string;
  created_at: string;
  updated_at: string;
  result: T | null;
  error: string | null;
}

export interface SourceReference {
  title: string;
  url: string;
  domain: string;
  type?: string | null;
}

export interface ResearchResult {
  report: string;
  sources: SourceReference[];
}

export interface CompanySummary {
  name: string;
  ticker: string;
  sector?: string | null;
  currency?: string | null;
  latest_price?: number;
  previous_close?: number;
  history: { date: string; close: number }[];
}

export interface StockResult {
  report: string;
  key_takeaways?: string | null;
  companies: CompanySummary[];
  retrieved_at?: string | null;
  disclaimer: string;
}

export interface WorkflowEvaluation {
  scores: Record<string, number>;
  overall_score: number | null;
  summary?: string | null;
}

export interface WorkflowStage {
  title: string;
  report: string;
}

export interface WorkflowResult {
  report: string;
  stages: WorkflowStage[];
  evaluation: WorkflowEvaluation | null;
  disclaimer: string;
}

export interface DocumentRecord {
  document_id: string;
  title: string;
  chunks: number;
  pages: number | null;
  document_hash?: string | null;
}

export interface IngestResult {
  title: string;
  document_id: string;
  document_hash: string;
  pages: number | null;
  chunks: number | null;
  reused: boolean;
}

export interface RetrievedChunk {
  content: string;
  page: number | string | null;
  chunk_id: number | string | null;
  rank_score?: number | null;
  document_title?: string | null;
}

export interface RAGResult {
  answer: string;
  document_title: string;
  retrieved_chunks: RetrievedChunk[];
  evaluation?: Record<string, unknown> | null;
}

export interface RetrievalEvaluation {
  benchmark_question_count: number;
  metrics: Record<string, number>;
  display_metrics: Record<string, string>;
  ablation: Record<string, Record<string, number>>;
}

export interface EvaluationResult {
  report: string;
  scores: Record<string, number>;
  overall_score: number | null;
  summary?: string | null;
  recommendations: string[];
}

export interface RunRecord {
  job_id: string;
  kind: string;
  status: string;
  summary: string;
  report?: string | null;
  created_at: string;
  updated_at: string;
}
