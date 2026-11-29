"use client";

import { useEffect, useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { EmptyState, JobProgress, SectionHeading } from "@/components/job-state";
import { ReportContent } from "@/components/report/ReportContent";
import { useAgentJob } from "@/hooks/use-agent-job";
import { api } from "@/lib/api";
import type {
  DocumentRecord,
  IngestResult,
  RAGResult,
  RetrievalEvaluation,
} from "@/lib/types";

type InputMode = "Upload PDF" | "Paste URL" | "Indexed documents";
type RAGJobResult = IngestResult | RAGResult;

const metricLabels: Record<string, string> = {
  "recall@5": "Recall at 5",
  "recall@10": "Recall at 10",
  "recall@20": "Recall at 20",
  mrr: "Mean reciprocal rank",
  "ndcg@10": "nDCG at 10",
};

const ablationLabels: Record<string, string> = {
  vector_only: "Meaning-based retrieval",
  keyword_or: "Keyword retrieval",
  keyword_and: "Strict keyword retrieval",
  keyword_natural: "Natural-language keyword retrieval",
  hybrid_rrf: "Hybrid retrieval",
};

function isIngestResult(result: RAGJobResult | null): result is IngestResult {
  return Boolean(result && "document_id" in result);
}

function isRAGResult(result: RAGJobResult | null): result is RAGResult {
  return Boolean(result && "answer" in result);
}

export function RAGPage() {
  const [mode, setMode] = useState<InputMode>("Upload PDF");
  const [file, setFile] = useState<File | null>(null);
  const [url, setURL] = useState("");
  const [documentId, setDocumentId] = useState("");
  const [question, setQuestion] = useState("");
  const job = useAgentJob<RAGJobResult>();
  const queryClient = useQueryClient();
  const documents = useQuery<DocumentRecord[]>({
    queryKey: ["documents"],
    queryFn: api.documents,
  });
  const evaluation = useQuery<RetrievalEvaluation>({
    queryKey: ["retrieval-evaluation"],
    queryFn: api.evaluation,
  });
  const ingestResult = isIngestResult(job.result) ? job.result : null;
  const ragResult = isRAGResult(job.result) ? job.result : null;
  const selectedDocumentId =
    documentId ||
    (job.job?.status === "completed" ? ingestResult?.document_id : undefined) ||
    "";
  const selectedDocument = (documents.data ?? []).find(
    (document) => document.document_id === selectedDocumentId,
  );

  useEffect(() => {
    if (job.job?.status === "completed" && ingestResult) {
      void queryClient.invalidateQueries({ queryKey: ["documents"] });
    }
  }, [ingestResult, job.job?.status, queryClient]);

  const submitIngestion = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (job.isRunning) return;
    if (mode === "Upload PDF" && file) {
      setDocumentId("");
      void job.start(() => api.uploadPDF(file));
    } else if (mode === "Paste URL" && url.trim()) {
      setDocumentId("");
      void job.start(() => api.ingestURL(url.trim()));
    }
  };

  const submitQuestion = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (job.isRunning || !question.trim() || !selectedDocumentId) return;
    setDocumentId(selectedDocumentId);
    void job.start(() => api.queryDocument(question.trim(), selectedDocumentId));
  };

  return (
    <>
      <div className="page-kicker">Document intelligence</div>
      <h1 className="page-title">RAG Documents</h1>
      <p className="page-description">
        Add a readable PDF, reuse an indexed report, and review the passages that
        support each answer.
      </p>

      <div className="segmented" role="group" aria-label="Document input mode">
        {(["Upload PDF", "Paste URL", "Indexed documents"] as const).map((item) => (
          <button
            type="button"
            className="segment"
            aria-pressed={mode === item}
            key={item}
            onClick={() => setMode(item)}
          >
            {item}
          </button>
        ))}
      </div>

      {mode !== "Indexed documents" ? (
        <form className="form-layout" onSubmit={submitIngestion}>
          {mode === "Upload PDF" ? (
            <label className="file-drop">
              <strong>Upload PDF</strong>
              <span>Choose a PDF with selectable text.</span>
              <input
                type="file"
                accept=".pdf,application/pdf"
                aria-label="Choose PDF document"
                onChange={(event) => setFile(event.currentTarget.files?.[0] ?? null)}
              />
              {file ? <span>{file.name} · {(file.size / 1_000_000).toFixed(1)} MB</span> : null}
            </label>
          ) : (
            <label className="field-label">
              Paste PDF link
              <input
                className="field-control"
                type="url"
                value={url}
                onChange={(event) => setURL(event.target.value)}
                maxLength={4000}
                placeholder="https://example.com/annual-report.pdf"
                required
              />
              <span className="muted">Only public HTTP or HTTPS PDF links are accepted.</span>
            </label>
          )}
          <div className="form-stack">
            <p className="muted">
              Uploads and links use the same PDF validation and content-based deduplication.
            </p>
            <Button
              className="button-primary"
              type="submit"
              disabled={
                job.isRunning ||
                (mode === "Upload PDF" ? !file : !url.trim())
              }
            >
              {job.isRunning ? "Preparing document" : "Add document"}
            </Button>
          </div>
        </form>
      ) : (
        <label className="field-label document-picker">
          Select an indexed document
          <select
            className="field-control"
            value={documentId}
            onChange={(event) => setDocumentId(event.target.value)}
            disabled={documents.isLoading || !documents.data?.length}
          >
            <option value="">Choose a report</option>
            {(documents.data ?? []).map((document) => (
              <option key={document.document_id} value={document.document_id}>
                {document.title}
              </option>
            ))}
          </select>
        </label>
      )}

      {documents.isError ? (
        <div className="inline-notice error-notice" role="alert">
          Indexed documents are temporarily unavailable.
        </div>
      ) : null}
      {selectedDocument ? (
        <div className="document-row" aria-label="Selected document details">
          <strong>{selectedDocument.title}</strong>
          <span className="domain-label">
            {selectedDocument.pages !== null ? `${selectedDocument.pages} pages` : "Page count unavailable"}
            {" · "}
            {selectedDocument.chunks} indexed sections
          </span>
        </div>
      ) : null}

      {ingestResult ? (
        <div className="inline-notice" role="status">
          <strong>
            {ingestResult.reused
              ? "Using previously indexed document"
              : "Document indexed successfully"}
          </strong>
          <div>
            {ingestResult.title}
            {" · "}
            {ingestResult.pages !== null ? `${ingestResult.pages} pages` : "Page count unavailable"}
            {" · "}
            {ingestResult.chunks !== null ? `${ingestResult.chunks} sections` : "Section count unavailable"}
          </div>
          <div className="domain-label">This document is selected for your question.</div>
        </div>
      ) : null}
      <JobProgress isRunning={job.isRunning} progress={job.progress} error={job.error} />
      {job.isRunning ? <ReportContent content="" isLoading /> : null}

      <SectionHeading label="Ask the report" title="Document search" />
      <form className="form-stack" onSubmit={submitQuestion}>
        <label className="field-label">
          Your question
          <textarea
            className="field-control"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            maxLength={4000}
            placeholder="Ask a question that can be answered from the selected report"
            required
          />
        </label>
        <Button
          className="button-primary"
          type="submit"
          disabled={job.isRunning || !selectedDocumentId || !question.trim()}
        >
          {job.isRunning ? "Searching the report" : "Search document"}
        </Button>
      </form>

      {ragResult ? (
        <section>
          <SectionHeading label="Evidence-led answer" title={ragResult.document_title} />
          <ReportContent
            content={ragResult.answer}
            title={ragResult.document_title}
            subject={question.trim()}
            retrievalDate={job.job?.updated_at ?? null}
          />
          <SectionHeading label="Citations and retrieved passages" title="Supporting evidence" />
          {ragResult.retrieved_chunks.length ? (
            <div className="chunk-list">
              {ragResult.retrieved_chunks.map((chunk, index) => (
                <details className="surface-panel chunk-item" key={`${chunk.chunk_id}-${index}`}>
                  <summary>
                    <span>Passage {index + 1}</span>
                    {chunk.page !== null ? <span>Page {chunk.page}</span> : null}
                    {chunk.rank_score !== null && chunk.rank_score !== undefined ? (
                      <span>Relevance {chunk.rank_score.toFixed(4)}</span>
                    ) : null}
                  </summary>
                  <p>{chunk.content}</p>
                  <span className="domain-label">
                    {chunk.document_title}
                    {chunk.chunk_id !== null ? ` · Reference ${chunk.chunk_id}` : ""}
                  </span>
                </details>
              ))}
            </div>
          ) : (
            <EmptyState>No supporting passages were returned for this question.</EmptyState>
          )}
          {job.jobId ? (
            <a className="button-outline" href={api.reportURL(job.jobId)}>
              Download answer
            </a>
          ) : null}
        </section>
      ) : null}

      <section>
        <SectionHeading label="Measured on the saved benchmark" title="Retrieval quality (RAG)" />
        {evaluation.isLoading ? (
          <div className="skeleton" />
        ) : evaluation.isError ? (
          <EmptyState>Saved retrieval metrics are currently unavailable.</EmptyState>
        ) : evaluation.data?.metrics && Object.keys(evaluation.data.metrics).length ? (
          <>
            <p className="muted">
              Existing benchmark results across {evaluation.data.benchmark_question_count} questions.
            </p>
            <div className="metrics-grid">
              {Object.entries(evaluation.data.metrics).map(([key]) => (
                evaluation.data?.display_metrics[key] ? (
                  <div className="metric-tile" key={key}>
                    <strong>{evaluation.data.display_metrics[key]}</strong>
                    <span>{metricLabels[key] ?? "Retrieval metric"}</span>
                  </div>
                ) : null
              ))}
            </div>
            {Object.keys(evaluation.data.ablation).length ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>Recall at 5</th>
                      <th>Recall at 10</th>
                      <th>Recall at 20</th>
                      <th>MRR</th>
                      <th>nDCG at 10</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(evaluation.data.ablation).map(([method, metrics]) => (
                      <tr key={method}>
                        <td>{ablationLabels[method] ?? "Retrieval comparison"}</td>
                        {["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"].map((metric) => (
                          <td key={metric}>
                            {metrics[metric] !== undefined
                              ? metric.startsWith("recall@")
                                ? `${(metrics[metric] * 100).toFixed(1)}%`
                                : metrics[metric].toFixed(3)
                              : "—"}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}
          </>
        ) : (
          <EmptyState>No saved retrieval benchmark metrics are available.</EmptyState>
        )}
      </section>
    </>
  );
}
