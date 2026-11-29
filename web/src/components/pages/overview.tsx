"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowRight, BarChart3, BookOpenText, FileSearch, Globe2 } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { JobProgress, SectionHeading } from "@/components/job-state";
import { ReportContent } from "@/components/report/ReportContent";
import { useAgentJob } from "@/hooks/use-agent-job";
import { api } from "@/lib/api";
import { pageRoutes } from "@/components/site-shell";
import type { DocumentRecord, RunRecord, WorkflowResult } from "@/lib/types";

const capabilityItems = [
  {
    index: "01",
    title: "Research",
    description: "Grounded financial research with numbered source references.",
    icon: Globe2,
  },
  {
    index: "02",
    title: "Document analysis",
    description: "Ask questions against indexed reports and inspect supporting passages.",
    icon: FileSearch,
  },
  {
    index: "03",
    title: "Stock analysis",
    description: "Company fundamentals and market data returned by the existing agent.",
    icon: BarChart3,
  },
  {
    index: "04",
    title: "Report evaluation",
    description: "Assess generated answers against the provided evidence.",
    icon: BookOpenText,
  },
];

const runKindLabels: Record<string, string> = {
  research: "Research",
  stock: "Stock analysis",
  document_upload: "Document upload",
  document_url: "Document link",
  document_query: "Document search",
  workflow: "Connected analysis",
  evaluation: "Report evaluation",
};

export function OverviewPage() {
  const [query, setQuery] = useState("");
  const [documentId, setDocumentId] = useState("");
  const router = useRouter();
  const job = useAgentJob<WorkflowResult>();
  const runs = useQuery({ queryKey: ["runs"], queryFn: api.runs });
  const documents = useQuery<DocumentRecord[]>({
    queryKey: ["documents"],
    queryFn: api.documents,
  });
  const recentRuns = runs.data ?? [];
  const completedRuns = recentRuns.filter((run) => run.status === "completed");
  const latestReport = recentRuns.find((run) => run.report)?.report;

  const submitWorkflow = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!query.trim()) return;
    void job.start(() => api.startWorkflow(query.trim(), documentId || undefined));
  };

  return (
    <>
      <section className="hero">
        <div className="section-label">Financial intelligence</div>
        <h1>Research with evidence. Decide with context.</h1>
        <p>
          Financial research, document intelligence, and market analysis grounded
          in sources the agents actually return.
        </p>
        <div className="hero-actions">
          <Button className="button-primary" onClick={() => router.push(pageRoutes.Research)}>
            Start research <ArrowRight size={16} />
          </Button>
          <Button
            className="button-outline"
            variant="outline"
            onClick={() => router.push(pageRoutes["RAG Documents"])}
          >
            Explore documents
          </Button>
        </div>
        {completedRuns.length > 0 ? (
          <div className="stat-strip" aria-label="Recent execution metrics">
            <div className="stat-item">
              <strong>{completedRuns.length}</strong>
              <span>completed runs in recent history</span>
            </div>
          </div>
        ) : null}
      </section>

      <SectionHeading label="Capabilities" title="Four specialist workspaces" />
      <section className="capability-grid" aria-label="Agent capabilities">
        {capabilityItems.map(({ index, title, description, icon: Icon }) => (
          <article className="capability" key={title}>
            <span className="capability-index">{index}</span>
            <h3><Icon size={18} aria-hidden="true" /> {title}</h3>
            <p>{description}</p>
          </article>
        ))}
      </section>

      <SectionHeading label="Analysis path" title="One connected workflow" />
      <div className="flow-diagram" aria-label="Research, document analysis, stock analysis, and report evaluation flow">
        {capabilityItems.map(({ index, title, icon: Icon }, position) => (
          <div className="flow-step" key={index}>
            <span><Icon size={18} aria-hidden="true" /></span>
            {title}
            {position < capabilityItems.length - 1 ? (
              <svg className="flow-line" viewBox="0 0 120 20" aria-hidden="true">
                <path className="flow-path-horizontal" d="M0 10H120" />
                <path className="flow-path-vertical" d="M60 0V20" />
              </svg>
            ) : null}
          </div>
        ))}
      </div>
      <form className="surface-panel form-layout workflow-form" onSubmit={submitWorkflow}>
        <label className="field-label">
          What would you like to analyze?
          <textarea
            className="field-control"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={2000}
            placeholder="Enter a research question or company to analyze"
            required
          />
        </label>
        <div className="form-stack">
          <label className="field-label">
            Indexed report (optional)
            <select
              className="field-control"
              value={documentId}
              onChange={(event) => setDocumentId(event.target.value)}
            >
              <option value="">No document selected</option>
              {(documents.data ?? []).map((document) => (
                <option key={document.document_id} value={document.document_id}>
                  {document.title}
                </option>
              ))}
            </select>
          </label>
          <Button className="button-primary" type="submit" disabled={job.isRunning || !query.trim()}>
            Run connected analysis <ArrowRight size={16} />
          </Button>
        </div>
      </form>
      <JobProgress isRunning={job.isRunning} progress={job.progress} error={job.error} />
      {job.isRunning ? <ReportContent content="" isLoading /> : null}
      {job.result?.report ? (
        <section className="surface-panel" aria-label="Latest connected analysis">
          <ReportContent
            content={job.result.report}
            title="Connected Analysis"
            subject={query.trim()}
            retrievalDate={job.job?.updated_at ?? null}
            disclaimer={job.result.disclaimer}
          />
        </section>
      ) : null}

      <div className="grid-two">
        <section>
          <SectionHeading label="Activity" title="Recent runs" />
          {runs.isLoading ? (
            <div className="skeleton" />
          ) : runs.isError ? (
            <p className="empty-state">Run history is currently unavailable.</p>
          ) : recentRuns.length ? (
            <div className="surface-panel">
              {recentRuns.slice(0, 5).map((run: RunRecord) => (
                <div className="run-row" key={run.job_id}>
                  <div>
                    <strong>{run.summary}</strong>
                    <div className="run-state">
                      {runKindLabels[run.kind] ?? "Analysis"} · {run.status}
                    </div>
                  </div>
                  <time className="run-state" dateTime={run.created_at}>
                    {new Date(run.created_at).toLocaleDateString()}
                  </time>
                </div>
              ))}
            </div>
          ) : (
            <p className="empty-state">Completed reports will appear here after a run.</p>
          )}
        </section>
        <section>
          <SectionHeading label="Latest report" title="Research notes" />
          {latestReport ? (
            <div className="surface-panel">
              <ReportContent content={latestReport} title="Latest Research Report" />
            </div>
          ) : (
            <p className="empty-state">No saved report is available yet.</p>
          )}
        </section>
      </div>
    </>
  );
}
