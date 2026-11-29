"use client";

import { FormEvent, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { EmptyState, JobProgress, SectionHeading } from "@/components/job-state";
import { ReportContent } from "@/components/report/ReportContent";
import { useAgentJob } from "@/hooks/use-agent-job";
import { api } from "@/lib/api";
import type { EvaluationResult, RetrievalEvaluation } from "@/lib/types";

const metricLabels: Record<string, string> = {
  "recall@5": "Recall at 5",
  "recall@10": "Recall at 10",
  "recall@20": "Recall at 20",
  mrr: "Mean reciprocal rank",
  "ndcg@10": "nDCG at 10",
};

const dimensionLabels: Record<string, string> = {
  faithfulness: "Faithfulness",
  context_relevance: "Context relevance",
  answer_completeness: "Answer completeness",
  source_attribution: "Source attribution",
  response_coherence: "Response coherence",
};

const retrievalMethodLabels: Record<string, string> = {
  vector_only: "Meaning-based retrieval",
  keyword_or: "Keyword retrieval",
  keyword_and: "Strict keyword retrieval",
  keyword_natural: "Natural-language keyword retrieval",
  hybrid_rrf: "Hybrid retrieval",
};

export function EvaluationPage() {
  const [query, setQuery] = useState("");
  const [response, setResponse] = useState("");
  const [context, setContext] = useState("");
  const job = useAgentJob<EvaluationResult>();
  const retrieval = useQuery<RetrievalEvaluation>({
    queryKey: ["retrieval-evaluation"],
    queryFn: api.evaluation,
  });

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!query.trim() || !response.trim()) return;
    void job.start(() =>
      api.startEvaluation(query.trim(), response.trim(), context.trim()),
    );
  };

  return (
    <>
      <div className="page-kicker">Quality and performance</div>
      <h1 className="page-title">Evaluation</h1>
      <p className="page-description">
        Review saved retrieval benchmarks and evaluate a response against its
        provided context. Scores appear only when returned by the evaluator.
      </p>

      <section>
        <SectionHeading label="Retrieval quality (RAG)" title="Saved benchmark" />
        {retrieval.isLoading ? (
          <div className="skeleton" />
        ) : retrieval.isError ? (
          <EmptyState>Saved retrieval metrics are currently unavailable.</EmptyState>
        ) : retrieval.data?.metrics && Object.keys(retrieval.data.metrics).length ? (
          <>
            <p className="muted">
              Existing benchmark results across {retrieval.data.benchmark_question_count} questions.
            </p>
            <div className="metrics-grid">
              {Object.entries(retrieval.data.metrics).map(([key]) => (
                retrieval.data?.display_metrics[key] ? (
                  <div className="metric-tile" key={key}>
                    <strong>{retrieval.data.display_metrics[key]}</strong>
                    <span>{metricLabels[key] ?? "Retrieval metric"}</span>
                  </div>
                ) : null
              ))}
            </div>
            {Object.keys(retrieval.data.ablation).length ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Retrieval method</th>
                      <th>Recall at 5</th>
                      <th>Recall at 10</th>
                      <th>Recall at 20</th>
                      <th>MRR</th>
                      <th>nDCG at 10</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(retrieval.data.ablation).map(([method, values]) => (
                      <tr key={method}>
                        <td>{retrievalMethodLabels[method] ?? "Additional retrieval method"}</td>
                        {["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"].map((metric) => (
                          <td key={metric}>
                            {values[metric] === undefined
                              ? "—"
                              : metric.startsWith("recall@")
                                ? `${(values[metric] * 100).toFixed(1)}%`
                                : values[metric].toFixed(3)}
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

      <section>
        <SectionHeading label="Report quality" title="Evaluate a response" />
        <form className="form-layout" onSubmit={submit}>
          <div className="form-stack">
            <label className="field-label">
              User question
              <textarea
                className="field-control"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                maxLength={4000}
                required
              />
            </label>
            <label className="field-label">
              Generated response
              <textarea
                className="field-control"
                value={response}
                onChange={(event) => setResponse(event.target.value)}
                maxLength={30000}
                required
              />
            </label>
          </div>
          <div className="form-stack">
            <label className="field-label">
              Supporting context
              <textarea
                className="field-control"
                value={context}
                onChange={(event) => setContext(event.target.value)}
                maxLength={30000}
                placeholder="Paste the evidence used to prepare the response"
              />
            </label>
            <Button
              className="button-primary"
              type="submit"
              disabled={job.isRunning || !query.trim() || !response.trim()}
            >
              {job.isRunning ? "Evaluation in progress" : "Evaluate response"}
            </Button>
          </div>
        </form>

        <JobProgress isRunning={job.isRunning} progress={job.progress} error={job.error} />
        {job.isRunning ? <ReportContent content="" isLoading /> : null}
        {job.result ? (
          <div className="evaluation-result">
            {job.result.overall_score !== null ? (
              <div className="metric-tile">
                <strong>{job.result.overall_score}/25</strong>
                <span>Overall report quality score</span>
              </div>
            ) : null}
            {Object.keys(job.result.scores).length ? (
              <div className="surface-panel">
                <SectionHeading label="Evaluator dimensions" title="Report quality scores" />
                <div className="score-list">
                  {Object.entries(job.result.scores).map(([key, score]) => (
                    <div className="score-item" key={key}>
                      <span>{dimensionLabels[key] ?? "Evaluation dimension"}</span>
                      <progress value={score} max={5} aria-label={`${dimensionLabels[key] ?? "Score"} score`} />
                      <strong>{score}</strong>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <EmptyState>The evaluator did not return dimension scores.</EmptyState>
            )}
            {job.result.summary ? <ReportContent content={job.result.summary} /> : null}
            {job.result.recommendations.length ? (
              <div className="surface-panel">
                <h3>Recommendations</h3>
                <ReportContent content={job.result.recommendations.map((item) => `- ${item}`).join("\n")} />
              </div>
            ) : null}
            <ReportContent
              content={job.result.report}
              title="Evaluation Feedback"
              subject={query.trim()}
              retrievalDate={job.job?.updated_at ?? null}
            />
            {job.jobId ? (
              <a className="button-outline" href={api.reportURL(job.jobId)}>
                Download evaluation note
              </a>
            ) : null}
          </div>
        ) : null}
      </section>
    </>
  );
}
