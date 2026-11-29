"use client";

import { FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { JobProgress } from "@/components/job-state";
import { ReportContent } from "@/components/report/ReportContent";
import { useAgentJob } from "@/hooks/use-agent-job";
import { api } from "@/lib/api";
import type { ResearchResult } from "@/lib/types";

export function ResearchPage() {
  const [query, setQuery] = useState("");
  const job = useAgentJob<ResearchResult>();

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!query.trim()) return;
    void job.start(() => api.startResearch(query.trim()));
  };

  return (
    <div className="editorial-page">
      <div className="page-kicker">Web intelligence</div>
      <h1 className="page-title">Research</h1>
      <p className="page-description">
        A source-led research note prepared from current search results and
        available article text.
      </p>

      <form className="form-stack" onSubmit={submit}>
        <label className="field-label">
          Research question
          <textarea
            className="field-control"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={2000}
            placeholder="For example: How are current interest-rate changes affecting regional banks?"
            required
          />
        </label>
        <Button className="button-primary" type="submit" disabled={job.isRunning || !query.trim()}>
          {job.isRunning ? "Research in progress" : "Run research"}
        </Button>
      </form>

      <JobProgress isRunning={job.isRunning} progress={job.progress} error={job.error} />
      {job.isRunning ? (
        <ReportContent content="" isLoading />
      ) : null}
      {job.result ? (
        <>
          <ReportContent
            content={job.result.report}
            title="Research Findings"
            subject={query.trim()}
            retrievalDate={job.job?.updated_at ?? null}
            sources={job.result.sources}
          />
        </>
      ) : null}
    </div>
  );
}
