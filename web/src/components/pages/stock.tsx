"use client";

import { FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { JobProgress, SectionHeading } from "@/components/job-state";
import { PriceChart } from "@/components/price-chart";
import { ReportContent } from "@/components/report/ReportContent";
import { useAgentJob } from "@/hooks/use-agent-job";
import { api } from "@/lib/api";
import type { StockResult } from "@/lib/types";

export function StockPage() {
  const [query, setQuery] = useState("");
  const job = useAgentJob<StockResult>();
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!query.trim()) return;
    void job.start(() => api.startStock(query.trim()));
  };

  return (
    <>
      <div className="page-kicker">Market intelligence</div>
      <h1 className="page-title">Stock Analysis</h1>
      <p className="page-description">
        Company information and price history returned by the existing market
        analysis service. Values are shown only when available.
      </p>
      <form className="form-layout" onSubmit={submit}>
        <label className="field-label">
          Companies or ticker symbols
          <input
            className="field-control"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={2000}
            placeholder="For example: Microsoft and Apple"
            required
          />
        </label>
        <div className="form-stack">
          <span className="muted">Market data and analysis can take a short time to complete.</span>
          <Button className="button-primary" type="submit" disabled={job.isRunning || !query.trim()}>
            {job.isRunning ? "Analysis in progress" : "Run stock analysis"}
          </Button>
        </div>
      </form>

      <JobProgress isRunning={job.isRunning} progress={job.progress} error={job.error} />
      {job.isRunning ? <ReportContent content="" isLoading /> : null}
      {job.result ? (
        <>
          <div className="section-heading">
            <div>
              <div className="page-kicker">Analyst research note</div>
              <h2>Company analysis</h2>
            </div>
            {job.job?.updated_at ? (
              <time className="report-meta" dateTime={job.job.updated_at}>
                Prepared {new Date(job.job.updated_at).toLocaleString()}
              </time>
            ) : null}
          </div>
          {job.result.key_takeaways ? (
            <section className="surface-panel takeaway-panel" aria-label="Key takeaways">
              <SectionHeading label="Key takeaways" title="Executive summary" />
              <ReportContent content={job.result.key_takeaways} />
            </section>
          ) : null}
          {job.result.companies.length ? (
            <>
              <section className="surface-panel">
                <SectionHeading label="Market snapshot" title="Company comparison" />
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Company</th>
                        <th>Ticker</th>
                        <th>Sector</th>
                        <th className="numeric">Latest price</th>
                        <th className="numeric">Previous close</th>
                        <th className="numeric">Change</th>
                      </tr>
                    </thead>
                    <tbody>
                      {job.result.companies.map((company) => {
                        const move =
                          company.latest_price !== undefined &&
                          company.previous_close !== undefined
                            ? company.latest_price - company.previous_close
                            : null;
                        return (
                          <tr key={company.ticker}>
                            <td>{company.name}</td>
                            <td>{company.ticker}</td>
                            <td>{company.sector ?? "—"}</td>
                            <td className="numeric">
                              {company.latest_price !== undefined
                                ? `${company.currency ? `${company.currency} ` : ""}${company.latest_price.toLocaleString(undefined, { maximumFractionDigits: 2 })}`
                                : "—"}
                            </td>
                            <td className="numeric">
                              {company.previous_close !== undefined
                                ? `${company.currency ? `${company.currency} ` : ""}${company.previous_close.toLocaleString(undefined, { maximumFractionDigits: 2 })}`
                                : "—"}
                            </td>
                            <td className={`numeric ${move === null ? "" : move >= 0 ? "gain" : "loss"}`}>
                              {move !== null
                                ? `${move >= 0 ? "+" : ""}${move.toFixed(2)}${company.currency ? ` ${company.currency}` : ""}`
                                : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>
              <SectionHeading label="Price history" title="Recent trading data" />
              <PriceChart companies={job.result.companies} />
            </>
          ) : (
            <p className="empty-state">No company market data was returned for this request.</p>
          )}
          <SectionHeading label="Analysis" title="Research note" />
          <ReportContent
            content={job.result.report}
            title="Stock Analysis"
            subject={query.trim()}
            retrievalDate={job.result.retrieved_at ?? job.job?.updated_at ?? null}
            disclaimer={job.result.disclaimer}
          />
        </>
      ) : null}
    </>
  );
}
