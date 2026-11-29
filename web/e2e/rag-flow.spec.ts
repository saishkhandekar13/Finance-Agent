import { expect, test } from "@playwright/test";

const indexedDocument = {
  document_id: "indexed-report-id",
  title: "Indexed report",
  chunks: 2,
  pages: 1,
};

const queryResult = {
  answer: "The report provides the cited result. [page 1]",
  document_title: "Fixture report",
  retrieved_chunks: [
    {
      content: "The report's supporting passage.",
      page: 1,
      chunk_id: 1,
      rank_score: 0.9,
      document_title: "Fixture report",
    },
  ],
};

test("selecting an indexed document enables and submits a question", async ({ page }) => {
  let submittedDocumentId: string | undefined;
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/health")) {
      await route.fulfill({ json: { status: "ok", database: "connected" } });
    } else if (url.pathname.endsWith("/rag/documents")) {
      await route.fulfill({ json: [indexedDocument] });
    } else if (url.pathname.endsWith("/rag/evaluation-results")) {
      await route.fulfill({
        json: { benchmark_question_count: 0, metrics: {}, display_metrics: {}, ablation: {} },
      });
    } else if (url.pathname.endsWith("/rag/query") && route.request().method() === "POST") {
      submittedDocumentId = route.request().postDataJSON().document_id as string;
      await route.fulfill({ status: 202, json: { job_id: "query-job", status: "queued" } });
    } else if (url.pathname.endsWith("/jobs/query-job")) {
      await route.fulfill({
        json: {
          job_id: "query-job",
          status: "completed",
          progress: "Complete",
          created_at: "2026-01-01T00:00:00+00:00",
          updated_at: "2026-01-01T00:00:01+00:00",
          result: queryResult,
          error: null,
        },
      });
    } else {
      await route.fulfill({ status: 404, json: { detail: "Not found" } });
    }
  });

  await page.goto("/rag-documents");
  const search = page.getByRole("button", { name: "Search document" });
  await expect(search).toBeDisabled();
  await page.getByLabel("Your question").fill("What result is reported?");
  await expect(search).toBeDisabled();
  await page.getByRole("button", { name: "Indexed documents" }).click();
  await page.getByRole("combobox", { name: "Select an indexed document" }).selectOption(
    indexedDocument.document_id,
  );
  await expect(search).toBeEnabled();
  await page.getByLabel("Your question").press("Enter");
  await expect(page.getByText("The report provides the cited result. [page 1]")).toBeVisible();
  await page.getByText("Passage 1").click();
  await expect(page.getByText("The report's supporting passage.")).toBeVisible();
  expect(submittedDocumentId).toBe(indexedDocument.document_id);
});

test("upload deduplication selects the document and URL ingestion enables questions", async ({
  page,
}) => {
  const submittedDocumentIds: string[] = [];
  let queryJobCount = 0;
  const ingestResults: Record<string, object> = {
    "upload-job": {
      title: "Previously indexed report",
      document_id: "deduplicated-upload-id",
      document_hash: "upload-hash",
      pages: 1,
      chunks: 2,
      reused: true,
    },
    "url-job": {
      title: "Previously indexed URL report",
      document_id: "deduplicated-url-id",
      document_hash: "url-hash",
      pages: 1,
      chunks: 2,
      reused: true,
    },
  };

  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const queryJobId = url.pathname.includes("/jobs/query-")
      ? url.pathname.split("/").at(-1)
      : null;
    const jobId = url.pathname.endsWith("/jobs/upload-job")
      ? "upload-job"
      : url.pathname.endsWith("/jobs/url-job")
        ? "url-job"
        : null;
    if (url.pathname.endsWith("/health")) {
      await route.fulfill({ json: { status: "ok", database: "connected" } });
    } else if (url.pathname.endsWith("/rag/documents")) {
      await route.fulfill({ json: [] });
    } else if (url.pathname.endsWith("/rag/evaluation-results")) {
      await route.fulfill({
        json: { benchmark_question_count: 0, metrics: {}, display_metrics: {}, ablation: {} },
      });
    } else if (
      url.pathname.endsWith("/rag/ingest/upload") &&
      route.request().method() === "POST"
    ) {
      await route.fulfill({ status: 202, json: { job_id: "upload-job", status: "queued" } });
    } else if (url.pathname.endsWith("/rag/ingest/url") && route.request().method() === "POST") {
      await route.fulfill({ status: 202, json: { job_id: "url-job", status: "queued" } });
    } else if (url.pathname.endsWith("/rag/query") && route.request().method() === "POST") {
      submittedDocumentIds.push(
        (route.request().postDataJSON() as { document_id: string }).document_id,
      );
      queryJobCount += 1;
      await route.fulfill({
        status: 202,
        json: { job_id: `query-${queryJobCount}`, status: "queued" },
      });
    } else if (queryJobId) {
      await route.fulfill({
        json: {
          job_id: queryJobId,
          status: "completed",
          progress: "Complete",
          created_at: "2026-01-01T00:00:00+00:00",
          updated_at: "2026-01-01T00:00:01+00:00",
          result: queryResult,
          error: null,
        },
      });
    } else if (jobId) {
      await route.fulfill({
        json: {
          job_id: jobId,
          status: "completed",
          progress: "Complete",
          created_at: "2026-01-01T00:00:00+00:00",
          updated_at: "2026-01-01T00:00:01+00:00",
          result: ingestResults[jobId],
          error: null,
        },
      });
    } else {
      await route.fulfill({ status: 404, json: { detail: "Not found" } });
    }
  });

  await page.goto("/rag-documents");
  await page.getByLabel("Choose PDF document").setInputFiles({
    name: "fixture.pdf",
    mimeType: "application/pdf",
    buffer: Buffer.from("%PDF-1.4 fixture"),
  });
  await page.getByRole("button", { name: "Add document" }).click();
  await expect(page.getByText("Using previously indexed document")).toBeVisible();
  const search = page.getByRole("button", { name: "Search document" });
  await page.getByLabel("Your question").fill("What does this report say?");
  await expect(search).toBeEnabled();
  await search.click();
  await expect(page.getByText("The report provides the cited result. [page 1]")).toBeVisible();

  await page.getByRole("button", { name: "Paste URL" }).click();
  await page.getByLabel("Paste PDF link").fill("https://example.test/report.pdf");
  await page.getByRole("button", { name: "Add document" }).click();
  await expect(page.getByText("Using previously indexed document")).toBeVisible();
  await page.getByLabel("Your question").fill("Summarize this report.");
  await expect(search).toBeEnabled();
  await search.click();
  await expect(page.getByText("The report provides the cited result. [page 1]")).toBeVisible();
  expect(submittedDocumentIds).toEqual([
    "deduplicated-upload-id",
    "deduplicated-url-id",
  ]);
});

test("research, stock, and evaluation submit through the API client", async ({ page }) => {
  const submittedPaths: string[] = [];
  const results: Record<string, object> = {
    "research-job": { report: "Mocked research result", sources: [] },
    "stock-job": {
      report: "Mocked stock result",
      key_takeaways: null,
      companies: [],
      retrieved_at: null,
      disclaimer: "Mocked disclaimer",
    },
    "evaluation-job": {
      report: "Mocked evaluation result",
      scores: {},
      overall_score: null,
      summary: null,
      recommendations: [],
    },
  };
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/health")) {
      await route.fulfill({ json: { status: "ok", database: "connected" } });
    } else if (url.pathname.endsWith("/rag/evaluation-results")) {
      await route.fulfill({
        json: { benchmark_question_count: 0, metrics: {}, display_metrics: {}, ablation: {} },
      });
    } else if (route.request().method() === "POST") {
      submittedPaths.push(url.pathname);
      const jobId = url.pathname.endsWith("/research")
        ? "research-job"
        : url.pathname.endsWith("/stock/analyze")
          ? "stock-job"
          : "evaluation-job";
      await route.fulfill({ status: 202, json: { job_id: jobId, status: "queued" } });
    } else if (url.pathname.includes("/jobs/")) {
      const jobId = url.pathname.split("/").at(-1) ?? "";
      await route.fulfill({
        json: {
          job_id: jobId,
          status: "completed",
          progress: "Complete",
          created_at: "2026-01-01T00:00:00+00:00",
          updated_at: "2026-01-01T00:00:01+00:00",
          result: results[jobId],
          error: null,
        },
      });
    } else {
      await route.fulfill({ status: 404, json: { detail: "Not found" } });
    }
  });

  await page.goto("/research");
  await page.getByLabel("Research question").fill("Mock research question");
  await page.getByRole("button", { name: "Run research" }).click();
  await expect(page.getByText("Mocked research result")).toBeVisible();

  await page.goto("/stock-analysis");
  await page.getByLabel("Companies or ticker symbols").fill("Mock Company");
  await page.getByRole("button", { name: "Run stock analysis" }).click();
  await expect(page.getByText("Mocked stock result")).toBeVisible();

  await page.goto("/evaluation");
  await page.getByLabel("User question").fill("Mock evaluation question");
  await page.getByLabel("Generated response").fill("Mock generated response");
  await page.getByRole("button", { name: "Evaluate response" }).click();
  await expect(page.getByText("Mocked evaluation result")).toBeVisible();

  expect(submittedPaths).toEqual([
    "/api/research",
    "/api/stock/analyze",
    "/api/evaluate",
  ]);
});
