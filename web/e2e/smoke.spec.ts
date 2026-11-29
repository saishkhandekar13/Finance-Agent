import { readFileSync } from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

const benchmark = JSON.parse(
  readFileSync(path.join(process.cwd(), "..", "evaluation", "benchmark_results.json"), "utf8"),
) as {
  benchmark_configuration: { question_count: number };
  aggregate_metrics: Record<string, number>;
};
const ablation = JSON.parse(
  readFileSync(path.join(process.cwd(), "..", "evaluation", "ablation_results.json"), "utf8"),
) as {
  aggregate_metrics: Record<string, Record<string, number>>;
};

const metricKeys = ["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"];
const metrics = Object.fromEntries(
  metricKeys.flatMap((key) => key in benchmark.aggregate_metrics
    ? [[key, benchmark.aggregate_metrics[key]]]
    : []),
);
const displayMetrics = Object.fromEntries(
  Object.entries(metrics).map(([key, value]) => [
    key,
    key.startsWith("recall@")
      ? `${(value * 100).toFixed(1)}%`
      : value.toFixed(3),
  ]),
);

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (error) => console.error("Browser page error:", error.message));
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/rag/evaluation-results")) {
      await route.fulfill({
        json: {
          benchmark_question_count: benchmark.benchmark_configuration.question_count,
          metrics,
          display_metrics: displayMetrics,
          ablation: ablation.aggregate_metrics,
        },
      });
      return;
    }
    if (url.pathname.endsWith("/rag/documents") || url.pathname.endsWith("/runs")) {
      await route.fulfill({ json: [] });
      return;
    }
    await route.fulfill({ status: 404, json: { detail: "Not found" } });
  });
});

test("main navigation opens each workspace", async ({ page }) => {
  await page.goto("/");
  const navigation = page.getByRole("navigation", { name: "Main navigation" });
  for (const [label, heading] of [
    ["Research", "Research"],
    ["RAG Documents", "RAG Documents"],
    ["Stock Analysis", "Stock Analysis"],
    ["Evaluation", "Evaluation"],
  ]) {
    await navigation.getByRole("link", { name: label }).click();
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
});

test("mobile navigation opens and closes after route selection", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByRole("button", { name: "Open navigation" }).click();
  const navigation = page.getByRole("navigation", { name: "Mobile navigation" });
  await navigation.getByRole("link", { name: "Stock Analysis" }).click();
  await expect(page.getByRole("heading", { name: "Stock Analysis", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Open navigation" })).toBeVisible();
});

test("document input mode switches between upload and URL", async ({ page }) => {
  await page.goto("/");
  const navigation = page.getByRole("navigation", { name: "Main navigation" });
  await navigation.getByRole("link", { name: "RAG Documents" }).click();
  await expect(page.getByLabel("Choose PDF document")).toBeVisible();

  await page.getByRole("button", { name: "Paste URL" }).click();
  await expect(page.getByLabel("Paste PDF link")).toBeVisible();
  await expect(page.getByLabel("Choose PDF document")).toHaveCount(0);

  await page.getByRole("button", { name: "Upload PDF" }).click();
  await expect(page.getByLabel("Choose PDF document")).toBeVisible();
});

test("evaluation renders saved metrics with the correct formats", async ({ page }) => {
  await page.goto("/");
  const navigation = page.getByRole("navigation", { name: "Main navigation" });
  await navigation.getByRole("link", { name: "Evaluation" }).click();
  await expect(page.getByText("Retrieval quality (RAG)", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Saved benchmark" })).toBeVisible();
  for (const value of Object.values(displayMetrics)) {
    await expect(page.getByText(value, { exact: true }).first()).toBeVisible();
  }
});
