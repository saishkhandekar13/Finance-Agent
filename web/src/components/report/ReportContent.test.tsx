// @vitest-environment jsdom

import { cleanup, render, screen } from "@testing-library/react";
import { within } from "@testing-library/dom";
import { afterEach, describe, expect, it } from "vitest";
import { normalizeReport, ReportContent } from "./ReportContent";

afterEach(cleanup);

const cleanTable = `| Metric | Company 1 | Company 2 |
| --- | --- | --- |
| **Latest price** | $492.85 USD | $358.54 USD |`;

const prefixedRowsTable = `| Metric | Company 1 | Company 2 |
| --- | --- | --- | | **Latest price** | $492.85 USD | $358.54 USD |
| --- | --- | --- | | **Valuation & Profitability** | 31.2x | 28.7x |`;

const tableWithoutSeparator = `| Metric | Company 1 | Company 2 |
| Latest price | $492.85 USD | $358.54 USD |`;

const twoTables = `## Pricing

| Metric | Company 1 |
| --- | --- |
| Latest price | $492.85 USD |

## Valuation

| Metric | Company 1 |
| --- | --- |
| P/E ratio | 31.2x |`;

describe("ReportContent", () => {
  it("leaves a clean table unchanged", () => {
    expect(normalizeReport(cleanTable)).toBe(cleanTable);
  });

  it("repairs repeated row prefixes into one table and preserves bold cell text", () => {
    const { container } = render(<ReportContent content={prefixedRowsTable} />);
    const table = screen.getByRole("table");

    expect(within(table).getAllByRole("columnheader")).toHaveLength(3);
    expect(table.querySelectorAll("tbody tr")).toHaveLength(2);
    expect(screen.getByText("Latest price", { selector: "strong" })).toBeTruthy();
    expect(container.textContent).not.toContain("| ---");
    expect(normalizeReport(normalizeReport(prefixedRowsTable))).toBe(
      normalizeReport(prefixedRowsTable),
    );
  });

  it("inserts one separator when the source table has none", () => {
    const normalized = normalizeReport(tableWithoutSeparator);
    const { container } = render(<ReportContent content={normalized} />);

    expect(normalized.split("\n").filter((line) => /^\| ---/.test(line))).toHaveLength(1);
    const table = screen.getByRole("table");
    expect(within(table).getAllByRole("columnheader")).toHaveLength(3);
    expect(table.querySelectorAll("tbody tr")).toHaveLength(1);
    expect(container.textContent).not.toContain("| ---");
  });

  it("renders two tables separated by headings", () => {
    render(<ReportContent content={twoTables} />);
    expect(screen.getAllByRole("table")).toHaveLength(2);
    for (const table of screen.getAllByRole("table")) {
      expect(within(table).getAllByRole("columnheader")).toHaveLength(2);
      expect(table.querySelectorAll("tbody tr")).toHaveLength(1);
    }
  });

  it("keeps neighboring paragraphs, lists, and links intact", () => {
    const content = `Context paragraph remains unchanged.

- First point
- Second point

${cleanTable}

Closing paragraph with a [source link](https://example.com/report).`;
    const { container } = render(<ReportContent content={content} />);

    expect(screen.getByText("Context paragraph remains unchanged.")).toBeTruthy();
    expect(screen.getByText("First point")).toBeTruthy();
    expect(screen.getByText("Second point")).toBeTruthy();
    expect(screen.getByText(/Closing paragraph with a/)).toBeTruthy();
    expect(screen.getByRole("link", { name: "source link" }).getAttribute("target")).toBe("_blank");
    expect(container.textContent).not.toContain("| ---");
  });
});
