"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, Copy, Download, Printer } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

export interface ReportSource {
  title: string;
  url: string;
  domain: string;
  type?: string | null;
}

interface ReportContentProps {
  content: string;
  title?: string;
  subject?: string;
  retrievalDate?: string | null;
  sources?: ReportSource[];
  disclaimer?: string | null;
  isLoading?: boolean;
  error?: string | null;
}

function slugifyHeading(value: string) {
  return value
    .toLowerCase()
    .trim()
    .replace(/[^\w\s-]/g, "")
    .replace(/\s+/g, "-");
}

function headingText(children: ReactNode): string {
  if (typeof children === "string") return children;
  if (typeof children === "number") return String(children);
  if (Array.isArray(children)) return children.map(headingText).join("");
  if (children && typeof children === "object" && "props" in children) {
    return headingText((children as { props: { children?: ReactNode } }).props.children);
  }
  return "";
}

function tableCells(row: string) {
  return row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

function isSeparatorRow(row: string) {
  const cells = tableCells(row);
  return cells.length > 0 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function splitJoinedRows(line: string) {
  const fragments = line.trim().split(/\|\s*\|/);
  if (fragments.length === 1) return [line.trim()];
  return fragments
    .map((fragment, index) => {
      let row = `${index > 0 ? "|" : ""}${fragment}`.trim();
      if (!row.startsWith("|")) row = `|${row}`;
      if (!row.endsWith("|")) row = `${row}|`;
      return row;
    })
    .filter((row) => tableCells(row).some((cell) => cell.length > 0));
}

function formatTableRow(cells: string[]) {
  return `| ${cells.join(" | ")} |`;
}

function normalizeTableBlock(sourceLines: string[]) {
  const rows = sourceLines.flatMap(splitJoinedRows);
  const nonSeparators = rows.filter(
    (row) => !isSeparatorRow(row) && tableCells(row).some((cell) => cell.length > 0),
  );
  const header = nonSeparators[0];
  if (!header) return sourceLines;

  const columnCount = tableCells(header).length;
  const existingSeparator =
    rows[1] && isSeparatorRow(rows[1]) && tableCells(rows[1]).length === columnCount
      ? rows[1]
      : null;
  const normalizedRows = [
    formatTableRow(tableCells(header)),
    existingSeparator ?? formatTableRow(Array.from({ length: columnCount }, () => "---")),
    ...nonSeparators.slice(1).map((row) => {
      const cells = tableCells(row).slice(0, columnCount);
      while (cells.length < columnCount) cells.push("");
      return formatTableRow(cells);
    }),
  ];

  return normalizedRows;
}

export function normalizeReport(markdown: string) {
  const sourceLines = markdown.replace(/\r\n?/g, "\n").trim().split("\n");
  const normalizedLines: string[] = [];
  let inCodeFence = false;

  for (let index = 0; index < sourceLines.length;) {
    const rawLine = sourceLines[index];
    if (/^\s*(?:```|~~~)/.test(rawLine)) {
      inCodeFence = !inCodeFence;
      normalizedLines.push(rawLine);
      index += 1;
      continue;
    }

    if (inCodeFence) {
      normalizedLines.push(rawLine);
      index += 1;
      continue;
    }

    const line = rawLine.replace(/^\s*[•]\s+/, "- ");
    if (line.trim().startsWith("|")) {
      const tableLines: string[] = [];
      while (index < sourceLines.length && sourceLines[index].trim().startsWith("|")) {
        tableLines.push(sourceLines[index]);
        index += 1;
      }

      const splitRows = tableLines.flatMap(splitJoinedRows);
      if (tableLines.length >= 2 || splitRows.length >= 2) {
        if (normalizedLines.at(-1)?.trim()) normalizedLines.push("");
        normalizedLines.push(...normalizeTableBlock(tableLines), "");
      } else {
        normalizedLines.push(...tableLines);
      }
      continue;
    }

    normalizedLines.push(line);
    index += 1;
  }

  const collapsed: string[] = [];
  for (const line of normalizedLines) {
    if (line.trim() === "" && collapsed.at(-1)?.trim() === "") continue;
    collapsed.push(line);
  }
  return collapsed.join("\n").trim();
}

function hashContent(content: string) {
  let hash = 2166136261;
  for (let i = 0; i < content.length; i += 1) {
    hash ^= content.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(36);
}

function numericCell(value: string) {
  return /^\s*[+\-−(]?[$€£]?[\d][\d,\s]*(?:\.\d+)?(?:\s*[KMBkmb])?[%)]?\s*$/.test(value);
}

function signedTone(value: string) {
  if (/^\s*\(|\s*\)\s*$/.test(value) || /^\s*[-−]/.test(value)) return "loss";
  if (/^\s*\+/.test(value)) return "gain";
  return "";
}

export function ReportContent({
  content,
  title,
  subject,
  retrievalDate,
  sources = [],
  disclaimer,
  isLoading = false,
  error,
}: ReportContentProps) {
  const [copied, setCopied] = useState(false);
  const loggedStockContent = useRef<string | null>(null);
  const normalized = useMemo(() => normalizeReport(content ?? ""), [content]);
  const contentKey = useMemo(() => hashContent(normalized), [normalized]);
  useEffect(() => {
    if (
      process.env.NODE_ENV !== "development" ||
      title !== "Stock Analysis" ||
      !content ||
      loggedStockContent.current === contentKey
    ) {
      return;
    }
    loggedStockContent.current = contentKey;
    console.debug("[ReportContent] Stock Analysis raw model text:", content);
    console.debug("[ReportContent] Stock Analysis normalized text:", normalized);
  }, [content, contentKey, normalized, title]);
  const h2Headings = useMemo(
    () =>
      normalized
        .split("\n")
        .map((line) => line.match(/^##\s+(.+)$/)?.[1]?.trim())
        .filter((heading): heading is string => Boolean(heading)),
    [normalized],
  );

  const downloadMarkdown = () => {
    const blob = new Blob([normalized], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${(title ?? "financial-report").replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").toLowerCase() || "financial-report"}.md`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const copyReport = async () => {
    if (!normalized) return;
    await navigator.clipboard.writeText(normalized);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  if (isLoading) {
    return (
      <div className="report-skeleton" aria-label="Loading report">
        <div className="report-skeleton-title" />
        <div className="report-skeleton-line long" />
        <div className="report-skeleton-line" />
        <div className="report-skeleton-table" />
      </div>
    );
  }

  if (error) {
    return <div className="inline-notice error-notice" role="alert">The report could not be displayed.</div>;
  }

  if (!normalized) {
    return <p className="empty-state">No report has been returned yet.</p>;
  }

  return (
    <article className="report-document" data-content-key={contentKey}>
      {(title || subject || retrievalDate) ? (
        <header className="report-header">
          {title ? <h1>{title}</h1> : null}
          <dl>
            {subject ? (
              <>
                <dt>Subject</dt>
                <dd>{subject}</dd>
              </>
            ) : null}
            {retrievalDate ? (
              <>
                <dt>Prepared</dt>
                <dd><time dateTime={retrievalDate}>{retrievalDate}</time></dd>
              </>
            ) : null}
          </dl>
        </header>
      ) : null}

      <div className="report-actions" aria-label="Report actions">
        <button type="button" className="button-outline report-action" onClick={copyReport}>
          {copied ? <Check size={15} /> : <Copy size={15} />}
          {copied ? "Copied" : "Copy report"}
        </button>
        <button type="button" className="button-outline report-action" onClick={downloadMarkdown}>
          <Download size={15} /> Download Markdown
        </button>
        <button type="button" className="button-outline report-action" onClick={() => window.print()}>
          <Printer size={15} /> Print / Save PDF
        </button>
      </div>

      {h2Headings.length >= 3 ? (
        <nav className="report-contents" aria-label="Contents">
          <h2>Contents</h2>
          <ol>
            {h2Headings.map((heading) => (
              <li key={heading}>
                <a href={`#${slugifyHeading(heading)}`}>{heading}</a>
              </li>
            ))}
          </ol>
        </nav>
      ) : null}

      <div className="report">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            h2: ({ children }) => {
              const text = headingText(children);
              return <h2 id={slugifyHeading(text)}>{children}</h2>;
            },
            h1: ({ children }) => <h1>{children}</h1>,
            h3: ({ children }) => <h3>{children}</h3>,
            h4: ({ children }) => <h4>{children}</h4>,
            a: ({ href, children }) => (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {typeof children === "string" && /^\[\d+\]$/.test(children)
                  ? <sup>{children}</sup>
                  : children}
              </a>
            ),
            table: ({ children }) => (
              <div className="report-table-wrap" role="region" aria-label="Financial table" tabIndex={0}>
                <table>{children}</table>
              </div>
            ),
            th: ({ children }) => {
              const text = headingText(children);
              const likelyNumeric = /price|change|value|amount|return|margin|ratio|revenue|cost|income|profit|sales|volume|market cap|eps|score/i.test(text);
              return <th className={likelyNumeric ? "numeric" : undefined}>{children}</th>;
            },
            td: ({ children }) => {
              const text = headingText(children);
              const isNumeric = numericCell(text);
              const tone = isNumeric ? signedTone(text) : "";
              return <td className={`${isNumeric ? "numeric" : ""} ${tone}`.trim()}>{children}</td>;
            },
          }}
        >
          {normalized}
        </ReactMarkdown>
      </div>

      {sources.length ? (
        <section className="report-sources" aria-labelledby="report-sources-heading">
          <h2 id="report-sources-heading">Sources</h2>
          <ol>
            {sources.map((source, index) => (
              <li key={`${source.url}-${index}`}>
                <a href={source.url} target="_blank" rel="noopener noreferrer">{source.title}</a>
                <span>{source.domain}{source.type ? ` · ${source.type}` : ""}</span>
              </li>
            ))}
          </ol>
        </section>
      ) : null}

      {disclaimer ? (
        <aside className="report-disclaimer">
          <h2>Disclaimer</h2>
          <p>{disclaimer}</p>
        </aside>
      ) : null}
    </article>
  );
}
