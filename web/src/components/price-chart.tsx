"use client";

import dynamic from "next/dynamic";
import type { CompanySummary } from "@/lib/types";

const Plot = dynamic(() => import("react-plotly.js"), { ssr: false });

export function PriceChart({ companies }: { companies: CompanySummary[] }) {
  const available = companies.filter((company) => company.history.length > 0);
  if (!available.length) return null;
  return (
    <div className="surface-panel" aria-label="Historical share prices">
      <Plot
        data={available.map((company) => ({
          type: "scatter" as const,
          mode: "lines" as const,
          name: company.ticker,
          x: company.history.map((point) => point.date),
          y: company.history.map((point) => point.close),
          line: { width: 2 },
          hovertemplate: "%{x|%b %d, %Y}<br>%{y:,.2f}<extra>%{fullData.name}</extra>",
        }))}
        layout={{
          title: { text: "Recent closing prices", font: { family: "Source Serif 4", size: 22 } },
          autosize: true,
          height: 340,
          margin: { t: 52, r: 24, b: 48, l: 64 },
          paper_bgcolor: "#FFFFFF",
          plot_bgcolor: "#FFFFFF",
          font: { family: "Inter, Arial, sans-serif", color: "#252A24", size: 12 },
          colorway: ["#556B2F", "#263A2B", "#C5A253", "#5B7185", "#7A5C69"],
          hovermode: "x unified",
          xaxis: { gridcolor: "#E7E9E1", tickfont: { size: 12 } },
          yaxis: { gridcolor: "#E7E9E1", tickfont: { size: 12 }, tickformat: ",.2f" },
          legend: { orientation: "h", y: -0.22 },
        }}
        config={{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] }}
        useResizeHandler
        style={{ width: "100%" }}
      />
    </div>
  );
}
