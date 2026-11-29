"use client";

import { Menu, X } from "lucide-react";
import { useEffect, useState } from "react";
import Link from "next/link";
import { api } from "@/lib/api";

export const pages = [
  "Overview",
  "Research",
  "RAG Documents",
  "Stock Analysis",
  "Evaluation",
] as const;

export type PageName = (typeof pages)[number];

export const pageRoutes: Record<PageName, string> = {
  Overview: "/",
  Research: "/research",
  "RAG Documents": "/rag-documents",
  "Stock Analysis": "/stock-analysis",
  Evaluation: "/evaluation",
};

export function SiteShell({
  page,
  children,
}: {
  page: PageName;
  children: React.ReactNode;
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiConnected, setApiConnected] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    const checkConnection = async () => {
      try {
        await api.health();
        if (active) setApiConnected(true);
      } catch {
        if (active) setApiConnected(false);
      }
    };
    void checkConnection();
    const interval = setInterval(() => void checkConnection(), 30_000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const navigation = pages.map((item) => (
    <Link
      className={`nav-link${page === item ? " active" : ""}`}
      key={item}
      href={pageRoutes[item]}
      onClick={() => {
        setMenuOpen(false);
      }}
      aria-current={page === item ? "page" : undefined}
    >
      {item}
    </Link>
  ));

  return (
    <div className="shell">
      <header className="topbar">
        <Link className="brand" href={pageRoutes.Overview}>
          Finance Agent
        </Link>
        {apiConnected !== null ? (
          <span
            role="status"
            aria-label={apiConnected ? "API connected" : "API unavailable"}
            title={apiConnected ? "API connected" : "API unavailable"}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              color: "var(--secondary-text)",
              fontSize: 12,
              whiteSpace: "nowrap",
            }}
          >
            <span
              aria-hidden="true"
              style={{
                width: 7,
                height: 7,
                borderRadius: "50%",
                background: apiConnected ? "var(--olive)" : "var(--loss)",
              }}
            />
            {apiConnected ? "API online" : "API offline"}
          </span>
        ) : null}
        <nav className="nav-links" aria-label="Main navigation">
          {navigation}
        </nav>
        <button
          className="mobile-menu-button"
          type="button"
          aria-label={menuOpen ? "Close navigation" : "Open navigation"}
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen((open) => !open)}
        >
          {menuOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </header>
      <nav className="mobile-nav" data-open={menuOpen} aria-label="Mobile navigation">
        {navigation}
      </nav>
      <main className="main-content" key={page}>
        {children}
      </main>
    </div>
  );
}
