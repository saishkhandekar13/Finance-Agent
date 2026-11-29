import type { ReactNode } from "react";

export function JobProgress({
  isRunning,
  progress,
  error,
}: {
  isRunning: boolean;
  progress: string;
  error?: string | null;
}) {
  if (error) {
    return <div className="inline-notice error-notice" role="alert">{error}</div>;
  }
  if (!isRunning) return null;
  return (
    <div className="job-progress" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span>{progress || "Working on your request"}</span>
    </div>
  );
}

export function SectionHeading({
  label,
  title,
  action,
}: {
  label?: string;
  title: string;
  action?: ReactNode;
}) {
  return (
    <div className="section-heading">
      <div>
        {label ? <div className="section-label">{label}</div> : null}
        <h2>{title}</h2>
      </div>
      {action}
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <div className="empty-state">{children}</div>;
}
