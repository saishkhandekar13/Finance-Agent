"use client";

import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, APIError } from "@/lib/api";
import type { Job, JobAccepted } from "@/lib/types";

export function useAgentJob<T>() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [progress, setProgress] = useState("Waiting to start");
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const submitting = useRef(false);
  const queryClient = useQueryClient();
  const jobQuery = useQuery<Job<T>>({
    queryKey: ["job", jobId],
    queryFn: () => api.job<T>(jobId as string),
    enabled: Boolean(jobId),
    refetchInterval: (query) =>
      query.state.data?.status === "queued" ||
      query.state.data?.status === "running"
        ? 1200
        : false,
  });

  useEffect(() => {
    if (!jobId) return;
    const stream = new EventSource(api.sourceEventURL(jobId));
    const onProgress = (event: Event) => {
      try {
        const detail = JSON.parse((event as MessageEvent<string>).data) as {
          progress?: string;
        };
        if (detail.progress) setProgress(detail.progress);
      } catch {
        setProgress("Working");
      }
    };
    const onDone = () => {
      void queryClient.invalidateQueries({ queryKey: ["job", jobId] });
      stream.close();
    };
    stream.addEventListener("progress", onProgress);
    stream.addEventListener("status", onProgress);
    stream.addEventListener("completed", onDone);
    stream.addEventListener("failed", onDone);
    return () => stream.close();
  }, [jobId, queryClient]);

  const start = async (operation: () => Promise<JobAccepted>) => {
    if (submitting.current) return;
    submitting.current = true;
    setIsSubmitting(true);
    setSubmitError(null);
    setProgress("Waiting to start");
    try {
      const accepted = await operation();
      setJobId(accepted.job_id);
      return accepted.job_id;
    } catch (error) {
      setSubmitError(
        error instanceof APIError
          ? error.message
          : "The request could not be submitted. Please try again.",
      );
      return undefined;
    } finally {
      submitting.current = false;
      setIsSubmitting(false);
    }
  };

  const status = jobQuery.data?.status;
  return {
    jobId,
    job: jobQuery.data,
    result: jobQuery.data?.result ?? null,
    progress: jobQuery.data?.progress ?? progress,
    error:
      submitError ??
      jobQuery.data?.error ??
      (jobQuery.error instanceof APIError ? jobQuery.error.message : null),
    isSubmitting,
    isRunning: isSubmitting || status === "queued" || status === "running",
    start,
    clear: () => {
      setJobId(null);
      setSubmitError(null);
      setProgress("Waiting to start");
    },
  };
}
