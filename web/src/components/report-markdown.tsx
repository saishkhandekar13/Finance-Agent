import { ReportContent } from "@/components/report/ReportContent";

export function ReportMarkdown({ report }: { report: string }) {
  return <ReportContent content={report} />;
}
