import type { ReactNode } from "react";
import { SiteShell, type PageName } from "@/components/site-shell";

export function Workspace({
  page,
  children,
}: {
  page: PageName;
  children: ReactNode;
}) {
  return <SiteShell page={page}>{children}</SiteShell>;
}
