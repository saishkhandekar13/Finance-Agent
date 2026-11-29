import { OverviewPage } from "@/components/pages/overview";
import { Workspace } from "@/components/workspace";

export default function Home() {
  return (
    <Workspace page="Overview">
      <OverviewPage />
    </Workspace>
  );
}
