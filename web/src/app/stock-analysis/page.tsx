import { StockPage } from "@/components/pages/stock";
import { Workspace } from "@/components/workspace";

export default function StockAnalysisRoute() {
  return (
    <Workspace page="Stock Analysis">
      <StockPage />
    </Workspace>
  );
}
