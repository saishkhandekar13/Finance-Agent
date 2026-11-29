import { EvaluationPage } from "@/components/pages/evaluation";
import { Workspace } from "@/components/workspace";

export default function EvaluationRoute() {
  return (
    <Workspace page="Evaluation">
      <EvaluationPage />
    </Workspace>
  );
}
