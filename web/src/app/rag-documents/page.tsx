import { RAGPage } from "@/components/pages/rag";
import { Workspace } from "@/components/workspace";

export default function RAGDocumentsRoute() {
  return (
    <Workspace page="RAG Documents">
      <RAGPage />
    </Workspace>
  );
}
