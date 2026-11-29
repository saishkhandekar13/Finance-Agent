
from agents.rag_agent import DocumentQA, VectorStore

qa = DocumentQA()
qa.vector_store = VectorStore(table_name="documents")

source = "https://www.apple.com/environment/pdf/Apple_Environmental_Progress_Report_2024.pdf"

results = qa.vector_store.hybrid_search(
    search_queries=[
        "What are the key highlights of Apple's Environmental Progress Report?"
    ],
    phrase_queries=[
        "report highlights"
    ],
    embedder=qa.embedder,
    source=source,
    k=20,
    candidate_limit=10
)

for result in results:
    if result["metadata"]["page"] in [2, 4]:
        print("\nPage:", result["metadata"]["page"])
        print("ID:", result["id"])
        print("Vector rank:", result["vector_rank"])
        print("Keyword rank:", result["keyword_rank"])
        print("Phrase rank:", result["phrase_rank"])
        print("RRF score:", result["rrf_score"])
        print("Content:", result["content"][:250])
        print("Vector score:", result["vector_score"])
        print("Keyword score:", result["keyword_score"])
        print("Phrase score:", result["phrase_score"])
