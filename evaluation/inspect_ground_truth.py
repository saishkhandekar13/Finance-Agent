import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.rag_agent import DocumentQA, VectorStore
from evaluation.rag_benchmark import BENCHMARK_QUESTIONS


def inspect_question(qa, vector_store, item):
    print("\n" + "=" * 100)
    print(f"Question ID: {item['id']}")
    print(f"Document: {item['document']}")
    print(f"Question: {item['question']}")
    print("=" * 100)

    results = vector_store.hybrid_search(
        search_queries=[item["question"]],
        phrase_queries=[],
        embedder=qa.embedder,
        source=item["source"],
        k=10,
        candidate_limit=20
    )

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['id']}")
        print(f"Page: {result['metadata'].get('page')}")
        print(f"RRF Score: {result['rrf_score']:.6f}")
        print("-" * 80)
        print(result["content"][:1000])


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    qa = DocumentQA()
    vector_store = VectorStore(table_name="documents")

    for item in BENCHMARK_QUESTIONS:
        inspect_question(qa, vector_store, item)


if __name__ == "__main__":
    main()
