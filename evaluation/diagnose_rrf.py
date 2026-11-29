import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.rag_agent import VectorStore, EmbeddingModel
from rag_ablation import load_questions, SOURCE_BY_DOCUMENT, TOP_K, RRF_CONSTANT

QUESTION_ID = "MICROSOFT_05"

ground_truth = __import__("json").loads(
    (PROJECT_ROOT / "evaluation" / "ground_truth.json").read_text(
        encoding="utf-8"
    )
)

question_data = load_questions()[QUESTION_ID]
question = question_data["question"]
source = SOURCE_BY_DOCUMENT[question_data["document"]]
relevant_ids = set(ground_truth[QUESTION_ID]["relevant_chunk_ids"])

print(f"\nQuestion: {question}")
print(f"Relevant IDs: {sorted(relevant_ids)}")

embedder = EmbeddingModel()
store = VectorStore(table_name="documents")

embedding = embedder.get_embedding(question)

keyword_query = " OR ".join(
    word for word in question.split() if word.isalnum()
)

with store._get_connection() as conn:
    with conn.cursor() as cur:

        cur.execute(
            """
            SELECT id, content, metadata
            FROM documents
            WHERE metadata->>'source' = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (source, embedding, TOP_K)
        )
        vector_rows = cur.fetchall()

        cur.execute(
            """
            SELECT id, content, metadata
            FROM documents
            WHERE metadata->>'source' = %s
              AND to_tsvector('english', content)
                  @@ websearch_to_tsquery('english', %s)
            ORDER BY ts_rank(
                to_tsvector('english', content),
                websearch_to_tsquery('english', %s)
            ) DESC
            LIMIT %s
            """,
            (source, keyword_query, keyword_query, TOP_K)
        )
        keyword_rows = cur.fetchall()

vector_ranks = {
    row[0]: rank
    for rank, row in enumerate(vector_rows, 1)
}

keyword_ranks = {
    row[0]: rank
    for rank, row in enumerate(keyword_rows, 1)
}

all_rows = {
    row[0]: row
    for row in vector_rows + keyword_rows
}

results = []

for chunk_id, row in all_rows.items():
    vr = vector_ranks.get(chunk_id)
    kr = keyword_ranks.get(chunk_id)

    vector_score = 1 / (RRF_CONSTANT + vr) if vr else 0
    keyword_score = 1 / (RRF_CONSTANT + kr) if kr else 0

    results.append({
        "id": chunk_id,
        "vector_rank": vr,
        "keyword_rank": kr,
        "vector_score": vector_score,
        "keyword_score": keyword_score,
        "rrf_score": vector_score + keyword_score,
        "relevant": chunk_id in relevant_ids,
        "content": row[1]
    })

results.sort(key=lambda item: item["rrf_score"], reverse=True)

print("\n" + "=" * 110)
print("RRF DIAGNOSTIC")
print("=" * 110)

print(
    f"{'ID':<7} {'V-Rank':<8} {'K-Rank':<8} "
    f"{'V-Score':<12} {'K-Score':<12} "
    f"{'RRF Score':<12} {'Relevant'}"
)

for final_rank, item in enumerate(results, 1):
    print(
        f"{item['id']:<7} "
        f"{str(item['vector_rank'] or '-'): <8} "
        f"{str(item['keyword_rank'] or '-'): <8} "
        f"{item['vector_score']:<12.6f} "
        f"{item['keyword_score']:<12.6f} "
        f"{item['rrf_score']:<12.6f} "
        f"{'YES' if item['relevant'] else 'NO'}"
    )

print("\nRelevant chunks and their final positions:")
for rank, item in enumerate(results, 1):
    if item["relevant"]:
        print(
            f"\nFinal rank {rank} | ID {item['id']} | "
            f"Vector rank: {item['vector_rank']} | "
            f"Keyword rank: {item['keyword_rank']}"
        )
        print(item["content"][:250].replace("\n", " "))

print("\nRelevant chunks absent from both retrieval lists:")
found_ids = set(all_rows)
print(sorted(relevant_ids - found_ids))
