
import json
import re
import csv
import math
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.rag_agent import VectorStore, EmbeddingModel


# --------------------------------------------------
# Configuration
# --------------------------------------------------

EVALUATION_DIR = PROJECT_ROOT / "evaluation"

GROUND_TRUTH_PATH = EVALUATION_DIR / "ground_truth.json"
CANDIDATES_PATH = EVALUATION_DIR / "ground_truth_candidates.txt"

OUTPUT_JSON = EVALUATION_DIR / "ablation_vector2_results.json"
OUTPUT_CSV = EVALUATION_DIR / "ablation_vector2_results.csv"

K_VALUES = [5, 10, 20]
TOP_K = 20
CANDIDATE_LIMIT = 20
RRF_CONSTANT = 60

SOURCE_BY_DOCUMENT = {
    "Apple": (
        "https://www.apple.com/environment/pdf/"
        "Apple_Environmental_Progress_Report_2024.pdf"
    ),
    "Tesla": str(
        PROJECT_ROOT / "data" / "documents" /
        "2023-tesla-impact-report.pdf"
    ),
    "Microsoft": str(
        PROJECT_ROOT / "data" / "documents" /
        "microsoft-annual-report-2024.pdf"
    ),
}


# --------------------------------------------------
# Load questions
# --------------------------------------------------

def load_questions():

    text = CANDIDATES_PATH.read_text(encoding="utf-8")

    pattern = re.compile(
        r"Question ID:\s*(.+?)\s*\n"
        r"Document:\s*(.+?)\s*\n"
        r"Question:\s*(.+?)\s*\n",
        re.MULTILINE
    )

    questions = {}

    for match in pattern.finditer(text):

        question_id = match.group(1).strip()

        questions[question_id] = {
            "document": match.group(2).strip(),
            "question": match.group(3).strip()
        }

    return questions


# --------------------------------------------------
# Individual retrieval methods
# --------------------------------------------------

def vector_only(
    store,
    embedder,
    question,
    source
):

    embedding = embedder.get_embedding(question)

    with store._get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id
                FROM documents
                WHERE metadata->>'source' = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (source, embedding, TOP_K)
            )

            return [row[0] for row in cur.fetchall()]


def keyword_only(
    store,
    embedder,
    question,
    source
):

    keyword_query = " OR ".join(
        word
        for word in question.split()
        if word.isalnum()
    )

    if not keyword_query:
        return []

    with store._get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id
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
                (
                    source,
                    keyword_query,
                    keyword_query,
                    TOP_K
                )
            )

            return [row[0] for row in cur.fetchall()]



def keyword_and(
    store,
    embedder,
    question,
    source
):
    """Keyword retrieval requiring all meaningful query terms."""

    with store._get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id
                FROM documents
                WHERE metadata->>'source' = %s
                  AND to_tsvector('english', content)
                      @@ plainto_tsquery('english', %s)
                ORDER BY ts_rank(
                    to_tsvector('english', content),
                    plainto_tsquery('english', %s)
                ) DESC
                LIMIT %s
                """,
                (source, question, question, TOP_K)
            )

            return [row[0] for row in cur.fetchall()]


def keyword_natural(
    store,
    embedder,
    question,
    source
):
    """Keyword retrieval using the original natural-language question."""

    with store._get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT id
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
                (source, question, question, TOP_K)
            )

            return [row[0] for row in cur.fetchall()]


def hybrid_rrf(
    store,
    embedder,
    question,
    source
):

    results = store.hybrid_search(
        search_queries=[question],
        phrase_queries=[],
        embedder=embedder,
        source=source,
        k=TOP_K,
        candidate_limit=CANDIDATE_LIMIT,
        rrf_constant=RRF_CONSTANT,
        vector_weight=2.0,
        keyword_weight=1.0
    )

    return [doc["id"] for doc in results]


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def recall_at_k(retrieved, relevant, k):

    relevant = set(relevant)

    if not relevant:
        return 0.0

    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):

    relevant = set(relevant)

    if not retrieved:
        return 0.0

    return sum(
        1 for chunk_id in retrieved[:k]
        if chunk_id in relevant
    ) / k


def reciprocal_rank(retrieved, relevant):

    relevant = set(relevant)

    for rank, chunk_id in enumerate(retrieved, 1):

        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(retrieved, relevant, k):

    relevant = set(relevant)

    dcg = sum(
        (1.0 if chunk_id in relevant else 0.0)
        / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], 1)
    )

    ideal_hits = min(len(relevant), k)

    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / ideal_dcg


def evaluate(retrieved, relevant):

    metrics = {}

    for k in K_VALUES:

        metrics[f"recall@{k}"] = recall_at_k(
            retrieved, relevant, k
        )

        metrics[f"precision@{k}"] = precision_at_k(
            retrieved, relevant, k
        )

        metrics[f"ndcg@{k}"] = ndcg_at_k(
            retrieved, relevant, k
        )

    metrics["mrr"] = reciprocal_rank(
        retrieved, relevant
    )

    return metrics


# --------------------------------------------------
# Main benchmark
# --------------------------------------------------

def main():

    print("\nLoading ground truth and questions...")

    with open(
        GROUND_TRUTH_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        ground_truth = json.load(file)

    questions = load_questions()

    if set(ground_truth) != set(questions):
        raise ValueError("Question and ground-truth IDs do not match.")

    print(f"Questions loaded: {len(questions)}")

    print("\nInitializing embedding model...")
    embedder = EmbeddingModel()

    print("\nInitializing vector store...")
    store = VectorStore(table_name="documents")

    retrieval_methods = {
        "vector_only": vector_only,
        "keyword_or": keyword_only,
        "keyword_and": keyword_and,
        "keyword_natural": keyword_natural,
        "hybrid_rrf": hybrid_rrf
    }

    all_results = []
    aggregate = {
        method: defaultdict(list)
        for method in retrieval_methods
    }

    print("\nStarting retrieval ablation...\n")

    for index, (question_id, data) in enumerate(
        questions.items(), 1
    ):

        question = data["question"]
        document = data["document"]

        source = SOURCE_BY_DOCUMENT[document]

        relevant_ids = ground_truth[
            question_id
        ]["relevant_chunk_ids"]

        print(
            f"[{index}/{len(questions)}] "
            f"{question_id} | {document}"
        )

        question_result = {
            "question_id": question_id,
            "document": document,
            "question": question,
            "relevant_count": len(relevant_ids),
            "methods": {}
        }

        for method_name, method in retrieval_methods.items():

            retrieved = method(
                store,
                embedder,
                question,
                source
            )

            metrics = evaluate(
                retrieved,
                relevant_ids
            )

            question_result["methods"][method_name] = {
                "retrieved_chunk_ids": retrieved,
                "metrics": metrics
            }

            for metric, value in metrics.items():
                aggregate[method_name][metric].append(value)

            print(
                f"  {method_name:<15} "
                f"R@5={metrics['recall@5']:.3f} "
                f"R@10={metrics['recall@10']:.3f} "
                f"MRR={metrics['mrr']:.3f}"
            )

        all_results.append(question_result)
        print()

    # --------------------------------------------------
    # Aggregate results
    # --------------------------------------------------

    summary = {}

    for method_name, metrics in aggregate.items():

        summary[method_name] = {
            metric: sum(values) / len(values)
            for metric, values in metrics.items()
        }

    output = {
        "configuration": {
            "question_count": len(questions),
            "top_k": TOP_K,
            "candidate_limit": CANDIDATE_LIMIT,
            "rrf_constant": RRF_CONSTANT,
            "phrase_queries": [],
            "methods": [
                "vector_only",
                "keyword_only",
                "hybrid_rrf"
            ]
        },
        "aggregate_metrics": summary,
        "question_results": all_results
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # CSV summary
    # --------------------------------------------------

    fieldnames = [
        "question_id",
        "document",
        "method",
        "recall@5",
        "recall@10",
        "recall@20",
        "precision@5",
        "precision@10",
        "precision@20",
        "ndcg@5",
        "ndcg@10",
        "ndcg@20",
        "mrr"
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in all_results:

            for method, details in result["methods"].items():

                row = {
                    "question_id": result["question_id"],
                    "document": result["document"],
                    "method": method
                }

                row.update(details["metrics"])
                writer.writerow(row)

    # --------------------------------------------------
    # Final comparison
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("RETRIEVAL ABLATION SUMMARY")
    print("=" * 75)

    metric_names = [
        "recall@5",
        "recall@10",
        "recall@20",
        "precision@5",
        "ndcg@10",
        "mrr"
    ]

    print(f"\n{'Method':<18}", end="")

    for metric in metric_names:
        print(f"{metric:>12}", end="")

    print()

    print("-" * 90)

    for method, metrics in summary.items():

        print(f"{method:<18}", end="")

        for metric in metric_names:
            print(f"{metrics[metric]:>12.4f}", end="")

        print()

    print("\nAblation completed successfully.")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"CSV:  {OUTPUT_CSV}")


if __name__ == "__main__":
    main()


