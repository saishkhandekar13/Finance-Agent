import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.rag_agent import VectorStore, EmbeddingModel, RAGWorkflow

EVALUATION_DIR = PROJECT_ROOT / "evaluation"
CANDIDATES_PATH = EVALUATION_DIR / "ground_truth_candidates.txt"
LABEL_PATHS = {
    "original": EVALUATION_DIR / "ground_truth.json",
    "pooled": EVALUATION_DIR / "ground_truth_pooled.json",  # strict (grade 2) version
}
REWRITE_CACHE = EVALUATION_DIR / "rewrite_cache.json"

K_VALUES = [5, 10, 20]
TOP_K = 20
CANDIDATE_LIMIT = 20
RRF_CONSTANT = 60
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 1.0

SOURCE_BY_DOCUMENT = {
    "Apple": (
        "https://www.apple.com/environment/pdf/"
        "Apple_Environmental_Progress_Report_2024.pdf"
    ),
    "Tesla": str(PROJECT_ROOT / "data" / "documents" / "2023-tesla-impact-report.pdf"),
    "Microsoft": str(PROJECT_ROOT / "data" / "documents" / "microsoft-annual-report-2024.pdf"),
}


# ---------------- data loading ----------------

def load_questions():
    text = CANDIDATES_PATH.read_text(encoding="utf-8")
    pattern = re.compile(
        r"Question ID:\s*(.+?)\s*\n"
        r"Document:\s*(.+?)\s*\n"
        r"Question:\s*(.+?)\s*\n",
        re.MULTILINE,
    )
    return {
        m.group(1).strip(): {"document": m.group(2).strip(), "question": m.group(3).strip()}
        for m in pattern.finditer(text)
    }


def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    labels = {}
    for qid, value in raw.items():
        ids = value["relevant_chunk_ids"] if isinstance(value, dict) else value
        labels[qid] = set(ids)
    return labels


# ---------------- metrics ----------------

def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved, relevant, k):
    return sum(1 for c in retrieved[:k] if c in relevant) / k


def reciprocal_rank(retrieved, relevant):
    for rank, c in enumerate(retrieved, start=1):
        if c in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, c in enumerate(retrieved[:k], start=1)
        if c in relevant
    )
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / ideal


def score(retrieved, relevant):
    m = {}
    for k in K_VALUES:
        m[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
        m[f"precision@{k}"] = precision_at_k(retrieved, relevant, k)
        m[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant, k)
    m["mrr"] = reciprocal_rank(retrieved, relevant)
    return m


def bootstrap_ci(values, n=1000, seed=0):
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n)
    )
    return means[int(0.025 * n)], means[int(0.975 * n)]


# ---------------- retrieval modes ----------------

def get_rewrites(workflows, cache, qid, document, source, question, vector_store, embedder):
    if qid in cache:
        return cache[qid]
    if document not in workflows:
        workflows[document] = RAGWorkflow(vector_store, embedder, source)
    out = workflows[document].rewrite_query({"question": question})
    cache[qid] = {
        "search_queries": out["search_queries"],
        "phrase_queries": out["phrase_queries"],
    }
    REWRITE_CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache[qid]


def run_mode(mode, questions, vector_store, embedder):
    cache = json.loads(REWRITE_CACHE.read_text(encoding="utf-8")) if REWRITE_CACHE.exists() else {}
    workflows = {}
    retrieved_by_q = {}

    for i, (qid, q) in enumerate(questions.items(), start=1):
        source = SOURCE_BY_DOCUMENT[q["document"]]
        print(f"[{mode}] [{i}/{len(questions)}] {qid}")

        if mode == "plain":
            search_queries, phrase_queries = [q["question"]], []
        else:
            rw = get_rewrites(
                workflows, cache, qid, q["document"], source,
                q["question"], vector_store, embedder,
            )
            search_queries, phrase_queries = rw["search_queries"], rw["phrase_queries"]

        docs = vector_store.hybrid_search(
            search_queries=search_queries,
            phrase_queries=phrase_queries,
            embedder=embedder,
            source=source,
            k=TOP_K,
            candidate_limit=CANDIDATE_LIMIT,
            rrf_constant=RRF_CONSTANT,
            vector_weight=VECTOR_WEIGHT,
            keyword_weight=KEYWORD_WEIGHT,
        )
        retrieved_by_q[qid] = {
            "ids": [d["id"] for d in docs],
            "search_queries": search_queries,
            "phrase_queries": phrase_queries,
        }
    return retrieved_by_q


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["plain", "rewrite", "both"], default="plain")
    parser.add_argument("--labels", choices=["original", "pooled", "both"], default="both")
    args = parser.parse_args()

    modes = ["plain", "rewrite"] if args.mode == "both" else [args.mode]
    label_names = ["original", "pooled"] if args.labels == "both" else [args.labels]

    questions = load_questions()
    labels = {name: load_labels(LABEL_PATHS[name]) for name in label_names}

    for name, lab in labels.items():
        if set(lab) != set(questions):
            raise ValueError(
                f"Question/label mismatch for '{name}': "
                f"{set(questions) ^ set(lab)}"
            )

    for q in questions.values():
        if q["document"] not in SOURCE_BY_DOCUMENT:
            raise ValueError(f"Unknown document: {q['document']}")

    embedder = EmbeddingModel()
    vector_store = VectorStore(table_name="documents")

    for mode in modes:
        retrieved = run_mode(mode, questions, vector_store, embedder)

        output = {
            "configuration": {
                "mode": mode,
                "top_k": TOP_K,
                "candidate_limit": CANDIDATE_LIMIT,
                "rrf_constant": RRF_CONSTANT,
                "vector_weight": VECTOR_WEIGHT,
                "keyword_weight": KEYWORD_WEIGHT,
                "question_count": len(questions),
                "label_sets": label_names,
            },
            "summary": {},
            "question_results": [],
        }

        per_label_values = {n: defaultdict(list) for n in label_names}
        csv_rows = []

        for qid, q in questions.items():
            ids = retrieved[qid]["ids"]
            entry = {
                "question_id": qid,
                "document": q["document"],
                "question": q["question"],
                "retrieved_count": len(ids),
                "retrieved_chunk_ids": ids,
                "search_queries": retrieved[qid]["search_queries"],
                "phrase_queries": retrieved[qid]["phrase_queries"],
                "metrics": {},
            }
            row = {"question_id": qid, "document": q["document"], "retrieved_count": len(ids)}

            for name in label_names:
                rel = labels[name][qid]
                m = score(ids, rel)
                entry["metrics"][name] = {"relevant_count": len(rel), **m}
                for metric, val in m.items():
                    per_label_values[name][metric].append(val)
                    row[f"{name}_{metric}"] = val
                row[f"{name}_relevant_count"] = len(rel)

            output["question_results"].append(entry)
            csv_rows.append(row)

        print("\n" + "=" * 78)
        print(f"MODE: {mode}")
        for name in label_names:
            print(f"\n--- {name} labels ---")
            print(f"{'metric':<14}{'mean':>8}{'95% CI':>20}")
            output["summary"][name] = {}
            for metric, vals in per_label_values[name].items():
                mean = sum(vals) / len(vals)
                lo, hi = bootstrap_ci(vals)
                output["summary"][name][metric] = {"mean": mean, "ci_low": lo, "ci_high": hi}
                print(f"{metric:<14}{mean:>8.4f}   [{lo:.3f}, {hi:.3f}]")

        out_json = EVALUATION_DIR / f"benchmark_{mode}_results.json"
        out_csv = EVALUATION_DIR / f"benchmark_{mode}_results.csv"

        out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        print(f"\nSaved: {out_json}\n       {out_csv}")


if __name__ == "__main__":
    main()