"""Experiment: does candidate-pool size and/or a cross-encoder reranker fix ranking?

Configs (one variable at a time; baseline preserved, results saved separately):
  A  hybrid 1:1, candidate_limit=20, no rerank           (baseline repro)
  B  hybrid 1:1, candidate_limit=50, no rerank           (pool size only)
  C  hybrid 1:1, candidate_limit=20, rerank top 20       (reranker only)
  D  hybrid 1:1, candidate_limit=50, rerank top 30       (pool + reranker)

Run from project root:  python evaluation/rag_rerank.py
Needs: pip install sentence-transformers
Output: evaluation/rerank_results.json / .csv
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_ablation import (  # noqa: E402
    EVALUATION_DIR, GROUND_TRUTH_PATH, SOURCE_BY_DOCUMENT, RRF_CONSTANT,
    TOP_K, load_questions, evaluate, EmbeddingModel, VectorStore,
)
from sentence_transformers import CrossEncoder  # noqa: E402

RERANK_MODEL = "BAAI/bge-reranker-base"
CONFIGS = {
    "A_baseline":      dict(candidate_limit=20, fetch_k=20, rerank=False),
    "B_pool50":        dict(candidate_limit=50, fetch_k=20, rerank=False),
    "C_rerank_pool20": dict(candidate_limit=20, fetch_k=20, rerank=True),
    "D_rerank_pool50": dict(candidate_limit=50, fetch_k=30, rerank=True),
}


def run(store, embedder, reranker, question, source, cfg):
    docs = store.hybrid_search(
        search_queries=[question], phrase_queries=[], embedder=embedder,
        source=source, k=cfg["fetch_k"], candidate_limit=cfg["candidate_limit"],
        rrf_constant=RRF_CONSTANT, vector_weight=1.0, keyword_weight=1.0,
    )
    if cfg["rerank"]:
        scores = reranker.predict([(question, d["content"]) for d in docs])
        order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i]["id"]))
        docs = [docs[i] for i in order]
    return [d["id"] for d in docs][:TOP_K]


def main():
    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    questions = load_questions()
    embedder, store = EmbeddingModel(), VectorStore(table_name="documents")
    reranker = CrossEncoder(RERANK_MODEL)

    per_q, agg = [], {c: defaultdict(list) for c in CONFIGS}
    for qid, q in questions.items():
        rel = gt[qid]["relevant_chunk_ids"]
        src = SOURCE_BY_DOCUMENT[q["document"]]
        row = {"question_id": qid, "document": q["document"], "configs": {}}
        for name, cfg in CONFIGS.items():
            ids = run(store, embedder, reranker, q["question"], src, cfg)
            m = evaluate(ids, rel)
            row["configs"][name] = {"retrieved_chunk_ids": ids, "metrics": m}
            for k, v in m.items():
                agg[name][k].append(v)
        per_q.append(row)
        print(qid, {n: round(r["metrics"]["recall@5"], 2) for n, r in row["configs"].items()})

    summary = {c: {k: sum(v) / len(v) for k, v in ms.items()} for c, ms in agg.items()}
    out = {"rerank_model": RERANK_MODEL, "configs": CONFIGS,
           "aggregate_metrics": summary, "question_results": per_q}
    (EVALUATION_DIR / "rerank_results.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    with open(EVALUATION_DIR / "rerank_results.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["question_id", "document", "config"] + list(next(iter(summary.values())).keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in per_q:
            for n, d in r["configs"].items():
                w.writerow({"question_id": r["question_id"], "document": r["document"],
                            "config": n, **d["metrics"]})

    show = ["recall@5", "recall@10", "recall@20", "precision@5", "ndcg@10", "mrr"]
    print(f"\n{'config':<18}" + "".join(f"{m:>12}" for m in show))
    for n, s in summary.items():
        print(f"{n:<18}" + "".join(f"{s[m]:>12.4f}" for m in show))


if __name__ == "__main__":
    main()