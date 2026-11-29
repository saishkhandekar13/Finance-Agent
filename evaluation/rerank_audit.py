"""Why did the reranker hurt? Read-only audit.
Shows, for chosen questions, the labeled-relevant chunks and what the reranker (config C)
put in its top 5 instead, with text snippets, so you can judge whether the extra chunks
are truly irrelevant or just unlabeled.

Run from project root:
  python evaluation/rerank_audit.py APPLE_04 APPLE_05 MICROSOFT_02
Output: evaluation/rerank_audit.txt
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_ablation import EVALUATION_DIR, GROUND_TRUTH_PATH, load_questions, VectorStore  # noqa: E402

qids = sys.argv[1:] or ["APPLE_04", "APPLE_05", "MICROSOFT_02"]
res = json.loads((EVALUATION_DIR / "rerank_results.json").read_text(encoding="utf-8"))
gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
questions = load_questions()
by_q = {r["question_id"]: r for r in res["question_results"]}
store = VectorStore(table_name="documents")


def texts(ids):
    with store._get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT id, content FROM documents WHERE id = ANY(%s)", (list(ids),))
        return {r[0]: r[1] for r in cur.fetchall()}


def snip(t, n=350):
    return " ".join((t or "").split())[:n]


lines = []
for qid in qids:
    rel = gt[qid]["relevant_chunk_ids"]
    base = by_q[qid]["configs"]["A_baseline"]["retrieved_chunk_ids"][:5]
    rer = by_q[qid]["configs"]["C_rerank_pool20"]["retrieved_chunk_ids"][:5]
    t = texts(set(rel) | set(base) | set(rer))
    lines += ["=" * 90, f"{qid}: {questions[qid]['question']}", "=" * 90, "\nLABELED RELEVANT:"]
    lines += [f"  [{c}] (baseline top5: {c in base}, rerank top5: {c in rer})\n      {snip(t.get(c))}" for c in rel]
    lines += ["\nRERANKER TOP 5:"]
    lines += [f"  #{i} [{c}] {'RELEVANT' if c in rel else 'not labeled'}\n      {snip(t.get(c))}"
              for i, c in enumerate(rer, 1)]
    lines.append("")

out = EVALUATION_DIR / "rerank_audit.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {out}")