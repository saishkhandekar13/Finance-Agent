"""Build a fairer ground truth by pooling: judge the union of top-N chunks from ALL
retrieval runs (not just the ones the original labels came from), using an LLM judge.

Original labels are kept. New relevant = original labels  U  chunks judged >= --min-grade.
Also flags original labels the judge scored 0 (possible bad labels) for human review.

Run from project root (needs GROQ_API_KEY and `pip install groq`):
  python evaluation/build_pooled_labels.py
Outputs (originals untouched):
  evaluation/ground_truth_pooled.json    same shape as ground_truth.json (+ grades)
  evaluation/label_review.txt            LLM-added chunks + questionable original labels
  evaluation/judgments_cache.json        resumable cache
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_ablation import EVALUATION_DIR, GROUND_TRUTH_PATH, load_questions, VectorStore  # noqa: E402
from groq import Groq  # noqa: E402

RESULT_FILES = ["ablation_results_BASELINE.json", "ablation_vector2_results_BASELINE.json",
                "rerank_results.json"]
MODEL = "openai/gpt-oss-120b"
PROMPT = """You are judging search results for a question about a company report.

Question: {q}

Passage:
\"\"\"{c}\"\"\"

Grade how useful this passage is for answering the question:
2 = directly answers it or contains key facts/figures for the answer
1 = partially relevant: supporting or related information that would help a complete answer
0 = not relevant (off-topic, only shares keywords, boilerplate, methodology unrelated to the question)

Reply with only a JSON object: {{"grade": 0, "reason": "<10 words>"}}"""


def pooled_ids(depth):
    pools = {}
    for fn in RESULT_FILES:
        p = EVALUATION_DIR / fn
        if not p.exists():
            print(f"skip missing {fn}")
            continue
        for q in json.loads(p.read_text(encoding="utf-8"))["question_results"]:
            runs = (q.get("methods") or q.get("configs")).values()
            for r in runs:
                pools.setdefault(q["question_id"], set()).update(r["retrieved_chunk_ids"][:depth])
    return pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--min-grade", type=int, default=1)
    args = ap.parse_args()

    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    questions = load_questions()
    pools = pooled_ids(args.depth)
    for qid in gt:
        pools.setdefault(qid, set()).update(gt[qid]["relevant_chunk_ids"])

    store = VectorStore(table_name="documents")
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    cache_path = EVALUATION_DIR / "judgments_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    out, review = {}, []
    for qid, ids in pools.items():
        ids = sorted(ids)
        with store._get_connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, content FROM documents WHERE id = ANY(%s)", (ids,))
            text = {r[0]: r[1] for r in cur.fetchall()}
        grades = {}
        for cid in ids:
            key = f"{qid}|{cid}"
            if key not in cache:
                for attempt in range(3):
                    try:
                        resp = client.chat.completions.create(
                            model=MODEL, temperature=0,
                            messages=[{"role": "user", "content": PROMPT.format(
                                q=questions[qid]["question"], c=(text.get(cid) or "")[:1800])}])
                        m = re.search(r"\{.*\}", resp.choices[0].message.content, re.S)
                        cache[key] = json.loads(m.group(0))
                        break
                    except Exception as e:  # noqa: BLE001
                        print("retry", key, e)
                        time.sleep(2 * (attempt + 1))
                else:
                    cache[key] = {"grade": 0, "reason": "judge failed"}
                cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            grades[cid] = int(cache[key]["grade"])

        orig = set(gt[qid]["relevant_chunk_ids"])
        added = [c for c in ids if c not in orig and grades[c] >= args.min_grade]
        doubtful = [c for c in orig if grades.get(c, 0) == 0]
        out[qid] = {"relevant_chunk_ids": sorted(orig | set(added)),
                    "original_count": len(orig), "llm_added": added,
                    "questionable_original": doubtful,
                    "grades": {str(k): v for k, v in grades.items()}}
        review.append(f"{qid}: {questions[qid]['question']}\n  original={len(orig)}  "
                      f"added={len(added)}  questionable_originals={doubtful}")
        for c in added:
            review.append(f"  + [{c}] g={grades[c]} ({cache[f'{qid}|{c}'].get('reason','')}) "
                          f"{' '.join((text.get(c) or '').split())[:220]}")
        for c in doubtful:
            review.append(f"  ? [{c}] original label judged 0: "
                          f"{' '.join((text.get(c) or '').split())[:220]}")
        print(f"{qid}: {len(orig)} -> {len(out[qid]['relevant_chunk_ids'])} relevant")

    (EVALUATION_DIR / "ground_truth_pooled.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (EVALUATION_DIR / "label_review.txt").write_text("\n".join(review), encoding="utf-8")
    print("\nWrote ground_truth_pooled.json and label_review.txt")


if __name__ == "__main__":
    main()