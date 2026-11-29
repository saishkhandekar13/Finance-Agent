"""Re-score ALL saved runs against the pooled ground truth. No DB, no re-retrieval.

Run:  python evaluation/rescore.py
Prints old-label vs pooled-label metrics side by side and saves evaluation/rescore_results.csv
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_ablation import EVALUATION_DIR, GROUND_TRUTH_PATH, evaluate  # noqa: E402

old = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
new = json.loads((EVALUATION_DIR / "ground_truth_pooled.json").read_text(encoding="utf-8"))

runs = defaultdict(dict)  # label -> qid -> retrieved ids


def load(fn, rename=None, only=None):
    p = EVALUATION_DIR / fn
    if not p.exists():
        return
    for q in json.loads(p.read_text(encoding="utf-8"))["question_results"]:
        for name, r in (q.get("methods") or q.get("configs")).items():
            if only and name not in only:
                continue
            label = (rename or {}).get(name, name)
            runs[label][q["question_id"]] = r["retrieved_chunk_ids"]


load("ablation_results_BASELINE.json", only={"vector_only", "keyword_only", "keyword_or"})
load("ablation_vector2_results_BASELINE.json", rename={"hybrid_rrf": "hybrid_2to1"}, only={"hybrid_rrf"})
load("rerank_results.json")

show = ["recall@5", "recall@10", "recall@20", "precision@5", "ndcg@10", "mrr"]
rows = []
for label_set, gt in (("ORIGINAL", old), ("POOLED", new)):
    print(f"\n=== {label_set} labels ===")
    print(f"{'run':<18}" + "".join(f"{m:>12}" for m in show))
    for label, per_q in runs.items():
        agg = defaultdict(list)
        for qid, ids in per_q.items():
            for k, v in evaluate(ids, gt[qid]["relevant_chunk_ids"]).items():
                agg[k].append(v)
        s = {k: sum(v) / len(v) for k, v in agg.items()}
        print(f"{label:<18}" + "".join(f"{s[m]:>12.4f}" for m in show))
        rows.append({"labels": label_set, "run": label, **{m: round(s[m], 4) for m in show}})

with open(EVALUATION_DIR / "rescore_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nSaved evaluation/rescore_results.csv")