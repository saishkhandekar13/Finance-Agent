"""Read-only per-question retrieval diff. Does not touch the DB or any pipeline code.

Usage (from project root):
  python evaluation/per_question_diff.py ^
      --gt evaluation/ground_truth.json ^
      --a  evaluation/ablation_results.json ^
      --b  evaluation/ablation_vector2_results.json

--a = 1:1 run (provides vector_only, keyword, hybrid_rrf)
--b = 2:1 run (provides hybrid_rrf)
Output: console summary + evaluation/per_question_diff.csv
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load_methods(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for q in data["question_results"]:
        out[q["question_id"]] = {
            "document": q["document"],
            "methods": {m: d["retrieved_chunk_ids"] for m, d in q["methods"].items()},
        }
    return out


def rank_of(lst, cid):
    return lst.index(cid) + 1 if cid in lst else None


def pick(methods, *names):
    for n in names:
        if n in methods:
            return methods[n]
    return []


def fmt(r):
    return "-" if r is None else str(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="evaluation/per_question_diff.csv")
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    A, B = load_methods(args.a), load_methods(args.b)

    rows, cats = [], Counter()
    print(f"{'qid':<10}{'doc':<10}{'chunk':<14}{'vec':>5}{'kw':>5}{'h11':>5}{'h21':>5}  category")
    print("-" * 66)

    for qid, info in A.items():
        rel = gt[qid]["relevant_chunk_ids"]
        m = info["methods"]
        vec = pick(m, "vector_only")
        kw = pick(m, "keyword_or", "keyword_only")
        h11 = pick(m, "hybrid_rrf")
        h21 = pick(B[qid]["methods"], "hybrid_rrf") if qid in B else []

        for cid in rel:
            rv, rk, r11, r21 = (rank_of(x, cid) for x in (vec, kw, h11, h21))
            if rv and rk:
                cat = "both"
            elif rv:
                cat = "vector_only"
            elif rk:
                cat = "keyword_only"
            else:
                cat = "neither"
            cats[cat] += 1
            print(f"{qid:<10}{info['document']:<10}{str(cid):<14}"
                  f"{fmt(rv):>5}{fmt(rk):>5}{fmt(r11):>5}{fmt(r21):>5}  {cat}")
            rows.append(dict(question_id=qid, document=info["document"], chunk_id=cid,
                             vector_rank=rv, keyword_rank=rk, hybrid_1to1_rank=r11,
                             hybrid_2to1_rank=r21, category=cat))

        # does 2:1 lose anything 1:1 found? (the recall@10/20 drop)
        lost = [c for c in rel if c in h11 and c not in h21]
        gained = [c for c in rel if c in h21 and c not in h11]
        if lost or gained:
            print(f"  >> {qid}: 2:1 lost {lost} gained {gained}")
        print(f"  (returned: vec={len(vec)} kw={len(kw)} h11={len(h11)} h21={len(h21)})")

    total = sum(cats.values())
    print("\nRelevant-chunk coverage (top-20 pools):")
    for c in ("both", "vector_only", "keyword_only", "neither"):
        print(f"  {c:<13}{cats[c]:>4}  ({cats[c] / total:.0%})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV: {args.out}")


if __name__ == "__main__":
    main()