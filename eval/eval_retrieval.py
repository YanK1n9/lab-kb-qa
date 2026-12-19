"""检索评测：Recall@1 / Recall@5（按层级、题型分组）+ 拒答准确率。

  python eval/eval_retrieval.py            跑评测
  python eval/eval_retrieval.py --check    只检查标注：每个标准段落在索引里能否找到

命中规则：前 k 条结果中，任一条来自标准文档，且其章节路径或正文包含标注短语之一。
一题有多个标准来源时，命中任一即算召回（Recall@k 为"至少一个"口径）。
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kbqa import config  # noqa: E402
from kbqa.ingest import load_chunks  # noqa: E402
from kbqa.retrieve import Retriever  # noqa: E402

TESTSET = Path(__file__).with_name("testset.jsonl")


def matches(chunk, gold):
    if not chunk["doc"].startswith(gold["doc"]):
        return False
    hay = chunk["section"] + "\n" + chunk["text"]
    return any(p in hay for p in gold["any"])


def first_hit_rank(hits, golds):
    for rank, h in enumerate(hits, 1):
        if any(matches(h, g) for g in golds):
            return rank
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=str(Path(__file__).with_name("results_bm25.jsonl")))
    a = ap.parse_args()
    items = [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]

    if a.check:
        chunks = load_chunks()
        bad = 0
        for it in items:
            for g in it["gold"]:
                if not any(matches(c, g) for c in chunks):
                    print(f"[标注找不到] {it['id']} {g}")
                    bad += 1
        print(f"检查完成：{len(items)} 题，{bad} 条标注在索引中找不到")
        return

    r = Retriever()
    stats = defaultdict(lambda: [0, 0, 0])  # n, r@1, r@k
    refuse = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}
    rows = []
    for it in items:
        hits = r.search(it["q"], k=a.k)
        cov = r.coverage(it["q"], hits)
        refused = cov < config.MIN_COVERAGE
        rank = first_hit_rank(hits, it["gold"]) if it["gold"] else None
        out_of_scope = not it["gold"]
        if out_of_scope:
            refuse["tp" if refused else "fn"] += 1
        else:
            refuse["fp" if refused else "tn"] += 1
            for key in ("全部", f"层级:{it['layer']}", f"题型:{it['type']}"):
                s = stats[key]
                s[0] += 1
                s[1] += rank == 1
                s[2] += rank is not None
        rows.append({"id": it["id"], "q": it["q"], "rank": rank, "coverage": round(cov, 2), "refused": refused,
                     "top": [h["section"] for h in hits[:3]]})

    Path(a.out).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
    print(f"检索模式：{r.mode}；拒答阈值 {config.MIN_COVERAGE}；结果写入 {a.out}\n")
    print(f"{'分组':<14}{'题数':>4}{'R@1':>8}{'R@' + str(a.k):>8}")
    for key in sorted(stats, key=lambda x: (x != "全部", x)):
        n, r1, rk = stats[key]
        print(f"{key:<14}{n:>4}{r1 / n:>8.0%}{rk / n:>8.0%}")
    n_oos = refuse["tp"] + refuse["fn"]
    n_in = refuse["fp"] + refuse["tn"]
    print(f"\n拒答：超范围 {n_oos} 题中正确拒答 {refuse['tp']}（{refuse['tp'] / max(n_oos, 1):.0%}）；"
          f"范围内 {n_in} 题中误拒 {refuse['fp']}（{refuse['fp'] / max(n_in, 1):.0%}）")
    print("\n未进前 k 或排名靠后的题：")
    for x in rows:
        if x["rank"] != 1 and not (x["rank"] is None and x["id"].startswith("X")):
            print(f"  {x['id']} rank={x['rank']} cov={x['coverage']} {x['q']}  →  {x['top'][0][:40]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
