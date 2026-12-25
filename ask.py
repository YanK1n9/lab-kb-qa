"""命令行问答。

  python ask.py --build            重建索引（手册更新后运行）
  python ask.py "怎么指定用哪张卡"   单次提问
  python ask.py                    交互模式
  加 --show 显示检索到的段落；--json 输出完整结果（供评测脚本调用）
"""
import argparse
import json
import sys
import time

from kbqa import envfile

envfile.load()  # 要在导入 config 之前

from kbqa import ingest
from kbqa.generate import answer
from kbqa.retrieve import Retriever


def run(retriever, q, show, as_json):
    t0 = time.time()
    hits = retriever.search(q)
    cov = retriever.coverage(q, hits)
    res = answer(q, hits, cov)
    res.update(question=q, coverage=round(cov, 2), latency_s=round(time.time() - t0, 2),
               sources=[{"section": h["section"], "score": h["score"], "bm25": h["bm25"]} for h in hits])
    if as_json:
        print(json.dumps(res | {"hits": hits}, ensure_ascii=False))
        return
    if res["answer"]:
        print(res["answer"])
    if res["reason"]:
        print(f"（{res['reason']}）")
    if show or res["answer"] is None:
        print(f"\n检索结果（覆盖率 {cov:.2f}）：")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h['section']}  (bm25={h['bm25']})")
            if show or i == 1:
                print("    " + h["text"][:300].replace("\n", "\n    "))
    print(f"\n耗时 {res['latency_s']}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.build:
        chunks, skipped, out = ingest.build()
        print(f"已切分 {len(chunks)} 块 → {out}")
        if skipped:
            print("已排除：", ", ".join(skipped))
        if not a.question:
            return

    r = Retriever()
    if a.question:
        run(r, " ".join(a.question), a.show, a.json)
        return
    print(f"检索模式：{r.mode}。输入问题，空行退出。")
    for line in sys.stdin:
        if not line.strip():
            break
        run(r, line.strip(), a.show, False)
        print()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
