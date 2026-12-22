"""云端版评测：走和网页相同的检索、拒答、生成流程，记录回答、引用和延迟。

  python eval/eval_cloud.py --out 输出.jsonl [--tests eval/testset_cloud.jsonl eval/testset_schools.jsonl]
testset_cloud.jsonl 是从 77 题里挑出的公开语料能回答的题，加全部超范围题。
首字延迟 ttft 从收到问题算起，含检索；ttft 为 0 附近的是规则直接拒答，没有调模型。
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kbqa import config  # noqa: E402
from kbqa.generate import answer_stream  # noqa: E402
from kbqa.retrieve import Retriever  # noqa: E402


def run(r, q):
    t0 = time.time()
    hits = r.search(q)
    t_search = time.time() - t0
    ttft, ans = None, ""
    for piece in answer_stream(q, hits, r.coverage(q, hits)):
        ttft = ttft or time.time() - t0
        ans += piece
    cites = sorted({int(x) for x in re.findall(r"\[(\d{1,2})\]", ans) if 1 <= int(x) <= len(hits)})
    return {"answer": ans, "refused": "没有找到相关内容" in ans, "t_search": round(t_search, 2),
            "ttft": round(ttft or 0, 2), "latency": round(time.time() - t0, 2), "cites": cites,
            "context_ids": [h["id"] for h in hits]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tests", nargs="+", default=[str(ROOT / "eval/testset_cloud.jsonl"),
                                                   str(ROOT / "eval/testset_schools.jsonl")])
    a = ap.parse_args()
    r = Retriever()
    print(r.mode, config.LLM_MODEL, len(r.chunks), "段", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in a.tests:
            for line in Path(t).read_text(encoding="utf-8").splitlines():
                it = json.loads(line)
                for k in range(3):
                    try:
                        res = run(r, it["q"])
                        break
                    except Exception as e:  # 限流等临时错误，稍等重试
                        res = {"error": type(e).__name__}
                        time.sleep(5 * (k + 1))
                f.write(json.dumps({"id": it["id"], "q": it["q"], **res}, ensure_ascii=False) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
