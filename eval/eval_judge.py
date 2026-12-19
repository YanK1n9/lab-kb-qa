"""M2 评分：用裁判模型给 eval/gen/*.jsonl 的回答打分，并汇总指标。

  python eval/eval_judge.py --judge qwen3-8b          # 给还没评过的结果打分
  python eval/eval_judge.py --summary                 # 只汇总已有评分
指标：
  回答正确率   范围内题，裁判对照标准答案和标准段落判定 正确=1 / 部分正确=0.5 / 错误或拒答=0
  严格正确率   只算"正确"
  出处准确率   范围内、给出引用且未拒答的回答中，引用段落确实支撑答案的比例
  拒答准确率   超范围题中正确拒答的比例；误拒率：范围内题被拒答的比例
  首字延迟、输入 token：未被规则拦截的请求的平均值
评分写入 eval/gen/<文件名>.judged.jsonl；裁判与被测模型相同时存在自评偏差，需人工抽查。
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from openai import OpenAI  # noqa: E402

from eval.eval_retrieval import matches  # noqa: E402
from kbqa.ingest import load_chunks  # noqa: E402

GEN = Path(__file__).with_name("gen")
TESTSET = Path(__file__).with_name("testset.jsonl")

PROMPT_CORRECT = """你是严格的评分员。根据【标准答案】和【参考资料】，判断【待评回答】是否正确回答了【问题】。
- 正确：核心信息与标准答案一致，没有与资料矛盾的内容
- 部分正确：方向对但缺少关键信息，或混入了少量错误
- 错误：答错、答非所问、编造内容
- 拒答：回答表示不知道或没有找到
只输出一个词：正确 / 部分正确 / 错误 / 拒答

【问题】{q}
【标准答案】{ref}
【参考资料】
{gold}
【待评回答】
{ans}"""

PROMPT_CITE = """判断【引用段落】是否支撑【回答】中的主要结论。只输出：支撑 / 不支撑

【问题】{q}
【回答】
{ans}
【引用段落】
{cited}"""


def call(client, model, prompt):
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=8, messages=[{"role": "user", "content": prompt}],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return r.choices[0].message.content.strip()


def norm_label(s, options):
    for o in options:  # 先匹配长的，避免"正确"误配"部分正确"
        if o in s:
            return o
    return options[-1]


def judge_file(path, client, model, items, chunks):
    by_id = {c["id"]: c for c in chunks}
    out = path.with_suffix(".judged.jsonl")
    if out.exists():
        return out
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        it = items[r["id"]]
        if not it["gold"]:
            r["label"] = "拒答" if r["refused"] else "未拒答"
            continue
        if r["refused"]:
            r["label"] = "拒答"
        else:
            gold = [c for c in chunks if any(matches(c, g) for g in it["gold"])][:2]
            gold_txt = "\n---\n".join(f"{c['section']}\n{c['text'][:1500]}" for c in gold)
            r["label"] = norm_label(call(client, model, PROMPT_CORRECT.format(
                q=r["q"], ref=it["answer"], gold=gold_txt, ans=r["answer"])), ["部分正确", "正确", "拒答", "错误"])
        if r["cited_chunks"] and not r["refused"]:
            cited = "\n---\n".join(f"{by_id[i]['section']}\n{by_id[i]['text'][:1500]}" for i in r["cited_chunks"][:3])
            r["cite_ok"] = norm_label(call(client, model, PROMPT_CITE.format(
                q=r["q"], ans=r["answer"], cited=cited)), ["不支撑", "支撑"]) == "支撑"
        print(path.stem, r["id"], r["label"], r.get("cite_ok", ""))
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out


def summarize(manual=False):
    """manual=True 时用 gen/manual_review.json 覆盖裁判标签。"""
    review = json.loads((GEN / "manual_review.json").read_text(encoding="utf-8")) if manual else {}
    rows_out = []
    for f in sorted(GEN.glob("*.judged.jsonl")):
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        fix = review.get(f.name[:-len(".judged.jsonl")], {})
        for r in rows:
            if r["id"] in fix:
                r["label"] = fix[r["id"]][0]
        ins = [r for r in rows if not r["id"].startswith("X")]
        oos = [r for r in rows if r["id"].startswith("X")]
        score = {"正确": 1, "部分正确": 0.5}
        acc = sum(score.get(r["label"], 0) for r in ins) / len(ins)
        strict = sum(r["label"] == "正确" for r in ins) / len(ins)
        cited = [r for r in ins if "cite_ok" in r]
        cite_acc = sum(r["cite_ok"] for r in cited) / len(cited) if cited else None
        ref_acc = sum(r["refused"] for r in oos) / len(oos)
        false_ref = sum(r["refused"] for r in ins) / len(ins)
        live = [r for r in rows if not r.get("gated")]
        ttft = sum(r["ttft"] for r in live) / len(live)
        toks = [r["prompt_tokens"] for r in live if r["prompt_tokens"]]
        model, cfg = f.name[:-len(".judged.jsonl")].split("__")
        rows_out.append((model, cfg, acc, strict, cite_acc, len(cited), ref_acc, false_ref, ttft,
                         sum(toks) / len(toks) if toks else 0))
    print(f"{'模型':<10}{'配置':<20}{'正确率':>7}{'严格':>7}{'出处准确':>9}{'拒答准确':>9}{'误拒':>7}{'首字延迟s':>10}{'输入token':>10}")
    for m, c, acc, st, ca, nc, ra, fr, t, tk in rows_out:
        ca_s = f"{ca:.0%}({nc})" if ca is not None else "—"
        print(f"{m:<10}{c:<20}{acc:>7.0%}{st:>7.0%}{ca_s:>9}{ra:>9.0%}{fr:>7.0%}{t:>10.2f}{tk:>10.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--manual", action="store_true", help="用人工复核标签覆盖裁判结论")
    a = ap.parse_args()
    if not a.summary:
        client = OpenAI(base_url=os.environ["KBQA_BASE_URL"], api_key=os.environ.get("KBQA_API_KEY", "EMPTY"))
        items = {i["id"]: i for i in (json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip())}
        chunks = load_chunks()
        for f in sorted(GEN.glob("*.jsonl")):
            if not f.name.endswith(".judged.jsonl"):
                judge_file(f, client, a.judge, items, chunks)
    summarize(a.manual)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
