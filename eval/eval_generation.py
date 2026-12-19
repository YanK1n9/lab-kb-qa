"""M2 生成实验：对测试集逐题生成回答，记录引用、首字延迟和输入 token 数。

  python eval/eval_generation.py --config rag_hybrid --model qwen3-8b
配置：
  norag             不检索，模型直接答
  longctx           不检索，把全部语料（编号后）放进提示词
  rag_bm25          BM25 前 5 段 + 覆盖率拒答规则
  rag_hybrid        混合检索前 5 段 + 覆盖率拒答规则
  rag_hybrid_norule 混合检索前 5 段，不用覆盖率规则，由模型自己判断拒答
  rag_rerank_norule 混合检索前 20 条经重排取前 5 段，不用覆盖率规则（需设 KBQA_RERANK_BASE_URL）
生成接口用 KBQA_BASE_URL / KBQA_API_KEY；--model 是 vLLM 的 served-model-name。
结果写入 eval/gen/<model>__<config>.jsonl。
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from openai import OpenAI  # noqa: E402

from kbqa import config  # noqa: E402
from kbqa.generate import REFUSAL, SYSTEM  # noqa: E402
from kbqa.ingest import load_chunks  # noqa: E402

TESTSET = Path(__file__).with_name("testset.jsonl")
OUTDIR = Path(__file__).with_name("gen")

SYSTEM_NORAG = """你是课题组服务器问答助手，服务上海科技大学生物医学工程学院 HISIR 课题组。
请直接回答问题；不知道或没有把握时，回答"手册里没有找到相关内容"，不要猜。回答简短。"""

SYSTEM_LONG = SYSTEM + "\n5. 资料很长，请先找到与问题相关的编号段落再作答。"


def numbered(chunks):
    return "\n\n".join(f"[{i}] {c['section']}\n{c['text']}" for i, c in enumerate(chunks, 1))


def parse_cites(text, n):
    return sorted({int(x) for x in re.findall(r"\[(\d{1,3})\]", text) if 1 <= int(x) <= n})


def ask(client, model, messages, max_tokens):
    t0 = time.time()
    ttft, parts, usage = None, [], None
    stream = client.chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    for ev in stream:
        if ev.usage:
            usage = ev.usage
        if ev.choices and ev.choices[0].delta.content:
            if ttft is None:
                ttft = time.time() - t0
            parts.append(ev.choices[0].delta.content)
    return "".join(parts).strip(), ttft or (time.time() - t0), time.time() - t0, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    choices=["norag", "longctx", "rag_bm25", "rag_hybrid", "rag_hybrid_norule", "rag_rerank_norule"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    client = OpenAI(base_url=os.environ["KBQA_BASE_URL"], api_key=os.environ.get("KBQA_API_KEY", "EMPTY"),
                    timeout=600)
    items = [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        items = items[:a.limit]

    retriever = None
    if a.config.startswith("rag"):
        os.environ["KBQA_RETRIEVAL"] = "bm25" if a.config == "rag_bm25" else "hybrid"
        config.RETRIEVAL_MODE = os.environ["KBQA_RETRIEVAL"]
        if a.config == "rag_rerank_norule":
            assert config.RERANK_BASE_URL, "rag_rerank_norule 需要设置 KBQA_RERANK_BASE_URL"
        else:
            config.RERANK_BASE_URL = ""
        from kbqa.retrieve import Retriever
        retriever = Retriever()
        print("检索模式：", retriever.mode)
    all_chunks = load_chunks()
    long_prefix = "资料：\n" + numbered(all_chunks)

    OUTDIR.mkdir(exist_ok=True)
    out = OUTDIR / f"{a.model}__{a.config}.jsonl"
    rows = []
    for k, it in enumerate(items, 1):
        q = it["q"]
        rec = {"id": it["id"], "q": q, "config": a.config, "model": a.model}
        if a.config == "norag":
            msgs = [{"role": "system", "content": SYSTEM_NORAG}, {"role": "user", "content": q}]
            ctx = []
        elif a.config == "longctx":
            # 语料放在最前面、问题放最后，便于 vLLM 前缀缓存
            msgs = [{"role": "system", "content": SYSTEM_LONG},
                    {"role": "user", "content": f"{long_prefix}\n\n问题：{q}"}]
            ctx = all_chunks
        else:
            ctx = retriever.search(q)
            cov = retriever.coverage(q, ctx)
            rec["coverage"] = round(cov, 2)
            if not a.config.endswith("_norule") and cov < config.MIN_COVERAGE:
                rec.update(answer=REFUSAL, refused=True, gated=True, ttft=0.0, latency=0.0,
                           prompt_tokens=0, cites=[], cited_chunks=[], context_ids=[c["id"] for c in ctx])
                rows.append(rec)
                print(f"[{k}/{len(items)}] {it['id']} 规则拒答")
                continue
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"资料：\n{numbered(ctx)}\n\n问题：{q}"}]
        ans, ttft, lat, usage = ask(client, a.model, msgs, a.max_tokens)
        cites = parse_cites(ans, len(ctx))
        rec.update(answer=ans, refused="没有找到相关内容" in ans, gated=False, ttft=round(ttft, 3),
                   latency=round(lat, 3), prompt_tokens=usage.prompt_tokens if usage else None,
                   cites=cites, cited_chunks=[ctx[i - 1]["id"] for i in cites],
                   context_ids=[c["id"] for c in ctx] if a.config != "longctx" else [])
        rows.append(rec)
        print(f"[{k}/{len(items)}] {it['id']} ttft={ttft:.2f}s tokens={rec['prompt_tokens']} cites={cites}")
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print("写入", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
