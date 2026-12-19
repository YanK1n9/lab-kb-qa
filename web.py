"""网页版问答（Gradio）。

  python web.py                 # 默认 http://127.0.0.1:7860
  python web.py --host 0.0.0.0  # 让局域网内其他人访问
环境变量与命令行版相同：KBQA_BASE_URL / KBQA_MODEL / KBQA_API_KEY（生成），
KBQA_EMB_*（向量），KBQA_RERANK_BASE_URL（重排，可选），KBQA_MIN_COVERAGE（拒答阈值，8B 建议设 0）。
每次提问和反馈写入 logs/qa.jsonl。
"""
import argparse
import json
import re
import time
import uuid

import gradio as gr

from kbqa import config
from kbqa.generate import answer_stream
from kbqa.retrieve import Retriever

LOG = config.ROOT / "logs" / "qa.jsonl"
retriever = Retriever()

NOTICE = ("本助手只根据课题组手册、学院与学校公开资料回答，每句结论后的 [编号] 对应下方出处。"
          "**提问和反馈会被记录**，用于改进效果，请勿输入密码等敏感信息。")
EXAMPLES = ["家目录满了怎么办", "怎么用 sbatch 提交 GPU 任务", "报销找谁",
            "研究生一定要当助教吗", "读博每个月大概能拿多少钱", "组会多久开一次"]


def log(rec):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def sources_md(hits, cited):
    lines = []
    for i, h in enumerate(hits, 1):
        mark = "**✓ 被引用**" if i in cited else ""
        text = h["text"].strip().replace("\n", " ")
        lines.append(f"**[{i}] {h['section']}** {mark}  \n<small>相关度 {h['score']} · BM25 {h['bm25']}</small>  \n"
                     f"> {text[:300]}{'…' if len(text) > 300 else ''}")
    return "\n\n".join(lines) or "（无）"


def ask(q, history):
    q = (q or "").strip()
    if not q:
        yield history, "", None, gr.update()
        return
    qid = uuid.uuid4().hex[:8]
    t0 = time.time()
    hits = retriever.search(q)
    cov = retriever.coverage(q, hits)
    history = history + [{"role": "user", "content": q}, {"role": "assistant", "content": ""}]
    for piece in answer_stream(q, hits, cov):
        history[-1]["content"] += piece
        yield history, "", qid, gr.update(value=sources_md(hits, set()))
    ans = history[-1]["content"]
    cited = {int(x) for x in re.findall(r"\[(\d{1,2})\]", ans) if 1 <= int(x) <= len(hits)}
    log({"id": qid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "q": q, "answer": ans,
         "hits": [h["id"] for h in hits], "cited": sorted(cited), "coverage": round(cov, 2),
         "latency": round(time.time() - t0, 2), "mode": retriever.mode, "model": config.LLM_MODEL})
    yield history, "", qid, gr.update(value=sources_md(hits, cited))


def feedback(qid, good, note):
    if not qid:
        return "先提一个问题再反馈"
    log({"id": qid, "feedback": "good" if good else "bad", "note": note or ""})
    return "已记录，谢谢！"


with gr.Blocks(title="HISIRLab 课题组知识库助手") as demo:
    gr.Markdown("# HISIRLab 课题组知识库助手")
    gr.Markdown(NOTICE)
    gr.Markdown(f"<small>检索：{retriever.mode} · 生成：{config.LLM_MODEL or '未配置'} · 语料 {len(retriever.chunks)} 段</small>")
    qid = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(height=460, label="问答")
            box = gr.Textbox(placeholder="例如：家目录满了怎么办", label="你的问题", lines=1)
            with gr.Row():
                send = gr.Button("提问", variant="primary")
                clear = gr.Button("清空")
            gr.Examples(EXAMPLES, inputs=box)
            with gr.Row():
                up = gr.Button("👍 有帮助")
                down = gr.Button("👎 不对 / 没用")
            note = gr.Textbox(label="补充说明（可选，例如正确答案是什么）", lines=1)
            fb = gr.Markdown()
        with gr.Column(scale=2):
            gr.Markdown("### 出处")
            src = gr.Markdown("提问后这里显示检索到的段落")
    send.click(ask, [box, chat], [chat, box, qid, src])
    box.submit(ask, [box, chat], [chat, box, qid, src])
    clear.click(lambda: ([], None, "提问后这里显示检索到的段落", ""), None, [chat, qid, src, fb])
    up.click(lambda i, n: feedback(i, True, n), [qid, note], fb)
    down.click(lambda i, n: feedback(i, False, n), [qid, note], fb)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    demo.queue().launch(server_name=a.host, server_port=a.port)
