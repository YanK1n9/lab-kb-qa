"""网页版问答（Gradio）。

  python web.py                 # 默认 http://127.0.0.1:7860
  python web.py --host 0.0.0.0  # 让局域网内其他人访问
环境变量与命令行版相同：KBQA_BASE_URL / KBQA_MODEL / KBQA_API_KEY（生成），
KBQA_EMB_*（向量），KBQA_RERANK_BASE_URL（重排，可选），KBQA_MIN_COVERAGE（拒答阈值，8B 建议设 0）。
每次提问和反馈写入 logs/qa.jsonl，用 eval/usage_stats.py 汇总。
试用时大家共用一个账号，所以另记一个匿名设备编号（随机生成，存在对方浏览器里），只用来数人数。

上云时的访问控制与费用保护（都用环境变量，不写进代码）：
  KBQA_WEB_AUTH      登录账号，格式 "用户1:密码1;用户2:密码2"；不设则不需要登录（只建议在本机用）
  KBQA_DAILY_LIMIT   每个账号每天最多提问次数，默认 30
  KBQA_WEB_SEARCH    联网补充，lite 或 standard；不设则不联网
  KBQA_WEB_DAILY     全站每天最多联网次数，默认 100
  KBQA_DAILY_TOTAL   全站每天最多提问次数，默认 300，超过后当天停止调用模型接口
"""
import collections
import os
import argparse
import json
import re
import time
import uuid

import gradio as gr

from kbqa import envfile

envfile.load()  # 要在导入 config 之前

from kbqa import config
from kbqa import websearch
from kbqa.generate import SCOPE_HINT, answer_stream, gate
from kbqa.retrieve import Retriever

LOG = config.ROOT / "logs" / "qa.jsonl"
retriever = Retriever()
AUTH = [tuple(x.split(":", 1)) for x in os.getenv("KBQA_WEB_AUTH", "").split(";") if ":" in x]
DAILY_LIMIT = int(os.getenv("KBQA_DAILY_LIMIT", "30"))
DAILY_TOTAL = int(os.getenv("KBQA_DAILY_TOTAL", "300"))
WEB_DAILY = int(os.getenv("KBQA_WEB_DAILY", "100"))
usage = collections.Counter()  # (日期, 用户) -> 次数；进程重启清零


def over_quota(user):
    day = time.strftime("%Y-%m-%d")
    if usage[(day, "*")] >= DAILY_TOTAL:
        return "今天全站提问次数已达上限，明天再来。"
    if usage[(day, user)] >= DAILY_LIMIT:
        return f"你今天已提问 {DAILY_LIMIT} 次，达到上限，明天再来。"
    usage[(day, "*")] += 1
    usage[(day, user)] += 1
    return ""


def web_quota():
    """占用一次当天的联网额度；用完返回 False。"""
    key = (time.strftime("%Y-%m-%d"), "web")
    if usage[key] >= WEB_DAILY:
        return False
    usage[key] += 1
    return True


NOTICE = ("本助手只根据课题组手册、学院与学校公开资料回答，每句结论后的 [编号] 对应下方出处。"
          + ("勾选联网后，本地资料答不出的问题会再上网搜一次，网上内容单独标注，请自行核实。" if websearch.enabled() else "") +
          "**提问和反馈会被记录**，用于改进效果；另用随机设备编号统计使用人数，不含身份信息。请勿输入密码等敏感信息。")
EXAMPLES = [x for x in os.getenv("KBQA_EXAMPLES", "").split("|") if x] or [
    "家目录满了怎么办", "怎么用 sbatch 提交 GPU 任务", "报销找谁",
    "研究生一定要当助教吗", "读博每个月大概能拿多少钱", "组会多久开一次"]


def log(rec, user, visitor):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "user": user, "visitor": visitor, **rec}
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


def who(request):
    return (request.username if request else None) or (request.client.host if request and request.client else "anon")


def ask(q, history, use_web, visitor, request: gr.Request):
    q = (q or "").strip()
    if not q:
        yield history, "", None, gr.update()
        return
    user = who(request)
    msg = over_quota(user)
    if msg:
        yield history + [{"role": "user", "content": q}, {"role": "assistant", "content": msg}], "", None, gr.update()
        return
    qid = uuid.uuid4().hex[:8]
    t0 = time.time()
    hits = retriever.search(q)
    cov = retriever.coverage(q, hits)
    history = history + [{"role": "user", "content": q}, {"role": "assistant", "content": ""}]
    gated = gate(q, hits, cov) is not None
    try:
        for piece in answer_stream(q, hits, cov, hint=not (use_web and websearch.enabled())):
            history[-1]["content"] += piece
            yield history, "", qid, gr.update(value=sources_md(hits, set()))
    except Exception as e:  # 模型接口出错时给出提示，右侧仍显示检索到的段落
        log({"id": qid, "q": q, "error": f"{type(e).__name__} {getattr(e, 'status_code', '')}".strip()}, user, visitor)
        history[-1]["content"] += "\n\n回答服务暂时不可用，请稍后再试；右侧是检索到的相关资料，可以先参考。"
        yield history, "", qid, gr.update(value=sources_md(hits, set()))
        return
    ans = history[-1]["content"]
    cited = {int(x) for x in re.findall(r"\[(\d{1,2})\]", ans) if 1 <= int(x) <= len(hits)}
    web = None
    if use_web and websearch.should_search(q, ans, gated):
        base = ans + "\n\n---\n**🌐 联网补充**（来自网页，未经核实）\n\n"
        if web_quota():
            history[-1]["content"] = base + "正在搜索……"
            yield history, "", qid, gr.update(value=sources_md(hits, cited))
            try:
                web = websearch.web_answer(q, ans)
                extra = websearch.format_answer(web)
            except Exception as e:  # 联网失败不影响本地回答
                web, extra = {"error": type(e).__name__}, "联网搜索暂时不可用。"
        else:
            extra = "今天的联网次数已用完。"
        history[-1]["content"] = base + extra
    elif use_web and websearch.enabled() and not gated and "没有找到相关内容" in ans and len(ans) < 40:
        history[-1]["content"] += SCOPE_HINT
    log({"id": qid, "q": q, "answer": ans,
         "hits": [h["id"] for h in hits], "cited": sorted(cited), "coverage": round(cov, 2),
         "latency": round(time.time() - t0, 2), "mode": retriever.mode, "model": config.LLM_MODEL,
         "corpus": len(retriever.chunks), "web": web}, user, visitor)
    yield history, "", qid, gr.update(value=sources_md(hits, cited))


def feedback(qid, good, note, visitor, request):
    if not qid:
        return "先提一个问题再反馈", note
    log({"id": qid, "feedback": "good" if good else "bad", "note": note or ""}, who(request), visitor)
    return "已记录，谢谢！", ""  # 清空补充说明，避免带到下一题


def feedback_good(qid, note, visitor, request: gr.Request):
    return feedback(qid, True, note, visitor, request)


def feedback_bad(qid, note, visitor, request: gr.Request):
    return feedback(qid, False, note, visitor, request)


with gr.Blocks(title="HISIRLab 课题组知识库助手") as demo:
    gr.Markdown("# HISIRLab 课题组知识库助手")
    gr.Markdown(NOTICE)
    gr.Markdown(f"<small>检索：{retriever.mode} · 生成：{config.LLM_MODEL or '未配置'} · 语料 {len(retriever.chunks)} 段</small>")
    qid = gr.State(None)
    # secret 固定，重启服务后仍能认出同一台设备；这里只有随机编号，不需要保密
    visitor = gr.BrowserState(None, storage_key="kbqa_visitor", secret="kbqa-visitor")
    demo.load(lambda v: v or uuid.uuid4().hex[:8], visitor, visitor)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(height=460, label="问答")
            box = gr.Textbox(placeholder="例如：家目录满了怎么办", label="你的问题", lines=1)
            use_web = gr.Checkbox(value=True, label="本地资料答不出时联网搜索", visible=websearch.enabled())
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
    send.click(ask, [box, chat, use_web, visitor], [chat, box, qid, src])
    box.submit(ask, [box, chat, use_web, visitor], [chat, box, qid, src])
    for ev in (send.click, box.submit):  # 提新问题时清掉上一题的补充说明和"已记录"提示
        ev(lambda: ("", ""), None, [note, fb], show_progress="hidden")
    clear.click(lambda: ([], None, "提问后这里显示检索到的段落", ""), None, [chat, qid, src, fb])
    up.click(feedback_good, [qid, note, visitor], [fb, note])
    down.click(feedback_bad, [qid, note, visitor], [fb, note])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.host != "127.0.0.1" and not AUTH:
        print("警告：对外监听但没有设置 KBQA_WEB_AUTH，任何人都能访问并消耗模型额度")
    demo.queue(default_concurrency_limit=4).launch(server_name=a.host, server_port=a.port,
                                                   auth=AUTH or None, auth_message="课题组知识库助手：请用分配的账号登录")
