"""生成：只依据检索内容回答，标出处；关键词覆盖率过低时不调模型，直接拒答。"""
import re

from . import config
from .sanitize import sanitize
from .scope import out_of_scope

REFUSAL = "手册里没有找到相关内容。"
# 拒答时告诉用户能问什么、可以找谁
SCOPE_HINT = ("\n\n目前能查的有：培养方案与毕业要求、学费与奖助、请假休学、报销差旅、宿舍、学院和学校各部门找谁、"
              "社团与校园生活、课题组成员与论文。更细的组内安排请问导师或师兄师姐。")

SYSTEM = """你是课题组服务器问答助手。只能依据下面编号的资料回答，规则：
1. 资料里没有的内容，回答"手册里没有找到相关内容"，不要猜。资料没写明的（如收不收费、允不允许）就说"资料没有写明"，不要由相近内容推断。
2. 每个结论后用 [编号] 标出处，例如 [2]。
3. 命令、路径、参数原样照抄资料，不要改写。
4. 回答简短，先给结论或命令，再补必要说明。
5. 问题笼统但资料里有分专业、分类型的内容时，按类别分别列出，不要因为没有统一说法就拒答。
6. 资料没有直接答案但有能帮上忙的线索时，先说明没有直接答案，再给出线索，例如相关时间、负责的部门或联系人。线索必须针对同一件事，不要拿相近的另一件事凑数。
7. 资料只适用于某类人（如教职工、某个专业或学位类型）时，先说明适用谁；和提问者的情况不符时不要直接套用。
8. 只有问课题组自己的安排时，才建议问导师或师兄师姐；学校统一的事请指向对应部门。"""
if config.SCHOOL_CHECK:
    SYSTEM += """
9. 资料只适用于上海科技大学。问题问的是别的学校的规定、待遇或招生时，回答"手册里没有找到相关内容"，不要用本校的规定代答。"""


# 只在问课题组时附加；写进通用规则会让模型对所有问题都先声明"课题组没有"（2026-12-23 实测）
ABOUT_GROUP = re.compile("课题组|我们组|咱们组|组里|组内|师兄|师姐")
GROUP_RULE = """
注意：用户问的是课题组自己的情况。资料里有课题组的内容就直接回答；只有学院或学校的内容时，先说"手册里没有找到相关内容"并点明是没有课题组的数据，再用一两句给出学院或学校的情况、写明层级，不能说成课题组的。学校计算平台、学院集群都不是课题组自己的服务器，问课题组服务器时不要用它们的方法代答。"""


def system_prompt(query):
    return SYSTEM + (GROUP_RULE if ABOUT_GROUP.search(query) else "")


def gate(query, hits, coverage):
    """不调模型就能判断的拒答，返回 (回答, 原因)；不拒答返回 None。"""
    if coverage < config.MIN_COVERAGE:
        return REFUSAL, f"关键词覆盖率 {coverage:.2f} < {config.MIN_COVERAGE}"
    school = out_of_scope(query, hits) if config.SCHOOL_CHECK else ""
    if school:
        return f"手册里没有找到相关内容：资料只覆盖上海科技大学，不含{school}的信息。", f"问的是外校：{school}"
    return None


def extra_body(scrub):
    if not scrub:  # 自部署 vLLM 上的 Qwen3 用这个参数关闭思考；云端接口不认
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"thinking": {"type": config.LLM_THINKING}} if config.LLM_THINKING else None


def create(client, web=False, **kw):
    """调用生成接口；当前模型额度用完时换下一个，并记住换过的模型。web=True 时用联网专用的模型（没配置则与生成相同）。"""
    from openai import APIStatusError
    cur, models = ("WEB_MODEL", config.WEB_MODELS) if web and config.WEB_MODELS else ("LLM_MODEL", config.LLM_MODELS)
    while True:
        used = getattr(config, cur)
        try:
            return client.chat.completions.create(model=used, **kw)
        except APIStatusError as e:
            # 从这次实际用的模型往后换：同时有多个请求时，别的请求可能已经换过了
            rest = models[models.index(used) + 1:] if used in models else []
            if e.status_code != 402 or not rest:
                raise
            if getattr(config, cur) == used:
                setattr(config, cur, rest[0])


def build_context(hits, scrub):
    parts = []
    for i, h in enumerate(hits, 1):
        text = sanitize(h["text"]) if scrub else h["text"]
        parts.append(f"[{i}] {h['section']}\n{text}")
    return "\n\n".join(parts)


def answer(query, hits, coverage):
    stop = gate(query, hits, coverage)
    if stop:
        return {"answer": stop[0], "refused": True, "reason": stop[1]}
    if not (config.LLM_BASE_URL and config.LLM_MODEL):
        return {"answer": None, "refused": False, "reason": "未配置 KBQA_BASE_URL / KBQA_MODEL，只显示检索结果"}

    from openai import OpenAI
    scrub = not config.is_local(config.LLM_BASE_URL)
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    resp = create(
        client,
        temperature=0,
        extra_body=extra_body(scrub),
        messages=[
            {"role": "system", "content": system_prompt(query)},
            {"role": "user", "content": f"资料：\n{build_context(hits, scrub)}\n\n问题：{sanitize(query) if scrub else query}"},
        ],
    )
    text = resp.choices[0].message.content.strip()
    return {"answer": text, "refused": "没有找到相关内容" in text, "reason": "已脱敏后发往组外接口" if scrub else ""}


def answer_stream(query, hits, coverage, hint=True):
    """流式版本，逐段产出回答文本；拒答或未配置模型时一次性产出。供网页版使用。"""
    stop = gate(query, hits, coverage)
    if stop:
        yield stop[0] + SCOPE_HINT
        return
    if not (config.LLM_BASE_URL and config.LLM_MODEL):
        yield "（未配置生成模型，只显示检索结果）"
        return
    from openai import OpenAI
    scrub = not config.is_local(config.LLM_BASE_URL)
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    stream = create(
        client, temperature=0, stream=True,
        max_tokens=2048 if scrub else 512,  # 云端模型可能先输出思考内容，上限要留够
        extra_body=extra_body(scrub),
        messages=[
            {"role": "system", "content": system_prompt(query)},
            {"role": "user", "content": f"资料：\n{build_context(hits, scrub)}\n\n问题：{sanitize(query) if scrub else query}"},
        ],
    )
    text = ""
    for ev in stream:
        if ev.choices and ev.choices[0].delta.content:
            text += ev.choices[0].delta.content
            yield ev.choices[0].delta.content
    if hint and "没有找到相关内容" in text and len(text) < 40:  # 只有一句拒答、没给线索时补充说明
        yield SCOPE_HINT
