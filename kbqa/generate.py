"""生成：只依据检索内容回答，标出处；关键词覆盖率过低时不调模型，直接拒答。"""
from . import config
from .sanitize import sanitize
from .scope import out_of_scope

REFUSAL = "手册里没有找到相关内容，建议直接问管理员。"

SYSTEM = """你是课题组服务器问答助手。只能依据下面编号的资料回答，规则：
1. 资料里没有的内容，回答"手册里没有找到相关内容"，不要猜。
2. 每个结论后用 [编号] 标出处，例如 [2]。
3. 命令、路径、参数原样照抄资料，不要改写。
4. 回答简短，先给结论或命令，再补必要说明。"""
if config.SCHOOL_CHECK:
    SYSTEM += """
5. 资料只适用于上海科技大学。问题问的是别的学校的规定、待遇或招生时，回答"手册里没有找到相关内容"，不要用本校的规定代答。"""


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
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        extra_body=extra_body(scrub),
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"资料：\n{build_context(hits, scrub)}\n\n问题：{sanitize(query) if scrub else query}"},
        ],
    )
    text = resp.choices[0].message.content.strip()
    return {"answer": text, "refused": "没有找到相关内容" in text, "reason": "已脱敏后发往组外接口" if scrub else ""}


def answer_stream(query, hits, coverage):
    """流式版本，逐段产出回答文本；拒答或未配置模型时一次性产出。供网页版使用。"""
    stop = gate(query, hits, coverage)
    if stop:
        yield stop[0]
        return
    if not (config.LLM_BASE_URL and config.LLM_MODEL):
        yield "（未配置生成模型，只显示检索结果）"
        return
    from openai import OpenAI
    scrub = not config.is_local(config.LLM_BASE_URL)
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    stream = client.chat.completions.create(
        model=config.LLM_MODEL, temperature=0, stream=True,
        max_tokens=2048 if scrub else 512,  # 云端模型可能先输出思考内容，上限要留够
        extra_body=extra_body(scrub),
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"资料：\n{build_context(hits, scrub)}\n\n问题：{sanitize(query) if scrub else query}"},
        ],
    )
    for ev in stream:
        if ev.choices and ev.choices[0].delta.content:
            yield ev.choices[0].delta.content
