"""所有可调参数集中在这里；模型相关的从环境变量读，便于以后切到组内 vLLM。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent

# 服务器手册 + corpus/ 下的分层语料（public/ 为公开资料）
CORPUS = [p for p in [REPO / "HISIRLab服务器使用规范.md"] if p.exists()] + sorted((ROOT / "corpus").rglob("*.md"))
# 公开版仓库不含组内手册和学院集群手册，此时只用 corpus/ 下的公开语料

# 文件名命中这些规则的不进索引
EXCLUDE_PATTERNS = [r"密码", r"password", r"secret", r"credential", r"\.env"]

INDEX_DIR = ROOT / "index"
MAX_CHUNK_CHARS = 900

TOP_K = 5
# 问题里的关键词在最相关段落中出现的比例低于此值时拒答（M2 用测试集校准）
MIN_COVERAGE = float(os.getenv("KBQA_MIN_COVERAGE", "0.25"))

# 生成：OpenAI 兼容接口（组内 vLLM 或云端 API）。不设置则只做检索。
LLM_BASE_URL = os.getenv("KBQA_BASE_URL", "")
# 可填多个，用逗号分隔：前一个额度用完（HTTP 402）时自动换下一个
LLM_MODELS = [m.strip() for m in os.getenv("KBQA_MODEL", "").split(",") if m.strip()]
LLM_MODEL = LLM_MODELS[0] if LLM_MODELS else ""
# 联网补充单独用的模型（可选，同样可填多个）：不是每个模型都支持联网搜索，不支持的会不搜索却说"已搜索"。不填则与上面相同
WEB_MODELS = [m.strip() for m in os.getenv("KBQA_WEB_MODEL", "").split(",") if m.strip()]
WEB_MODEL = WEB_MODELS[0] if WEB_MODELS else ""
LLM_API_KEY = os.getenv("KBQA_API_KEY", "EMPTY")
# 云端模型的思考开关：设为 disabled 时随请求发送 {"thinking": {"type": "disabled"}}（hy4-flash 实测有效）
LLM_THINKING = os.getenv("KBQA_THINKING", "")
# 联网补充：lite（轻量版）或 standard（标准版），不设则不联网。需先在云端控制台开通
WEB_SEARCH = os.getenv("KBQA_WEB_SEARCH", "")
# 外校问题检查，设为 0 关闭（只用于对比实验）
SCHOOL_CHECK = os.getenv("KBQA_SCHOOL_CHECK", "1") != "0"

# 向量检索：OpenAI 兼容的 /embeddings 接口（如 vLLM 部署的 bge-m3）。不设置则只用 BM25。
EMB_BASE_URL = os.getenv("KBQA_EMB_BASE_URL", "")
EMB_MODEL = os.getenv("KBQA_EMB_MODEL", "")
# 没单独填密钥、且与生成用同一个接口时，复用生成的密钥
EMB_API_KEY = os.getenv("KBQA_EMB_API_KEY") or (LLM_API_KEY if EMB_BASE_URL == LLM_BASE_URL else "EMPTY")
# 检索方式：hybrid（默认，有向量时 BM25+向量）、bm25、vector
RETRIEVAL_MODE = os.getenv("KBQA_RETRIEVAL", "hybrid")
# 重排（可选）：先取前 RERANK_POOL 条候选，再用交叉编码器重排取前 TOP_K；接口为 vLLM 的 /rerank
RERANK_BASE_URL = os.getenv("KBQA_RERANK_BASE_URL", "")
RERANK_MODEL = os.getenv("KBQA_RERANK_MODEL", "bge-reranker")
RERANK_POOL = int(os.getenv("KBQA_RERANK_POOL", "20"))


def is_local(url: str) -> bool:
    """发往组内服务器或本机的才算本地；其余一律先脱敏。"""
    host = url.split("//")[-1].split("/")[0].split(":")[0]
    import ipaddress
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False
