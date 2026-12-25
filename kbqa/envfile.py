"""启动时读取项目根目录的 .env。只由 ask.py 和 web.py 调用，评测脚本不读，避免改变实验配置。"""
import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load(path=ENV_FILE):
    """返回是否已载入。

    - 外部已设置接口地址时整份跳过，避免把 .env 里的密钥发到别的接口
    - KBQA_API_KEY 没填时也跳过，此时和以前一样只做检索
    - 其他已有的 KBQA_* 环境变量优先于 .env
    """
    if os.getenv("KBQA_BASE_URL") or os.getenv("KBQA_EMB_BASE_URL") or not path.is_file():
        return False
    vals = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        k, sep, v = line.strip().partition("=")
        k, v = k.strip(), v.strip().strip("\"'")
        if sep and k.startswith("KBQA_") and v:
            vals[k] = v
    if not vals.get("KBQA_API_KEY"):
        return False
    for k, v in vals.items():
        os.environ.setdefault(k, v)
    return True
