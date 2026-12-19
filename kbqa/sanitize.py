"""脱敏：发往组外接口（云端 API）之前替换内网信息。组内部署时原文不出组，不需要替换。

检查清单（新增语料时过一遍）：
- [ ] 文件名不含密码 / 密钥类字样（否则由 config.EXCLUDE_PATTERNS 排除）
- [ ] 正文没有明文密码、token、私钥
- [ ] 内网 IP 已被下面的规则覆盖
- [ ] 个人账号名是否需要替换（M1 的手册里只有占位符 <用户名>）
"""
import re

RULES = [
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<内网IP>"),
    (re.compile(r"(?i)(password|passwd|token|secret)\s*[:=]\s*\S+"), r"\1=<已隐去>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "<私钥已隐去>"),
]


def sanitize(text: str) -> str:
    for pat, repl in RULES:
        text = pat.sub(repl, text)
    return text
