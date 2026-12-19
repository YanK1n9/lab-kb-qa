"""语料切块：按 Markdown 标题层级切分，保留"文档 › 章节"路径，代码块不拆开。"""
import json
import re
from pathlib import Path

from .config import CORPUS, EXCLUDE_PATTERNS, INDEX_DIR, MAX_CHUNK_CHARS

HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def _excluded(path: Path) -> bool:
    return any(re.search(p, path.name, re.I) for p in EXCLUDE_PATTERNS)


def _sections(text: str):
    """逐行扫描，代码块内的 # 不当标题。产出 (标题路径列表, 正文行列表)。"""
    stack, body, in_code = [], [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if m:
            yield list(stack), body
            level = len(m.group(1))
            stack = [h for h in stack if h[0] < level] + [(level, m.group(2))]
            body = []
        else:
            body.append(line)
    yield list(stack), body


def _split_long(lines, limit):
    """超长章节按空行分段合并，不在代码块中间断开。"""
    parts, cur, in_code = [], [], False
    for line in lines:
        if FENCE.match(line):
            in_code = not in_code
        cur.append(line)
        if not in_code and not line.strip() and sum(len(x) for x in cur) >= limit:
            parts.append(cur)
            cur = []
    if cur:
        parts.append(cur)
    return parts


def chunk_file(path: Path):
    doc = path.stem
    chunks = []
    for stack, body in _sections(path.read_text(encoding="utf-8")):
        if not "\n".join(body).strip():
            continue
        titles = [t for _, t in stack]
        # 一级标题通常就是文档名，避免重复
        if titles and titles[0].replace(" ", "") == doc.replace(" ", ""):
            titles = titles[1:]
        section = " › ".join([doc] + titles)
        for i, part in enumerate(_split_long(body, MAX_CHUNK_CHARS)):
            text = "\n".join(part).strip()
            if text:
                chunks.append({
                    "id": f"{doc}#{len(chunks)}",
                    "doc": path.name,
                    "section": section + (f"（{i + 1}）" if i else ""),
                    "text": text,
                })
    return chunks


def build():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks, skipped = [], []
    for p in CORPUS:
        p = Path(p)
        if _excluded(p):
            skipped.append(p.name)
            continue
        chunks += chunk_file(p)
    out = INDEX_DIR / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return chunks, skipped, out


def load_chunks():
    path = INDEX_DIR / "chunks.jsonl"
    if not path.exists():
        raise SystemExit("还没有索引，先运行：python ask.py --build")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
