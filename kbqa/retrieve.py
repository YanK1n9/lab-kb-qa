"""检索：BM25（无第三方依赖）+ 可选向量检索，用 RRF 融合。

分词：英文 / 命令 / 路径整体保留（如 cuda_visible_devices、/mnt/disk9t），
同时拆出子词；中文用单字 + 相邻二字。命令名这类精确词主要靠 BM25 命中。
"""
import hashlib
import json
import math
import re
from collections import Counter

import numpy as np

from . import config
from .ingest import load_chunks
from .sanitize import sanitize

ASCII = re.compile(r"[a-z0-9_./\-:=]+")
CJK = re.compile(r"[一-鿿]+")
# 提问里的套话，不算关键词
STOP = set("的了吗呢吧啊是在有和我你要该能会把被就都也还么什怎如何哪")
STOP_BIGRAMS = {"怎么", "什么", "如何", "哪里", "哪个", "可以", "应该", "需要", "是否", "为什", "么办", "怎样", "请问", "一下"}


def tokenize(text: str):
    text = text.lower()
    toks = []
    for w in ASCII.findall(text):
        w = w.strip("./-:=")
        if len(w) < 2:
            continue
        toks.append(w)
        subs = [s for s in re.split(r"[_./\-:=]", w) if len(s) >= 2]
        if len(subs) > 1:
            toks += subs
    for run in CJK.findall(text):
        toks += [c for c in run if c not in STOP]
        toks += [run[i:i + 2] for i in range(len(run) - 1) if run[i:i + 2] not in STOP_BIGRAMS]
    return toks


def keywords(query: str):
    """用于拒答判断的关键词：英文词 + 中文二字词。"""
    return {t for t in tokenize(query) if len(t) >= 2}


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / max(len(docs), 1)
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q):
        out = np.zeros(len(self.tfs))
        for i, (tf, L) in enumerate(zip(self.tfs, self.lens)):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[i] = s
        return out


def _embed(texts):
    from openai import OpenAI
    if not config.is_local(config.EMB_BASE_URL):
        texts = [sanitize(t) for t in texts]
    client = OpenAI(base_url=config.EMB_BASE_URL, api_key=config.EMB_API_KEY)
    out = []
    for i in range(0, len(texts), 32):
        resp = client.embeddings.create(model=config.EMB_MODEL, input=texts[i:i + 32], encoding_format="float")
        out += [d.embedding for d in resp.data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _rerank(query, docs):
    """调用 vLLM /rerank，返回按相关度从高到低的 (下标, 分数)。"""
    import json
    import urllib.request
    req = urllib.request.Request(
        config.RERANK_BASE_URL.rstrip("/") + "/rerank",
        data=json.dumps({"model": config.RERANK_MODEL, "query": query, "documents": docs}).encode(),
        headers={"Authorization": f"Bearer {config.EMB_API_KEY}", "Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 内网/隧道地址不走代理
    with opener.open(req, timeout=60) as r:
        res = json.load(r)["results"]
    return [(d["index"], d["relevance_score"]) for d in res]


class Retriever:
    def __init__(self):
        self.chunks = load_chunks()
        self.docs = [c["section"] + "\n" + c["text"] for c in self.chunks]
        self.bm25 = BM25([tokenize(d) for d in self.docs])
        self.vecs = None
        self.retrieval = config.RETRIEVAL_MODE
        if self.retrieval != "bm25" and config.EMB_BASE_URL and config.EMB_MODEL:
            # 文件名带内容指纹：语料改了但段数没变时，不会误用旧向量
            digest = hashlib.md5("\0".join(self.docs).encode()).hexdigest()[:8]
            cache = config.INDEX_DIR / f"vectors_{config.EMB_MODEL.replace('/', '_')}_{digest}.npy"
            if cache.exists():
                self.vecs = np.load(cache)
            else:
                self.vecs = _embed(self.docs)
                np.save(cache, self.vecs)

    @property
    def mode(self):
        if self.vecs is None:
            return "仅 BM25" + (" + 重排" if config.RERANK_BASE_URL else "")
        m = "仅向量" if self.retrieval == "vector" else "混合（BM25 + 向量）"
        return m + (" + 重排" if config.RERANK_BASE_URL else "")

    def search(self, query, k=config.TOP_K):
        bm = self.bm25.scores(tokenize(query))
        rankings = []
        if self.vecs is None or self.retrieval != "vector":
            rankings.append(np.argsort(-bm))
        if self.vecs is not None:
            rankings.append(np.argsort(-(self.vecs @ _embed([query])[0])))
        # RRF 融合
        fused = Counter()
        for r in rankings:
            for rank, i in enumerate(r):
                fused[int(i)] += 1 / (60 + rank)
        if config.RERANK_BASE_URL:
            pool = [i for i, _ in fused.most_common(max(k, config.RERANK_POOL))]
            order = _rerank(query, [self.docs[i][:2000] for i in pool])
            top = [(pool[j], s) for j, s in order[:k]]
        else:
            top = fused.most_common(k)
        hits = []
        for i, s in top:
            c = dict(self.chunks[i], score=round(float(s), 4), bm25=round(float(bm[i]), 2))
            hits.append(c)
        return hits

    def coverage(self, query, hits):
        """问题关键词在前几条结果中出现的比例，作为拒答信号（0–1）。"""
        kw = keywords(query)
        if not kw or not hits:
            return 0.0
        found = set(tokenize(" ".join(h["section"] + "\n" + h["text"] for h in hits[:3])))
        return len(kw & found) / len(kw)
