"""试用统计：读网页版日志，只输出汇总数字，不打印提问内容。

  python eval/usage_stats.py qa.jsonl                          # 汇总
  python eval/usage_stats.py qa.jsonl --devices                # 列出每台设备的题数和时间，用来认出自己
  python eval/usage_stats.py qa.jsonl --drop 编号1,编号2       # 去掉自己的设备（也可以写账号名）
  python eval/usage_stats.py qa.jsonl --split 2027-01-05       # 按日期分两段，比较改进前后
  python eval/usage_stats.py qa.jsonl --export 复核表.csv      # 导出逐题复核表（含提问原文，只留在本机）
  python eval/usage_stats.py qa.jsonl --review 复核表.csv      # 填好"判定"后统计正确率和失败原因

设备编号只能近似人数：同一人换设备会多算，清空浏览器或用无痕窗口也会多算，几人合用一台会少算。
2026-12-26 之前的日志没有设备编号，无法算人数。
"""
import argparse
import collections
import csv
import io
import json
import re
import statistics
import sys
from pathlib import Path

# 与 kbqa/websearch.py 的 MISSED 相同；这里不导入，方便单独拷到别处运行
MISSED = re.compile("(没有|未)(找到|直接|相关|查到)(?!.{0,3}统一)")
COLS = ["编号", "时间", "设备", "提问", "回答", "拒答", "联网补充", "反馈", "补充说明", "判定", "失败原因"]
VERDICTS = {"对": 1.0, "部分对": 0.5, "错": 0.0}


def load(path):
    """合并提问和反馈；同一题多次反馈取最后一次。"""
    qs, fbs = {}, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        (fbs if "feedback" in r else qs)[r["id"]] = r
    for i, r in qs.items():
        fb = fbs.get(i, {})
        r["fb"], r["note"] = fb.get("feedback", ""), fb.get("note", "")
        r["missed"] = bool(MISSED.search((r.get("answer") or "")[:60]))
        web = r.get("web") or {}
        r["web_ok"] = bool(web) and "error" not in web
    return sorted(qs.values(), key=lambda r: r["time"])


def pct(a, b):
    return f"{a}/{b}（{a / b:.0%}）" if b else "无数据"


def summary(rows):
    ok = [r for r in rows if "error" not in r]
    days = collections.defaultdict(set)
    for r in rows:
        if r.get("visitor"):
            days[r["visitor"]].add(r["time"][:10])
    good, bad = (sum(r["fb"] == x for r in rows) for x in ("good", "bad"))
    miss = [r for r in ok if r["missed"]]
    lat = [r["latency"] for r in ok if r.get("latency") is not None and not r.get("web")]
    no_id = sum(not r.get("visitor") for r in rows)
    out = [("时间", f"{rows[0]['time'][:10]} 至 {rows[-1]['time'][:10]}，有提问的 {len({r['time'][:10] for r in rows})} 天"),
           ("提问数", len(rows)),
           ("设备数（近似人数）", f"{len(days)}" + (f"，另有 {no_id} 题没有设备编号" if no_id else "")),
           ("用过 2 天以上的设备", pct(sum(len(d) > 1 for d in days.values()), len(days))),
           ("本地资料答出", pct(len(ok) - len(miss), len(ok))),
           ("没答出、转联网补充", pct(sum(r["web_ok"] for r in miss), len(miss))),
           ("接口出错", pct(len(rows) - len(ok), len(rows))),
           ("点了反馈的题", pct(good + bad, len(rows))),
           ("反馈里点“有帮助”", pct(good, good + bad)),
           ("完整回答用时中位数（不含联网的题）", f"{statistics.median(lat):.1f} 秒" if lat else "无数据"),
           ("语料段数", "、".join(map(str, sorted({r["corpus"] for r in rows if r.get("corpus")}))) or "未记录")]
    return out


def show(title, rows):
    print(f"\n## {title}\n")
    if not rows:
        return print("没有提问")
    print("| 项目 | 数值 |\n|---|---|")
    for k, v in summary(rows):
        print(f"| {k} | {v} |")


def export(rows, path):
    if Path(path).exists():
        sys.exit(f"{path} 已存在，可能已填过判定，不覆盖；请换个文件名")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            cells = [r["id"], r["time"], r.get("visitor") or "", r["q"], r.get("answer") or r.get("error", ""),
                     "是" if r["missed"] else "", "是" if r["web_ok"] else "",
                     {"good": "有帮助", "bad": "没用"}.get(r["fb"], ""), r["note"], "", ""]
            # 提问是外部输入，开头是 = + - @ 时加单引号，防止被 Excel 当成公式执行
            w.writerow(["'" + c if str(c)[:1] in ("=", "+", "-", "@") else c for c in cells])
    print(f"已导出 {len(rows)} 题到 {path}。“判定”填 对 / 部分对 / 错；资料里没有且拒答的算对。")


def review(rows, path):
    ids = {r["id"] for r in rows}
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # 中文版 Excel 另存为 CSV 时用 GBK
        text = raw.decode("gb18030")
    table = [r for r in csv.DictReader(io.StringIO(text, newline="")) if r["编号"] in ids]
    bad = [r["编号"] for r in table if r["判定"].strip() and r["判定"].strip() not in VERDICTS]
    if bad:
        sys.exit(f"判定只能填 {' / '.join(VERDICTS)}，这些题不对：{', '.join(bad)}")
    done = [r for r in table if r["判定"].strip()]
    print(f"\n## 人工复核\n\n已判 {len(done)}/{len(rows)} 题")
    if done:
        n = collections.Counter(r["判定"].strip() for r in done)
        score = sum(VERDICTS[k] * v for k, v in n.items())
        print(f"正确率 {score / len(done):.0%}（对 {n['对']}，部分对 {n['部分对']} 按 0.5 计，错 {n['错']}）")
        why = collections.Counter(r["失败原因"].strip() or "未填" for r in done if r["判定"].strip() != "对")
        if why:
            print("失败原因：" + "，".join(f"{k} {v}" for k, v in why.most_common()))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--since", default="", help="只统计这天及之后，如 2026-12-28")
    ap.add_argument("--drop", default="", help="去掉的设备编号或账号，逗号分隔")
    ap.add_argument("--split", default="", help="从这天起算第二段")
    ap.add_argument("--devices", action="store_true")
    ap.add_argument("--export")
    ap.add_argument("--review")
    a = ap.parse_args()
    drop = {x.strip() for x in a.drop.split(",") if x.strip()}
    rows = [r for r in load(a.log) if r["time"] >= a.since and not drop & {r.get("visitor"), r.get("user")}]
    if not rows:
        sys.exit("没有符合条件的提问")
    if a.devices:
        by = collections.defaultdict(list)
        for r in rows:
            by[r.get("visitor") or "无编号", r.get("user", "")].append(r["time"])
        print("| 设备 | 账号 | 题数 | 第一次 | 最后一次 |\n|---|---|---|---|---|")
        for (v, u), t in sorted(by.items(), key=lambda x: x[1][0]):
            print(f"| {v} | {u} | {len(t)} | {t[0][:16]} | {t[-1][:16]} |")
    if a.split:
        show(f"{a.split} 之前", [r for r in rows if r["time"] < a.split])
        show(f"{a.split} 起", [r for r in rows if r["time"] >= a.split])
    else:
        show("使用汇总", rows)
    if a.export:
        export(rows, a.export)
    if a.review:
        review(rows, a.review)


if __name__ == "__main__":
    main()
