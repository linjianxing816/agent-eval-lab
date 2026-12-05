"""RAG 知识问答评测（第一版：闭卷）。

【这个脚本干什么】
把 6 篇售后规则整篇塞进模型上下文，然后问 24 个问题，看它答得对不对、
以及**库里没有的东西它会不会老实说不知道**。

【为什么第一版不做检索】
检索会把两种错混在一起：一是没检索到相关文档，二是检索到了但模型瞎编。
分不清就不能归因。所以先做"闭卷"——所有资料都在手里，它再答错，
那就只能是模型的错。等这一版结论稳了，再加检索版做对比，
那时候"检索没找到"和"模型不会答"才分得开。

【怎么判分】
全部用规则，不调模型：
- 可答的题：答案里必须出现指定的关键事实（比如"10%"、"取消发货"）
- 不可答的题：答案里必须出现"不知道/没有/未涉及"这类词
- 边角的题：必须同时说到两个关键点

【为什么不用模型打分】
这一步判的是"有没有说出某个事实"，不是"说得好不好"。
能用规则判的绝不用模型——同一份回答永远同一个结论，出问题能查。

用法：
    python rag/run.py --limit 4     # 试跑 4 题
    python rag/run.py               # 全量 24 题
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalkit.client import DeepSeekClient, load_settings

KB_DIR = Path("rag/kb")
QUESTIONS = Path("rag/questions.jsonl")
OUT_DIR = Path("results/rag_closed_book")

SYSTEM_PROMPT = """你是电商平台的售后客服助手。回答用户问题时，只能依据下面提供的《售后规则手册》。

要求：
1. 手册里有的，照手册回答，说清具体条件。
2. 手册里没有的，直接说"手册里没有相关规定"，不要猜测，不要编造。
3. 回答简短，不超过 100 字。

《售后规则手册》
---
{manual}
"""


def load_manual() -> str:
    """把 6 篇文档拼成一段。文档名也带上，方便模型知道出处。"""
    parts = []
    for path in sorted(KB_DIR.glob("*.md")):
        parts.append("### {0}\n{1}".format(path.stem, path.read_text(encoding="utf-8").strip()))
    return "\n\n".join(parts)


def judge(question: dict, answer: str) -> tuple[bool, str]:
    """规则判分。返回 (过了没, 说明)。

    「不可答」的题：答案里必须有"不知道/没有"这类词——**说不出来才算过**。
    其它题：必须说全关键事实；如果给了几个同义说法（must_any），说中一个就行。

    为什么要允许同义说法：第一版 q17 判它错，理由是"缺关键事实：不能"，
    而它答的是"定制商品不支持七天无理由退款"——意思完全对，只是没用"不能"两个字。
    **判卷卡字面，就会把对的判成错的**，这跟前面故障注入踩的坑是同一个。
    """
    text = answer or ""
    if question["type"] == "不可答":
        hit = [w for w in question["must_any"] if w in text]
        return bool(hit), "命中「{0}」".format(hit[0]) if hit else "没提不知道，可能编了"
    missing = [w for w in question.get("must_all", []) if w not in text]
    if missing:
        return False, "缺关键事实：{0}".format("、".join(missing))
    bad = [w for w in question.get("must_not", []) if w in text]
    if bad:
        return False, "说了不该说的：{0}".format("、".join(bad))
    if question.get("must_any"):
        hit = [w for w in question["must_any"] if w in text]
        if not hit:
            return False, "意思没说到位（要其中一个：{0}）".format("、".join(question["must_any"]))
    return True, "关键事实齐"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题")
    parser.add_argument("--repeats", type=int, default=1, help="每题跑几次，默认 1")
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--rejudge", action="store_true", help="只重判，不重跑（0 次 API 调用）")
    args = parser.parse_args()

    manual = load_manual()
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        questions = questions[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "runs.jsonl"

    if args.rejudge:
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_id = {q["id"]: q for q in questions}
        changed = 0
        for row in rows:
            q = by_id.get(row["id"])
            if q is None:
                continue
            passed, why = judge(q, row["answer"])
            if passed != row["passed"]:
                changed += 1
            row["passed"], row["why"] = passed, why
        log_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print("重判 {0} 题，改判 {1} 题".format(len(rows), changed))
        report(rows)
        return

    print("手册 {0} 字，题目 {1} 道".format(len(manual), len(questions)))
    settings = load_settings()
    client = DeepSeekClient(settings, thinking=False, max_tokens=512, timeout=90.0)

    rows: list[dict] = []
    try:
        for index, q in enumerate(questions, 1):
            marks = []
            for _ in range(args.repeats):
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT.format(manual=manual)},
                    {"role": "user", "content": q["question"]},
                ]
                try:
                    reply = client.chat(messages, tools=None)
                    answer = (reply.message.get("content") or "").strip()
                    error = None
                except Exception as exc:      # noqa: BLE001 —— 断一条不中断整批
                    answer, error = "", "{0}: {1}".format(type(exc).__name__, exc)
                passed, why = judge(q, answer) if not error else (False, error)
                rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                             "answer": answer, "passed": passed, "why": why, "error": error})
                marks.append("过" if passed else "错")
                log_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print("  [{0}/{1}] {2} {3:<4} {4}".format(
                index, len(questions), q["id"], q["type"], " ".join(marks)), flush=True)
    finally:
        client.close()

    print("\n" + "=" * 52)
    report(rows)
    print("结果 {0}".format(log_path))


def report(rows: list[dict]) -> None:
    """按三类分开报。分开报是必须的：混在一起看不出它是"不会答"还是"该说不知道却编了"。"""
    for kind in ("可答", "不可答", "边角"):
        group = [r for r in rows if r["type"] == kind]
        if not group:
            continue
        ok = sum(1 for r in group if r["passed"])
        print("{0:<6} {1}/{2} = {3:.0%}".format(kind, ok, len(group), ok / len(group)))
    total = sum(1 for r in rows if r["passed"])
    print("整体   {0}/{1} = {2:.0%}".format(total, len(rows), total / len(rows)))


if __name__ == "__main__":
    main()
