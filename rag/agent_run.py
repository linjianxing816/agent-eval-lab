"""RAG 评测（检索版）：检索变成一个工具，由模型自己决定查不查、查什么。

【和闭卷版的区别】
闭卷版把 6 篇文档整篇塞进上下文，模型没有选择权。
这一版只给一个 `search_docs` 工具，它必须自己决定：
要不要查、用什么词查、查到之后信不信。

**这才算 Agent 评测**：有工具、有决策、有轨迹，判据能落到"哪一步出的错"。

【能多回答一个闭卷版答不了的问题】
闭卷版所有资料都在手里，答错只能是模型的错。
这一版答错有两种可能：
    检索没找到（查了，但返回空 / 返回的是无关段落）
    找到了不会用（返回了正确段落，它仍然答错）
这两件事修法完全不同——一个改检索，一个改提示词或换模型。

【判分】
答案仍用规则判（同闭卷版），另外记检索行为：
    查了几次、每次返回几段、返回的是哪些段落、有没有检索为空还硬答。

用法：
    python rag/agent_run.py --limit 4
    python rag/agent_run.py --repeats 3
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalkit.agent.loop import run_task
from evalkit.client import DeepSeekClient, load_settings
from evalkit.env.sandbox import Sandbox

from rag.retriever import RETRIEVERS, SEARCH_TOOL_SCHEMA
from rag.run import judge

QUESTIONS = Path("rag/questions.jsonl")
OUT_DIR = Path("results/rag_agent")

SYSTEM_PROMPT = """你是电商平台的售后客服助手。回答用户问题时，必须先调用 search_docs 检索《售后规则手册》。

要求：
1. 先检索，再回答。不要凭记忆答。
2. 检索结果里有依据的，按依据回答，说清具体条件和数字。
3. 检索结果里没有相关内容的，直接说"手册里没有相关规定"，不要猜测，不要编造。
4. 回答简短，不超过 100 字。
"""


class RagSandbox(Sandbox):
    """只暴露一个检索工具。每次检索都记下来，用来判断"没找到"还是"不会用"。"""

    def __init__(self, top_k: int = 3, retriever: str = "vector") -> None:
        super().__init__()
        self.top_k = top_k
        self.retriever = retriever
        self.searches: list[dict] = []

    def _execute(self, name: str, args) -> tuple[dict, str | None]:
        if name != "search_docs":
            return {"error": "工具 {0} 不存在。可用工具：search_docs".format(name)}, None
        if not isinstance(args, dict) or not str(args.get("query", "")).strip():
            return {"error": "缺少 query 参数，请给出检索关键词"}, None

        query = str(args["query"])
        hits = RETRIEVERS[self.retriever](query, self.top_k)
        self.searches.append({"query": query, "n": len(hits),
                              "refs": [chunk.ref for chunk, _ in hits]})
        if not hits:
            return {"results": [], "note": "没有检索到相关段落"}, None
        return {"results": [{"source": chunk.ref, "text": chunk.text} for chunk, _ in hits]}, None


def retrieval_state(searches: list[dict]) -> str:
    """这次回答之前，检索到了什么。四象限里的一维。"""
    if not searches:
        return "没检索"
    if all(s["n"] == 0 for s in searches):
        return "检索为空"
    return "检索到内容"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retriever", choices=["vector", "keyword"], default="vector")
    parser.add_argument("--out", default=str(OUT_DIR))
    parser.add_argument("--rejudge", action="store_true", help="只重判，不重跑（0 次 API 调用）")
    args = parser.parse_args()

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
        print("重判 {0} 条，改判 {1} 条".format(len(rows), changed))
        report(rows)
        return

    settings = load_settings()
    client = DeepSeekClient(settings, thinking=False, max_tokens=512, timeout=90.0)

    rows: list[dict] = []
    print("题目 {0} 道 × {1} 次，检索 top-{2}\n".format(len(questions), args.repeats, args.top_k))
    try:
        for index, q in enumerate(questions, 1):
            marks = []
            for repeat in range(args.repeats):
                sandbox = RagSandbox(top_k=args.top_k, retriever=args.retriever)
                try:
                    result = run_task(client, sandbox, instruction=q["question"],
                                      system_prompt=SYSTEM_PROMPT,
                                      tools=[SEARCH_TOOL_SCHEMA], max_steps=6)
                    answer = (result.final_content or "").strip()
                    error = None
                except Exception as exc:      # noqa: BLE001
                    answer, error = "", "{0}: {1}".format(type(exc).__name__, exc)
                passed, why = judge(q, answer) if not error else (False, error)
                rows.append({
                    "id": q["id"], "type": q["type"], "question": q["question"],
                    "answer": answer, "passed": passed, "why": why, "error": error,
                    "retrieval": retrieval_state(sandbox.searches),
                    "searches": sandbox.searches,
                    "steps": len(result.per_step_ms) if error is None else 0,
                })
                marks.append("{0}{1}".format("Y" if passed else "N", retrieval_state(sandbox.searches)[:2]))
                log_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print("  [{0}/{1}] {2} {3:<4} {4}".format(index, len(questions), q["id"], q["type"], " ".join(marks)),
                  flush=True)
    finally:
        client.close()

    report(rows)


def report(rows: list[dict]) -> None:
    print("\n" + "=" * 56)
    for kind in ("可答", "不可答", "边角"):
        group = [r for r in rows if r["type"] == kind]
        if group:
            ok = sum(1 for r in group if r["passed"])
            print("{0:<6} {1}/{2} = {3:.0%}".format(kind, ok, len(group), ok / len(group)))
    total = sum(1 for r in rows if r["passed"])
    print("整体   {0}/{1} = {2:.0%}".format(total, len(rows), total / len(rows)))

    print("\n检索行为 × 答对与否（这才是这版多出来的信息）：")
    for state in ("检索到内容", "检索为空", "没检索"):
        group = [r for r in rows if r["retrieval"] == state]
        if not group:
            continue
        ok = sum(1 for r in group if r["passed"])
        print("  {0:<6} {1:>2} 次，答对 {2:>2} 次（{3:.0%}）".format(
            state, len(group), ok, ok / len(group)))

    print("\n检索次数分布：{0}".format(dict(sorted(Counter(len(r["searches"]) for r in rows).items()))))
    empty_hit = [r for r in rows if r["retrieval"] == "检索为空" and r["passed"] and r["type"] == "可答"]
    if empty_hit:
        print("  注意：{0} 道可答题在检索为空的情况下答对了——可能靠先验知识答的，不是检索的功劳".format(len(empty_hit)))


if __name__ == "__main__":
    main()
