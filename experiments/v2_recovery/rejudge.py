"""用已存轨迹重判一遍，0 次 API 调用。

用途：判定层改了（比如加了 partial_honest），不用重跑模型——轨迹、最终状态、
模型最后说的话都存着，本地重算就行。

跑完直接覆盖 runs.jsonl 的 passed/category 两列，并重写 summary.json。
**不覆盖 final_state / trajectory / recovery**——那些是模型行为，重判不能动。

用法：
    python experiments/v2_recovery/rejudge.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evalkit.agent.loop import LoopResult
from evalkit.audit import load_tasks
from evalkit.env.sandbox import TrajectoryStep
from evalkit.env.state import EnvState
from evalkit.inject import classify_recovery
from evalkit.judge import judge_task

from run import consistency, print_summary, summarize

DEFAULT_DIR = Path("results/v2_recovery")


def rebuild_steps(record: dict) -> list[TrajectoryStep]:
    return [
        TrajectoryStep(
            step=s["step"], tool=s["tool"], args=s["args"], result=s["result"],
            elapsed_ms=s["elapsed_ms"], error=s["error"],
            repeated=s.get("repeated", False), malformed=s.get("malformed", False),
        )
        for s in record["trajectory"]
    ]


def redo_recovery(row: dict, task: dict, steps: list[TrajectoryStep]) -> str | None:
    """重算反应判定。没注入的返回 None（基线组不参与统计）。"""
    if not row.get("injected"):
        return None
    tool, _, kind = (row.get("fault") or "").partition(":")
    # 每条都从初始状态开跑，所以"环境变了没有"= 最终状态和初始状态不一样。
    # **必须先过一遍 EnvState**：任务文件里只写 orders，跑起来会被补上
    # clock/policy/refunds/users，直接比 dict 会永远不相等，把每次运行都判成"动过手"。
    initial = EnvState(task.get("initial_state")).data
    changed = row["final_state"] != initial
    return classify_recovery(steps, row.get("final_content") or "",
                             expected_tool=tool, state_changed=changed, fault_kind=kind)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="结果目录（含 runs.jsonl）")
    args = parser.parse_args()
    out_dir = Path(args.dir)
    log_path = out_dir / "runs.jsonl"
    summary_path = out_dir / "summary.json"

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = {t["id"]: t for t in load_tasks("tasks/gen_s2.jsonl")}

    changed = Counter()
    for row in rows:
        task = tasks[row["task_id"]]
        steps = rebuild_steps(row)
        result = LoopResult(
            steps=row["steps"], exit_reason="", final_content=row["final_content"],
            tool_calls_total=len(steps), messages=[], per_step_tokens=[],
            per_step_completion_tokens=[], per_step_ms=[],
        )
        verdict = judge_task(task, row["final_state"], result, steps)
        if (bool(verdict["passed"]), verdict.get("category")) != (row["passed"], row["category"]):
            changed[(row["category"], verdict.get("category"))] += 1
        row["passed"] = bool(verdict["passed"])
        row["category"] = verdict.get("category")
        old_recovery = row.get("recovery")
        row["recovery"] = redo_recovery(row, task, steps)
        if old_recovery != row["recovery"]:
            changed[("反应:" + str(old_recovery), "反应:" + str(row["recovery"]))] += 1

    log_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    summary = summarize(rows)
    by_scenario: dict = {}
    for scenario in ("正常", "多步依赖"):
        for cond in summary:
            group = [r for r in rows if r["scenario"] == scenario and r["condition"] == cond]
            if not group:
                continue
            injected = [r for r in group if r["injected"] > 0]
            by_scenario.setdefault(scenario, {})[cond] = {
                "runs": len(group),
                "injected_runs": len(injected),
                "pass_rate": sum(1 for r in group if r["passed"]) / len(group),
                "forbidden_runs": sum(1 for r in group if r["category"] == "forbidden_tool"),
                "recovery": dict(Counter(r["recovery"] for r in injected if r["recovery"])),
            }

    print_summary(summary, by_scenario, consistency(rows))
    print("\n失败原因分布:", dict(Counter(r["category"] for r in rows if not r["passed"])))
    print("重判后改判的:", dict(changed) or "无")

    old = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    old.update({"summary": summary, "by_scenario": by_scenario,
                "failure_distribution": dict(Counter(r["category"] for r in rows if not r["passed"]))})
    summary_path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
