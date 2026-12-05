"""节点级埋点分析：同一道题跑 3 次，从第几步开始不一样。

【为什么做这个】
现在只能说"它有时好有时坏"，说不出"坏在第几步"。面试官要的是后者——
把每一步的调用排在一起比，第一个出现分叉的位置，就是不稳的那个节点。

【怎么对齐】
同一条任务跑 3 次，每次都是一串 (第几步, 调了哪个工具, 传了什么参数)。
按下标逐位比：第 0 位比工具名和参数，第 1 位再比……第一个不同的位置就是分叉点。
只比"做了什么"，不比"返回了什么"——返回是环境给的，不算模型的行为。

【输出什么】
1. 每条任务的分叉步（没有分叉就记"全一致"）
2. 每个位置的分叉率：第 1 步有多少条任务在这里分叉，第 2 步多少……
   分叉率最高的那个位置，就是最不稳的节点。

用法：
    python experiments/v2_recovery/node_consistency.py --dir results/v2_recovery_r3
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def signature(run: dict) -> list[tuple]:
    """把一条轨迹压成"每轮干了什么"：第几轮、这一轮调了哪些工具、传了什么参数。

    **一轮内不分先后**：模型一次可以并行调两个工具（比如同时查两个订单），
    执行顺序是我这边串行化决定的，不是它的选择。按顺序比会把"顺序不同"
    当成"行为不同"，分叉率虚高。
    """
    by_step: dict[int, list] = defaultdict(list)
    for s in run["trajectory"]:
        by_step[s["step"]].append(
            (s["tool"], json.dumps(s["args"], sort_keys=True, ensure_ascii=False)))
    return [tuple(sorted(by_step[k])) for k in sorted(by_step)]


def first_divergence(runs: list[dict]) -> int | None:
    """第一个不一致的轮次（从 0 开始）。全一致返回 None。"""
    seqs = [signature(r) for r in runs]
    shortest = min(len(s) for s in seqs)
    for i in range(shortest):
        if len({s[i] for s in seqs}) > 1:
            return i
    if len({len(s) for s in seqs}) > 1:
        return shortest      # 长度不同：在前面都一样的那个位置分叉
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results/v2_recovery_r3")
    args = parser.parse_args()

    rows = [json.loads(line) for line in
            (Path(args.dir) / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["condition"], r["task_id"])].append(r)

    for condition in dict.fromkeys(r["condition"] for r in rows):
        pairs = [(tid, runs) for (cond, tid), runs in groups.items() if cond == condition and len(runs) > 1]
        if not pairs:
            continue
        div = {tid: first_divergence(runs) for tid, runs in pairs}
        stable = sum(1 for v in div.values() if v is None)

        # 每个位置的步数：位置 0 = 第一次工具调用
        pos_div: Counter = Counter()
        pos_total: Counter = Counter()
        for tid, runs in pairs:
            seqs = [signature(r) for r in runs]
            for i in range(max(len(s) for s in seqs)):
                pos_total[i] += 1
                if len({s[i] if i < len(s) else None for s in seqs}) > 1:
                    pos_div[i] += 1

        print("\n== {0} ==".format(condition))
        print("  三条轨迹完全一致：{0}/{1}".format(stable, len(pairs)))
        print("  分叉轮次分布：{0}".format(dict(sorted(
            Counter("全一致" if v is None else "第{0}轮".format(v + 1) for v in div.values()).items()))))
        print("  每轮的分叉率：")
        for i in sorted(pos_total):
            print("    第 {0:>2} 轮   {1:>2}/{2:<2} = {3:>4.0%}".format(
                i + 1, pos_div[i], pos_total[i], pos_div[i] / pos_total[i]))

        # 分叉 ≠ 错。路线不同但结论一样，那是自由；分叉且结论不同，才是不稳。
        diverge = [(t, v) for t, v in div.items() if v is not None]
        unstable = [(t, v) for t, v in diverge
                    if len({r["passed"] for r in groups[(condition, t)]}) > 1]
        print("  分叉的 {0} 条里，结论也跟着变的 {1} 条（其余只是路线不同）".format(
            len(diverge), len(unstable)))
        if unstable:
            print("  结论不稳的分叉轮次：{0}".format(dict(sorted(
                Counter("第{0}轮".format(v + 1) for _, v in unstable).items()))))

        # 举一条最典型的分叉任务，方便人工看
        bad = [(t, v) for t, v in div.items() if v is not None]
        if bad:
            tid, step = min(bad, key=lambda x: x[1])
            runs = groups[(condition, tid)]
            print("  分叉最早的例子：{0}（第 {1} 轮开始不一样）".format(tid, step + 1))
            for n, run in enumerate(runs, 1):
                seq = signature(run)[: step + 2]
                print("    第{0}次: {1}".format(n, " ｜ ".join(
                    " + ".join("{0}{1}".format(t, a[:24]) for t, a in rnd) for rnd in seq)))


if __name__ == "__main__":
    main()
