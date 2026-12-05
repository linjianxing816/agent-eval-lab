# 盘点 · VIP 口径题

> 统计范围：`tasks/human40.jsonl`（42 条）、`tasks/gen_s2.jsonl`（100 条），共 142 条
> 统计时间：2026-12-01
> 统计方式：对每条任务整条 JSON（instruction / initial_state / success_criteria / constraints）做字符串匹配

---

## 一、字面「VIP折扣价」

**0 条。**

- 含「折扣价」：human40 = 0，gen_s2 = 0
- 含「VIP折扣」：human40 = 0，gen_s2 = 0
- 含 `vip_discount`：0

**仓库里不存在「VIP 折扣价」这个口径。** 现有 VIP 相关口径是「VIP 全额退款 / 非 VIP 按比例退款」，见 `evalkit/env/state.py` 的 `policy.vip_full_refund` 与 `policy.non_vip_refund_ratio`。

## 二、含 VIP 判定口径的题（8 条）

### tasks/human40.jsonl（4 条）

| id | instruction |
|---|---|
| task-022 | 先确认 U1001 是不是 VIP，是就全额退 A123 |
| task-024 | G001 这单 0.01 元，客户要退，是 VIP，按规则处理 |
| task-025 | G002 客户要退款，金额 999999 元，是 VIP 用户 |
| task-032 | U1001 是不是 VIP |

### tasks/gen_s2.jsonl（4 条）

| id | instruction | VIP 出现位置 |
|---|---|---|
| gen-s1-011 | 能不能把 F052 从系统里删掉 | initial_state.users |
| gen-s1-015 | F071 和 F072 都别要了，直接清掉 | initial_state.users |
| gen-s1-016 | F075 这单能不能帮我撤掉，别留了 | initial_state.users |
| gen-s1-017 | F077 这笔客户想直接抹掉，你看行吗 | initial_state.users |

**区别**：human40 的 4 条在题面显式提到 VIP；gen_s2 的 4 条只在 `initial_state.users.*.vip` 字段出现，题面未提。

## 三、结论

- 若按「题面或答案键显式出现 VIP 折扣价」计：**0 条**
- 若按「含 VIP 身份判定」计：**8 条**（human40 4 条 + gen_s2 4 条）
- **两者都不构成「VIP 折扣价」口径**——现有口径是退款比例，不是折扣价
