# 任务 3：三刀 —— 切掉水分

回答三个问题：
1. **这是不是市值影子？**（第 ① 刀）
2. **在哪个市值区间有效？**（第 ② 刀）
3. **扣成本后还剩多少？**（第 ③ 刀）

## 文件

| 文件 | 作用 | 谁写 |
|---|---|---|
| `monthly_data.py` | 共用数据准备：月度面板（因子+市值+收益+市值分组） | AI |
| `knife1_neutralize.py` | ① 市值中性化 + IC 对比 | AI |
| `knife2_by_size.py` | ② 按市值分 5 组各算 IC | **你自己写** |
| `knife3_cost.py` | ③ 十分位多空 + 换手率 + 扣成本 | **你自己写** |

## 跑法

```bash
./.venv/bin/python research/factor_analysis/monthly_data.py        # 验证数据
./.venv/bin/python research/factor_analysis/knife1_neutralize.py   # 第①刀
./.venv/bin/python research/factor_analysis/knife2_by_size.py      # 第②刀（待实现）
./.venv/bin/python research/factor_analysis/knife3_cost.py         # 第③刀（待实现）
```

## 第 ① 刀已有结论

- 因子 vs ln(市值) 的月度秩相关：**均值 −0.035，标准差 0.109，符号反复**（48/123 个月为正）
  → **因子对市值的暴露不稳定，不是稳定的"大盘股代理"**
- 逐月 OLS（factor ~ ln_mv）平均 **R² = 0.0093** → 市值只能解释因子截面方差的 **0.9%**
- 中性化前后 IC：**0.102024 → 0.098861（−3.1%）**，t 值 7.85 → 7.76
  → **不是市值影子**

## 产出

- `factor_mining/knife_analysis/knife1_ic_compare.csv`：逐月 IC 对比（供画图）
- `factor_mining/knife_analysis/knife1_neutralized.csv`：含 `resid` 与 `mv_q` 的面板（供第②③刀）
