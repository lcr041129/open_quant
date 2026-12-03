"""
第 ③ 刀：成本 —— 扣完交易成本还剩多少？

【这一刀留给你写】

目标
----
1. 用中性化后的因子构建"十分位多空组合"：
       多头 = 每月因子最高的 10%（resid 最大）
       空头 = 每月因子最低的 10%
2. 算月度换手率
3. 按双边成本扣减，对比"毛收益 vs 净收益"

要回答的问题：扣成本后，多空组合的年化收益和夏普还剩多少？

换手率怎么算（这是本刀的核心）
------------------------------
单边换手率 = 本期持仓中"上期没有的股票"占比
    turnovers_long[t]  = |本期多头 - 上期多头| / |本期多头|
    turnovers_short[t] = |本期空头 - 上期空头| / |本期空头|

月度总换手 ≈ (turnovers_long + turnovers_short) / 2
（因为多空各占一半资金，卖出的同时也买入）

成本
----
假设单边成本 COST_BPS = 7.5 bps（即 0.075%），双边合计 15 bps = 0.15%
    净收益[t] = 毛收益[t] - 换手率[t] * 0.0015

⚠️ 注意：这里"换手率"要理解成"资金被换掉的比例"。
   如果你买入并卖出一半持仓，实际付出的是 0.5 × 单边成本 + 0.5 × 单边成本？

   正确算法（常见口径）：
       净收益 = 毛收益 - (换手率_买入 + 换手率_卖出) × 单边成本
       而 换手率_买入 ≈ 换手率_卖出 ≈ 单边换手率
       → 净收益 = 毛收益 - 2 × 单边换手率 × 单边成本
   简化为：净收益 = 毛收益 - 单边换手率 × 双边成本(0.0015)

数据
----
`factor_mining/knife_analysis/knife1_neutralized.csv`（同上）

提示
----
1. 用 `pd.qcut` 或 `groupby("ym")["resid"].transform(lambda x: pd.qcut(x, 10, labels=False))`
   给每月打上 0~9 的分位标签
2. 多头 = 分位 9，空头 = 分位 0
3. 每月多头收益 = 该组 next_ret 均值（等权）
   多空收益 = 多头收益 - 空头收益
4. 换手率用 `set` 运算：本期 set 与上期 set 的差集大小 / 本期 set 大小
5. 年化：(1+月收益).prod() ** 12 - 1
   夏普：月收益均值/标准差 × √12

验收
----
打印一张对比表：
    口径        年化收益   年化波动   夏普    平均月换手
    毛收益       xx%       xx%       x.xx    —
    净收益       xx%       xx%       x.xx    xx%

如果扣成本后收益大幅缩水（比如从 24% 掉到 10% 以下），说明这个因子换手太高、不值钱。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

CSV = Path(__file__).resolve().parents[2] / "factor_mining" / "knife_analysis" / "knife1_neutralized.csv"
N_GROUPS = 10
COST_BPS = 7.5          # 单边成本（基点），双边共 15 bps


def build_portfolios(df: pd.DataFrame, fac_col: str = "resid") -> pd.DataFrame:
    """每月按 fac_col 分 10 组，返回 DataFrame[ym, long_ret, short_ret, ls_ret]"""
    #   多头 = q == N_GROUPS-1，空头 = q == 0
    df = df.copy()
    df["q"] = df.groupby("ym")[fac_col].transform(lambda x: pd.qcut(x, N_GROUPS, labels = False))
    long_df = df[df["q"] == N_GROUPS - 1]
    short_df = df[df["q"] == 0]
    long_ret = long_df.groupby("ym")["next_ret"].mean()
    short_ret = short_df.groupby("ym")["next_ret"].mean()
    ls_ret = long_ret - short_ret 
    out = pd.DataFrame({"long_ret": long_ret, "short_ret": short_ret, "ls_ret": ls_ret}).dropna()
    return out.reset_index()

    


def compute_turnover(df: pd.DataFrame, fac_col: str = "resid") -> pd.Series:
    """每月单边换手率（多头与空头平均）"""
    # TODO: 写你的实现
    #   提示：先按 ym 拿到多头/空头的 set，再用 set 差集算比例
    raise NotImplementedError("第 ③ 刀待实现：compute_turnover")


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    print(f"读入 {len(df):,} 行，{df['ym'].nunique()} 个月")

    # TODO: 调上面两个函数，算毛收益、净收益、年化、夏普、换手
    print("\n待实现：请补完 build_portfolios / compute_turnover")
