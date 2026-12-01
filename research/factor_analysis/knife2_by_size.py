"""
第 ② 刀：分域 —— 因子在哪个市值区间有效？

【这一刀留给你写】

目标
----
把每个月末的股票按总市值分成 5 组（各占 20%），每组单独算 IC：
    组 1 = 最小市值 20%   ...   组 5 = 最大市值 20%

要回答的问题：这个因子是"中小盘因子"还是"全域有效"？

判据
----
    小盘强、大盘弱   → 报告写"这是个中小盘因子，大盘股上失效"
    五组都显著       → 报告写"全域稳健"（更强的结论）
    只在中间有效      → 报告写"U 型，两头失效"

数据
----
`factor_mining/knife_analysis/knife1_neutralized.csv` 已备好，含列：
    ts_code, ym, canon, factor, resid, mv_q, ln_mv, next_ret, ret_m
其中 `mv_q` 就是市值 5 分组（1=最小，5=最大），已由 monthly_data.py 算好。

提示
----
1. 读 CSV：`pd.read_csv(路径)`
2. 遍历 mv_q 的 5 个值，对每组调一次算 IC 的函数
3. 组内每月样本量会比全样本小（约 400~900 只），把 MIN_MONTH_STOCKS 调到 100
4. 记得同时算「原始因子 factor」和「中性化后 resid」两组，看分域结论是否一致

验收
----
打印一张 5 行 × (组别 / 样本量 / IC / t / 期数) 的表。
如果某组 IC 明显低于其它组，那就是这个因子的"有效边界"。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

CSV = Path(__file__).resolve().parents[2] / "factor_mining" / "knife_analysis" / "knife1_neutralized.csv"
MIN_MONTH_STOCKS = 100          # 分组后每月样本变少，阈值调低


def ic_by_group(df: pd.DataFrame, group_col: str, fac_col: str = "resid",
                min_n: int = MIN_MONTH_STOCKS) -> pd.Series:
    """按 group_col 分组，返回每组的 IC 序列（DataFrame[group, ym, ic]）"""
    # TODO: 写你的实现
    #   提示：
    #   for g_val, g_df in df.groupby(group_col):
    #       for ym, month in g_df.groupby("ym"):
    #           if len(month) < min_n: continue
    #           ic = np.corrcoef(month[fac_col].rank(), month["next_ret"].rank())[0,1]
    raise NotImplementedError("第 ② 刀待实现")


if __name__ == "__main__":
    df = pd.read_csv(CSV)
    print(f"读入 {len(df):,} 行，{df['ym'].nunique()} 个月，市值组 {sorted(df['mv_q'].unique())}")

    # TODO: 调 ic_by_group，按组汇总成一张 5 行的表
    # 参考输出：
    #   组别  样本量    IC      t     期数
    #   1     xxx    +0.1xx  +7.x   123
    #   ...
    print("\n待实现：请补完 ic_by_group 并输出分组 IC 表")
