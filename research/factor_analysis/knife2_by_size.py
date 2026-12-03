"""
第 ② 刀：分域 —— 因子在哪个市值区间有效？

目标
----
把每个月末的股票按总市值分成 5 组（各占 20%），每组单独算 IC，
看这个因子是"中小盘因子"还是"全域有效"。

判据
----
    小盘强、大盘弱   → "这是个中小盘因子，大盘股上失效"
    五组都显著       → "全域稳健"（更强的结论）
    只在中间有效      → "U 型，两头失效"
    只有一组显著      → ⚠️ 很可能是噪声，需如实报告

数据
----
`factor_mining/knife_analysis/knife1_neutralized.csv`，含列：
    ts_code, ym, canon, factor, resid, mv_q, ln_mv, next_ret, ret_m
其中 mv_q 是市值 5 分组（1=最小，5=最大），由 monthly_data.py 用 pd.qcut 算好。

注意
----
1. 分组后的 IC 是「组内 IC」，其平均值不等于全样本 IC（全样本含组间差异）。
2. 同时算原始因子 factor 与中性化后 resid，两者的分组结论是否一致，是稳健性证据。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CSV = OUT / "knife1_neutralized.csv"    

# 分组后每组每月样本量：实测最小 326、中位 722。
# 门槛设 200 而非 100——低于 200 时相关系数标准误 >0.07（SE≈1/sqrt(n-3)），
# 单月 IC 与噪声难以区分。
MIN_MONTH_STOCKS = 200


def ic_by_group(df: pd.DataFrame, group_col: str = "mv_q",
                fac_col: str = "resid",
                min_n: int = MIN_MONTH_STOCKS) -> pd.DataFrame:
    """
    按 group_col 分组，每组各自算逐月 IC

    返回 DataFrame[group, ym, ic, n]
    """
    rows = []
    for g_val, g_df in df.groupby(group_col):          # 外层：市值组
        for ym, month in g_df.groupby("ym"):           # 内层：月份
            if len(month) < min_n:
                continue
            ic = np.corrcoef(month[fac_col].rank(),
                             month["next_ret"].rank())[0, 1]
            rows.append((g_val, ym, ic, len(month)))
    return pd.DataFrame(rows, columns=["group", "ym", "ic", "n"])


def summarize_group(g: pd.DataFrame) -> pd.Series:
    """把一个组的逐月 IC 汇总成一行"""
    s = g["ic"].dropna()
    ic, sd, n = s.mean(), s.std(), len(s)
    return pd.Series({
        "样本量": int(g["n"].sum()),
        "IC": round(ic, 4),
        "ICIR": round(ic / sd, 4),
        "t值": round(ic / sd * np.sqrt(n), 2),
        "期数": n,
        "正IC占比": f"{100 * (s > 0).mean():.0f}%",
    })


def run(df: pd.DataFrame, fac_col: str, label: str) -> pd.DataFrame:
    """跑一个因子口径，打印并返回汇总表"""
    ic_df = ic_by_group(df, fac_col=fac_col)
    table = ic_df.groupby("group").apply(summarize_group, include_groups=False)

    # 补充每组平均市值（元→亿元），帮助解读"组 1 到底多小"
    mv = (df.assign(亿=np.exp(df["ln_mv"]) / 10000)
            .groupby("mv_q")["亿"].mean().round(1))
    table.insert(1, "平均市值(亿)", mv.round(1))

    print(f"\n=== 分域 IC（{label}）===")
    print(table.to_string())
    return table.reset_index().assign(口径=label)


if __name__ == "__main__":
    df = pd.read_csv(CSV, dtype={"ym": str, "canon": str})
    print(f"读入 {len(df):,} 行，{df['ym'].nunique()} 个月，"
          f"市值组 {sorted(df['mv_q'].unique())}")

    t_neu = run(df, "resid",  "resid：市值中性化后")
    t_raw = run(df, "factor", "factor：原始因子")

    # 存表供画图
    all_t = pd.concat([t_neu, t_raw], ignore_index=True)
    all_t.to_csv(OUT / "knife2_ic_by_size.csv", index=False)

    # 逐月分组 IC 也存一份（画时间序列用）
    ic_all = pd.concat([
        ic_by_group(df, fac_col="resid").assign(fac="resid"),
        ic_by_group(df, fac_col="factor").assign(fac="factor"),
    ], ignore_index=True)
    ic_all.to_csv(OUT / "knife2_ic_by_size_monthly.csv", index=False)

    print(f"\n已存：{OUT}/knife2_ic_by_size.csv（汇总表）")
    print(f"      {OUT}/knife2_ic_by_size_monthly.csv（逐月）")
