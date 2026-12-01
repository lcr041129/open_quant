"""
对比「全市场」与「时点股票池 universe」两种口径下的因子表现

用法：
    ./.venv/bin/python research/data_quality/compare_universe_impact.py

产出（终端打印）：
    ① 主结果表：官方基线 / 仅要求月末有行情 / 完整 universe
    ② 逐条件分解表：分别剔除北交所、ST、次新，看各自对 IC 的影响
    ③ 分年度 IC（完整 universe 口径）

口径说明（与 factor_analyze.py 保持一致）：
    - 因子值：每月最后一个交易日的因子值
    - 收益：次月日收益按 pct_chg 复利
    - 日收益先按交易日截面 1%/99% 分位缩尾（与 prepare_evaluate_data 一致）
    - IC：每月截面 Spearman（rank 后算 Pearson）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import duckdb
import numpy as np
import pandas as pd

from quant_infra.const import DB_PATH
from universe import get_universe

FACTOR_TABLE = "spec_vol_positive"
MIN_MONTH_STOCKS = 200          # 一个月至少多少只股票才算 IC


def build_monthly_sample(con) -> pd.DataFrame:
    """构造月度样本：factor（月末值）+ next_ret（次月复利收益）"""
    fac = con.execute(
        f"SELECT ts_code, trade_date, factor FROM {FACTOR_TABLE}"
    ).df()
    stk = con.execute("SELECT ts_code, trade_date, pct_chg FROM stock_bar").df()

    # 日收益 + 按交易日截面 1%/99% 缩尾
    stk["ret"] = stk["pct_chg"].astype(float) / 100.0
    stk["ret"] = stk.groupby("trade_date")["ret"].transform(
        lambda x: x.clip(x.quantile(0.01), x.quantile(0.99))
    )

    # 月份归属 + 每月最后一个交易日（canonical）
    fac["ym"] = fac["trade_date"].str[:6]
    stk["ym"] = stk["trade_date"].str[:6]
    canon = stk.groupby("ym")["trade_date"].max()
    fac["canon"] = fac["ym"].map(canon)
    stk["canon"] = stk["ym"].map(canon)

    # 月末因子值
    fac_m = (fac.sort_values(["ts_code", "trade_date"])
                .groupby(["ts_code", "ym"])
                .agg(factor=("factor", "last"), canon=("canon", "last"))
                .reset_index())

    # 月内日收益复利
    stk["g"] = 1.0 + stk["ret"]
    ret_m = (stk.groupby(["ts_code", "ym"])["g"].prod() - 1.0).rename("ret_m").reset_index()

    m = fac_m.merge(ret_m, on=["ts_code", "ym"], how="inner")
    m = m.sort_values(["ts_code", "ym"])
    m["next_ret"] = m.groupby("ts_code")["ret_m"].shift(-1)
    return m.dropna(subset=["factor", "next_ret"]).reset_index(drop=True)


def monthly_ic(df: pd.DataFrame) -> pd.Series:
    """每月截面 Rank IC"""
    ics = []
    for _, g in df.groupby("canon"):
        if len(g) < MIN_MONTH_STOCKS:
            continue
        ics.append(np.corrcoef(g["factor"].rank(), g["next_ret"].rank())[0, 1])
    return pd.Series(ics)


def summarize(label: str, s: pd.Series, n_rows: int = None) -> dict:
    ic, sd, n = s.mean(), s.std(), len(s)
    return {
        "口径": label,
        "月末样本": n_rows,
        "月度IC": round(ic, 6),
        "ICIR": round(ic / sd, 4) if sd > 0 else np.nan,
        "t值": round(ic / sd * np.sqrt(n), 2) if sd > 0 else np.nan,
        "期数": n,
    }


def filter_by_universe(m: pd.DataFrame, keep: set) -> pd.DataFrame:
    mask = [(c, t) in keep for c, t in zip(m["canon"], m["ts_code"])]
    return m[mask]


if __name__ == "__main__":
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        print("① 构造月度样本 ...")
        m = build_monthly_sample(con)
        print(f"   {len(m):,} 行，{m['ym'].nunique()} 个月\n")

        dates = sorted(m["canon"].unique())

        # 四种过滤开关的集合
        variants = {
            "A. 无过滤（仅要求月末有行情）": dict(exclude_st=False, exclude_bj=False, min_list_days=0),
            "B. 仅剔北交所":               dict(exclude_st=False, exclude_bj=True,  min_list_days=0),
            "C. 仅剔ST":                   dict(exclude_st=True,  exclude_bj=False, min_list_days=0),
            "D. 仅剔次新":                 dict(exclude_st=False, exclude_bj=False, min_list_days=250),
            "E. 完整 universe":            dict(exclude_st=True,  exclude_bj=True,  min_list_days=250),
        }

        print("② 逐个口径跑 get_universe（每月末一次）...")
        keep_sets = {}
        for label, kw in variants.items():
            keep = set()
            for d in dates:
                for code in get_universe(con, d, **kw):
                    keep.add((d, code))
            keep_sets[label] = keep
            print(f"   {label:<24} 保留 {len(keep):,} 对")
    finally:
        con.close()

    print("\n③ 计算 IC")
    # 官方基线：不卡任何条件
    base = summarize("官方基线（不卡任何条件）", monthly_ic(m), len(m))

    rows = [base]
    for label in variants:
        sub = filter_by_universe(m, keep_sets[label])
        rows.append(summarize(label, monthly_ic(sub), len(sub)))

    df = pd.DataFrame(rows)
    print()
    print(df.to_string(index=False))

    print("\n④ 分年度 IC（完整 universe 口径）")
    sub = filter_by_universe(m, keep_sets["E. 完整 universe"])
    yearly = []
    for ym, g in sub.groupby("ym"):
        if len(g) < MIN_MONTH_STOCKS:
            continue
        yearly.append((ym[:4], np.corrcoef(g["factor"].rank(), g["next_ret"].rank())[0, 1]))
    yd = pd.DataFrame(yearly, columns=["year", "ic"]).groupby("year")["ic"].agg(["mean", "size"])
    yd.columns = ["IC", "月数"]
    yd["IC"] = yd["IC"].round(4)
    print(yd.to_string())

    print("\n提示：把上面的表贴进 docs/UNIVERSE_IMPACT.md 即可。")


