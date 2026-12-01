"""
任务 3（三刀）共用的数据准备

产出：一张月度面板，每行 = (某只股票, 某月)，含
    ts_code, ym, canon, factor, ret_m, next_ret, total_mv, ln_mv, mv_q

口径：
    - 只在 universe（时点股票池）里的样本才进入（可用 use_universe=False 关闭）
    - factor：该月最后一个交易日的因子值
    - ret_m ：该月日收益按 pct_chg 复利
    - next_ret：下个月收益（按 ts_code 分组 shift(-1)）
    - total_mv：该月最后一个交易日的总市值（万元）
    - mv_q：每个月按 total_mv 分成 5 组（1=最小, 5=最大）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import duckdb
import numpy as np
import pandas as pd

from quant_infra.const import DB_PATH

FACTOR_TABLE = "spec_vol_positive"


def _universe_pairs(con, dates) -> set:
    """取出这些日期上、universe 里的 (trade_date, ts_code)"""
    if not dates:
        return set()
    ph = ",".join(f"'{d}'" for d in dates)
    df = con.execute(
        f"SELECT trade_date, ts_code FROM universe WHERE trade_date IN ({ph})"
    ).df()
    return set(zip(df["trade_date"], df["ts_code"]))


def load_monthly_sample(con, factor_table=FACTOR_TABLE, use_universe=True,
                        n_size_groups=5) -> pd.DataFrame:
    """构建月度面板（见模块 docstring）"""
    fac = con.execute(f"SELECT ts_code, trade_date, factor FROM {factor_table}").df()
    stk = con.execute(
        "SELECT ts_code, trade_date, pct_chg FROM stock_bar"
    ).df()
    mv = con.execute(
        "SELECT ts_code, trade_date, total_mv FROM daily_basic"
    ).df()

    # 日收益 + 截面缩尾
    stk["ret"] = stk["pct_chg"].astype(float) / 100.0
    stk["ret"] = stk.groupby("trade_date")["ret"].transform(
        lambda x: x.clip(x.quantile(0.01), x.quantile(0.99))
    )

    # 月份 + 每月最后一个交易日
    for d in (fac, stk, mv):
        d["ym"] = d["trade_date"].str[:6]
    canon = stk.groupby("ym")["trade_date"].max()
    fac["canon"] = fac["ym"].map(canon)
    stk["canon"] = stk["ym"].map(canon)

    # 月末因子值
    fac_m = (fac.sort_values(["ts_code", "trade_date"])
                .groupby(["ts_code", "ym"])
                .agg(factor=("factor", "last"), canon=("canon", "last"))
                .reset_index())

    # 月内复利收益
    stk["g"] = 1.0 + stk["ret"]
    ret_m = (stk.groupby(["ts_code", "ym"])["g"].prod() - 1.0).rename("ret_m").reset_index()

    # 月末市值（取该月最大交易日的值）
    mv_m = (mv.sort_values(["ts_code", "trade_date"])
              .groupby(["ts_code", "ym"])
              .agg(total_mv=("total_mv", "last"))
              .reset_index())

    m = (fac_m.merge(ret_m, on=["ts_code", "ym"], how="inner")
               .merge(mv_m,  on=["ts_code", "ym"], how="left"))

    # 下月收益
    m = m.sort_values(["ts_code", "ym"])
    m["next_ret"] = m.groupby("ts_code")["ret_m"].shift(-1)

    # 只用 universe 里的样本
    if use_universe:
        keep = _universe_pairs(con, sorted(m["canon"].dropna().unique()))
        m = m[[(c, t) in keep for c, t in zip(m["canon"], m["ts_code"])]]

    m = m.dropna(subset=["factor", "next_ret", "total_mv"]).reset_index(drop=True)
    m = m[m["total_mv"] > 0]
    m["ln_mv"] = np.log(m["total_mv"])
    m["mv_q"] = (m.groupby("ym")["total_mv"]
                  .transform(lambda x: pd.qcut(x, n_size_groups, labels=False,
                                               duplicates="drop")) + 1)
    return m


if __name__ == "__main__":
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        m = load_monthly_sample(con)
    finally:
        con.close()
    print(f"月度面板：{len(m):,} 行，{m['ym'].nunique()} 个月，{m['ts_code'].nunique()} 只股票")
    print(m.head().to_string(index=False))
